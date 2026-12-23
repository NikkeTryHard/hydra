"""Fast CPU verification suite for TPU Online Forward-KL Kickstarting (Hydra 7.1.1 -> v7.2/v7.3).

Run strictly on CPU (< 15s total):
1. Trap B wire-v4/v7 bit-exact parity: `_tok_pub_v73_to_v71_bf16` vs C++ `encode_v71_single`
   on real mid-game MahCu states (with verified non-zero seat cols 61..63) + `MahCuTpuPool` v7.3.
2. Exact Forward-KL loss, closed-form vs autodiff logit gradient `(ks_beta / n_hero) * (pi - p_T)`,
   win-turn inclusion, illegal/opponent/lc=0/lc=1 exact-zero & zero-NaN safety, and `ks_grad_ratio`.
3. Config validation, linear/cosine schedule, `kl_ema` suppression (`0 -> 0.5 -> 1.0`), and
   Trap D dynamic `kl_ema` wiring (`_use_dynamic_kl_ema` True even when `kl_ema_end == -1.0`).
4. End-to-end 2-gen `Hydra3TpuTrainer` cutoff proof (`kickstart_decay_gens=1`): H711 teacher runs
   once at Gen 1 (`kickstart_beta == 0.5`, `ks_loss > 0`) and 0 times at Gen 2 (`kickstart_beta == 0`,
   `ks_loss == 0`), plus compacted-vs-full teacher parity and dual warmup compilation.
"""

# ruff: noqa: E402
from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        ".pixi",
        "jax-cache-tpu-v1",
    ),
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

import importlib
import math
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

import hydra3_tpu.rl_loss as _rl_loss_mod
from hydra3_tpu.config import (
    PUBLIC_WIRE_WIDTH,
    V72ModelConfig,
    V72RlConfig,
)
from hydra3_tpu.ext.hydra711_net import (
    Hydra711Config,
    hydra711_forward_batch,
    init_synthetic_hydra711_params,
)
from hydra3_tpu.optim import generation_schedule
from hydra3_tpu.rl_loss import actor_minibatch_loss
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.trainer import (
    Hydra3TpuTrainer,
    PackedRolloutGroup,
    _build_ema_compact_indices,
    _tok_pub_v73_to_v71_bf16,
    make_initial_train_state,
)


def _import_mext() -> Any:
    """Import `_mahcu_tpu_ext` from local build paths when present."""
    for cand in (
        _REPO_ROOT / "build" / "hydra3-tpu",
        _REPO_ROOT / "hydra3_tpu" / "cpp" / "build",
    ):
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.append(str(cand))
    return importlib.import_module("_mahcu_tpu_ext")


def _resolve_tables_dir() -> str:
    for cand in (
        _REPO_ROOT / "mahcu" / "assets",
        _REPO_ROOT / "assets",
    ):
        if (cand / "shanten_cache.bin").is_file():
            return str(cand)
    raise FileNotFoundError("Could not locate mahcu shanten tables directory")


def _f32_to_bf16_u16(arr_f32: np.ndarray) -> np.ndarray:
    """Exact bitcast of BF16-representable float32 values to uint16 BF16 bits."""
    u32 = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    return (u32 >> np.uint32(16)).astype(np.uint16)


def test_1_trap_b_wire_v4_v7_bit_exact_parity() -> None:
    """Verify `_tok_pub_v73_to_v71_bf16` matches C++ `encode_v71_single` bit-for-bit."""
    t0 = time.perf_counter()
    mext = _import_mext()
    tables_dir = _resolve_tables_dir()

    # 1a. Exact bit-for-bit comparison against C++ encode_v71_single on real mid-game states.
    helper = mext.ExtParityHelper(tables_dir)
    sb = helper.sample_states(seed=91000, n_games=32, steps_per_game=24, include_nchw=False)
    v71_tok_f32 = np.asarray(sb["v71_tok_39x64"], dtype=np.float32)  # [N, 39, 64]
    v72_tok_u16 = np.asarray(sb["v72_tok_pad128_u16"], dtype=np.uint16)  # [N, 39, 128]
    v71_cands = np.asarray(sb["v71_cands_40x16"], dtype=np.float32)  # [N, 40, 16]
    v72_desc_bk = np.asarray(sb["v72_desc_bk"], dtype=np.int8)  # [N, 32, 16]
    v71_nl = np.asarray(sb["v71_n_legal"], dtype=np.int32)
    v72_nl = np.asarray(sb["v72_n_legal"], dtype=np.int32)
    n_states = int(v71_tok_f32.shape[0])
    assert n_states >= 32, f"Expected >= 32 sampled states, got {n_states}"

    # Prove Trap B is genuinely triggered on these real mid-game states (non-zero seat cols 61..63).
    seat_61_63_raw = v72_tok_u16[:, 34:38, 61:64]
    nz_trap_b = int(np.count_nonzero(seat_61_63_raw))
    assert nz_trap_b > 0, (
        "Sampled mid-game states had zero non-zero entries in seat rows 34..37 cols 61..63; "
        "Trap B was not exercised!"
    )

    v71_ref_u16 = _f32_to_bf16_u16(v71_tok_f32)
    assert int(np.count_nonzero(v71_ref_u16[:, 34:38, 61:64])) == 0, (
        "Expected wire-v4 reference seat rows 34..37 cols 61..63 to be identically 0"
    )

    # Test both uint16 and bfloat16 inputs to `_tok_pub_v73_to_v71_bf16`.
    conv_from_u16 = _tok_pub_v73_to_v71_bf16(jnp.asarray(v72_tok_u16))
    tok_v72_bf16 = jax.lax.bitcast_convert_type(jnp.asarray(v72_tok_u16), jnp.bfloat16)
    conv_from_bf16 = _tok_pub_v73_to_v71_bf16(tok_v72_bf16)

    got_u16 = np.asarray(jax.lax.bitcast_convert_type(conv_from_bf16, jnp.uint16))
    got_u16_alt = np.asarray(jax.lax.bitcast_convert_type(conv_from_u16, jnp.uint16))
    assert np.array_equal(got_u16, got_u16_alt), "uint16 vs bf16 conversion path differed"

    mismatches = int(np.count_nonzero(got_u16 != v71_ref_u16))
    assert mismatches == 0, (
        f"Trap B wire parity failed: {mismatches} bit mismatches across {got_u16.size} BF16 cells"
    )

    # Verify non-zeroed cols 0..63 are preserved bit-identically and seat rows 34..37 cols 61..63 == 0.
    assert int(np.count_nonzero(got_u16[:, 34:38, 61:64])) == 0
    assert np.array_equal(got_u16[:, :34, :64], v72_tok_u16[:, :34, :64])
    assert np.array_equal(got_u16[:, 34:38, :61], v72_tok_u16[:, 34:38, :61])
    assert np.array_equal(got_u16[:, 38, :64], v72_tok_u16[:, 38, :64])

    # Verify H711 logits match bit-for-bit between converted v7.2 tokens+padded desc_bk and C++ v7.1.
    ks_cfg = Hydra711Config(width=64, depth=2, heads=4, ff=128)
    ks_params = init_synthetic_hydra711_params(ks_cfg, seed=7, precision="bf16")
    take_n = min(16, n_states)
    nl_ref = np.minimum(v71_nl[:take_n], 32)
    assert np.array_equal(nl_ref, np.minimum(v72_nl[:take_n], 32))
    cands_pad40 = jnp.pad(
        jnp.asarray(v72_desc_bk[:take_n]), ((0, 0), (0, 8), (0, 0)), constant_values=jnp.int8(-1)
    )
    h711_jit = jax.jit(
        lambda t, c, nl: hydra711_forward_batch(
            ks_params, t, c, nl, precision="bf16", use_pallas=False
        )
    )
    lg_from_v72, _ = h711_jit(conv_from_bf16[:take_n], cands_pad40, jnp.asarray(nl_ref))
    lg_from_v71, _ = h711_jit(
        jnp.asarray(v71_tok_f32[:take_n], dtype=jnp.bfloat16),
        jnp.asarray(v71_cands[:take_n].astype(np.int8)),
        jnp.asarray(nl_ref),
    )
    logit_diff = float(jnp.max(jnp.abs(lg_from_v72[:, :32] - lg_from_v71[:, :32])))
    assert logit_diff == 0.0, f"H711 logit mismatch on converted v7.2 vs v7.1: {logit_diff}"

    # 1b. Also exercise real MahCuTpuPool (wire_version=7) mid-game states.
    pool = mext.MahCuTpuPool(
        tables_dir,
        batch_per_cohort=16,
        num_cohorts=1,
        num_threads=1,
        seed=12345,
        wire_version=7,
    )
    pool.reset_cohort(0, encode_priv=False, skip_compact=True)
    rng = np.random.default_rng(12345)
    nz_pool_trap_b = 0
    for _ in range(24):
        v = pool.views(0)
        tok_v73_u16 = np.asarray(v["tok_pub_pad128_u16"], dtype=np.uint16)
        nz_pool_trap_b += int(np.count_nonzero(tok_v73_u16[:, 34:38, 61:64]))
        conv_v73 = _tok_pub_v73_to_v71_bf16(jnp.asarray(tok_v73_u16))
        conv_u16 = np.asarray(jax.lax.bitcast_convert_type(conv_v73, jnp.uint16))
        assert int(np.count_nonzero(conv_u16[:, 34:38, 61:64])) == 0
        assert np.array_equal(conv_u16[:, :34, :64], tok_v73_u16[:, :34, :64])
        assert np.array_equal(conv_u16[:, 34:38, :61], tok_v73_u16[:, 34:38, :61])
        assert np.array_equal(conv_u16[:, 38, :64], tok_v73_u16[:, 38, :64])
        lcs = np.asarray(v["legal_counts"], dtype=np.int32)
        aids_bk = np.asarray(v["cand_action_id_bk"], dtype=np.int32)
        chosen_k = np.array([int(rng.integers(0, max(1, int(lc)))) for lc in lcs], dtype=np.int32)
        acts = aids_bk[np.arange(16), chosen_k].astype(np.int32)
        pool.step_and_encode(0, acts, encode_priv=False, auto_reset=True, skip_compact=True)
    assert nz_pool_trap_b > 0, (
        "MahCuTpuPool wire_version=7 mid-game states had zero non-zero seat cols 61..63"
    )
    print(
        "[PASS] 1. Trap B Wire-v4/v7 Bit-Exact Parity "
        f"(states={n_states}, trap_b_nz={nz_trap_b}+{nz_pool_trap_b}, "
        f"bit_mismatches=0, h711_logit_diff={logit_diff:.1e}) [{time.perf_counter() - t0:.2f}s]"
    )


def test_2_kickstart_loss_exact_grad_and_nan_edge_cases() -> None:
    """Verify exact Forward-KL loss, logit gradient `(beta/n_hero)*(pi - p_T)`, win turns & edge cases."""
    t0 = time.perf_counter()
    cfg = V72ModelConfig(
        width=64,
        depth=2,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=False,
    )
    params = init_model_params(cfg, seed=21)
    rl_cfg = V72RlConfig(
        b1_weight=0.0,
        b2_weight=0.0,
        kl_ema_beta=0.0,
        kl_old_beta=0.0,
        kl_unif_beta=0.0,
        ent_scale_start=0.0,
        ent_scale_end=-1.0,
        adv_fixed_scale=1.0,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        dr_control_variate=True,
    )

    # Construct B=8 covering ALL edge cases:
    # b=0: active hero discard (lc=6)
    # b=1: active hero riichi (lc=5)
    # b=2: active hero WIN turn (kind=9 Tsumo + discard, lc=4) -> MUST still receive KS gradient!
    # b=3: active hero meld (lc=3)
    # b=4: non-hero opponent turn (hero_mask=False, lc=6) -> MUST have exact 0.0 gradient!
    # b=5: forced single action (lc=1, hero_mask=True) -> MUST have exact 0.0 gradient & 0 NaNs!
    # b=6: zero legal actions (lc=0, hero_mask=True) + zero-padded desc_bk -> exact 0.0 & 0 NaNs!
    # b=7: active hero discard (lc=8) with zero-padded illegal slots k >= 8!
    B = 8
    rng = np.random.default_rng(2026)
    tok = jnp.asarray(
        rng.normal(0.0, 0.25, (B, 39, PUBLIC_WIRE_WIDTH)).astype(np.float32), dtype=jnp.bfloat16
    )
    ev = jnp.zeros((B, 72), dtype=jnp.uint32)
    el = jnp.ones((B,), dtype=jnp.int32)
    lcs_np = np.array([6, 5, 4, 3, 6, 1, 0, 8], dtype=np.int32)
    hero_np = np.array([True, True, True, True, False, True, True, True], dtype=np.bool_)

    # Explicitly zero-pad illegal slots on rows 6 and 7 to prove zero-NaN handling.
    desc_bk = np.full((B, 32, 16), -1, dtype=np.int8)
    desc_bk[6, :, :] = 0
    desc_bk[7, 8:, :] = 0
    for b in range(B):
        for k in range(int(lcs_np[b])):
            desc_bk[b, k, 1] = 1
            desc_bk[b, k, 3] = k
    desc_bk[1, 0, 1] = 3  # riichi
    desc_bk[2, 0, 1] = 9  # Tsumo win turn!
    desc_bk[3, 0, 1] = 5  # pon meld

    old_lp = np.full((B, 32), -1.0e30, dtype=np.float32)
    ks_lp = np.full((B, 32), -1.0e30, dtype=np.float32)
    # Inject -inf on invalid slots of rows 5..7 to prove NaN-free forward & backward!
    ks_lp[5, 1:] = -np.inf
    ks_lp[6, :] = -np.inf
    ks_lp[7, 8:] = -np.inf
    for b in range(B):
        lc = int(lcs_np[b])
        if lc > 0:
            raw_o = rng.normal(0.0, 0.5, size=(lc,)).astype(np.float32)
            raw_t = rng.normal(0.0, 0.8, size=(lc,)).astype(np.float32)
            old_lp[b, :lc] = np.asarray(jax.nn.log_softmax(jnp.asarray(raw_o)))
            ks_lp[b, :lc] = np.asarray(jax.nn.log_softmax(jnp.asarray(raw_t)))

    q_priv = np.zeros((B, 32), dtype=np.float32)
    for b in range(B):
        lc = int(lcs_np[b])
        if lc > 0:
            q_priv[b, :lc] = rng.normal(0.0, 0.3, size=(lc,)).astype(np.float32)

    ch_local = np.array([min(1, max(0, int(lc) - 1)) for lc in lcs_np], dtype=np.int32)
    adv_td = rng.normal(0.0, 0.6, size=(B,)).astype(np.float32)
    batch_kw: dict[str, Any] = {
        "tokens_bf16": tok,
        "events_u32": ev,
        "event_lens": el,
        "desc_bk": jnp.asarray(desc_bk),
        "legal_counts": jnp.asarray(lcs_np),
        "chosen_local": jnp.asarray(ch_local),
        "old_logp": jnp.asarray(old_lp),
        "ema_logp": jnp.asarray(old_lp),
        "q_priv": jnp.asarray(q_priv),
        "adv_td": jnp.asarray(adv_td),
        "hero_mask": jnp.asarray(hero_np),
        "rank4_soft_tgt": jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None], (B, 4, 4)),
        "hlgauss_tgt": jnp.zeros((B,), dtype=jnp.float32),
        "hlgauss_mask": jnp.ones((B,), dtype=jnp.float32),
        "b1_target_u8": jnp.zeros((B, 4, 37), dtype=jnp.uint8),
        "b2_wait_u64": jnp.zeros((B, 3, 2), dtype=jnp.uint32),
        "b2_danger_u64": jnp.zeros((B, 3, 2), dtype=jnp.uint32),
        "alpha_q": jnp.float32(0.0),
        "ent_scale": jnp.float32(0.0),
    }

    # Verify default OFF path has zero ks_* keys and finite loss/grads.
    val_and_grad_off = jax.jit(
        jax.value_and_grad(lambda p: actor_minibatch_loss(p, cfg, rl_cfg, **batch_kw), has_aux=True)
    )
    (loss_off, aux_off), g_off = val_and_grad_off(params)
    assert all(not k.startswith("ks_") and k != "loss_ks" for k in aux_off)
    assert bool(jnp.isfinite(loss_off))

    # Verify exact logit-space gradient d(L_ks)/d(z_S) across ALL [B, 32] entries via a
    # zero-valued additive probe on `out.action_logits`.
    ks_beta = jnp.float32(0.50)
    orig_fwd = _rl_loss_mod.forward_model

    def _loss_with_logit_probe(z_probe: jax.Array, use_ks_flag: bool):
        def _probed_fwd(*args, **kwargs):
            res = orig_fwd(*args, **kwargs)
            return res._replace(action_logits=res.action_logits + z_probe)

        _rl_loss_mod.forward_model = _probed_fwd
        try:
            return actor_minibatch_loss(
                params,
                cfg,
                rl_cfg,
                **batch_kw,
                ks_teacher_logp=(jnp.asarray(ks_lp) if use_ks_flag else None),
                ks_beta=(ks_beta if use_ks_flag else None),
            )
        finally:
            _rl_loss_mod.forward_model = orig_fwd

    z0 = jnp.zeros((B, 32), dtype=jnp.float32)
    (loss_pg_only, _), dz_pg = jax.jit(
        jax.value_and_grad(lambda z: _loss_with_logit_probe(z, False), has_aux=True)
    )(z0)
    (loss_with_ks, aux_ks), dz_total = jax.jit(
        jax.value_and_grad(lambda z: _loss_with_logit_probe(z, True), has_aux=True)
    )(z0)
    dz_ks = dz_total - dz_pg

    # Compute ground-truth closed-form (ks_beta / n_hero) * (pi_bk - p_T) on active hero rows.
    base_out = jax.jit(
        lambda p: orig_fwd(
            p,
            cfg,
            tok,
            events_u32=ev,
            event_lens=el,
            desc_bk=jnp.asarray(desc_bk),
            legal_counts=jnp.asarray(lcs_np),
            return_dense_bk=True,
            skip_value_head=True,
        )
    )(params)
    assert base_out.action_logits is not None
    slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
    valid_bk = slot_k < jnp.asarray(lcs_np)[:, None]
    active_b = (jnp.asarray(lcs_np) >= 2) & jnp.asarray(hero_np)
    n_hero = float(np.sum(hero_np))
    masked_s = jnp.where(valid_bk, base_out.action_logits, -1.0e30)
    logp_s = jnp.where(valid_bk, jax.nn.log_softmax(masked_s, axis=-1), -1.0e30)
    pi_s = jnp.where(valid_bk, jnp.exp(logp_s), 0.0)
    p_t = jnp.where(valid_bk & active_b[:, None], jnp.exp(jnp.where(valid_bk, ks_lp, -1.0e30)), 0.0)
    expected_dz_ks = jnp.where(
        valid_bk & active_b[:, None],
        (float(ks_beta) / n_hero) * (pi_s - p_t),
        0.0,
    )

    assert bool(jnp.all(jnp.isfinite(dz_ks))), "Non-finite logit gradient in ks loss!"
    max_grad_err = float(jnp.max(jnp.abs(dz_ks - expected_dz_ks)))
    assert max_grad_err < 1.0e-5, f"Exact logit gradient mismatch: max_err={max_grad_err:.2e}"

    # Explicitly confirm win turn (row 2) received non-zero KS gradient (NOT masked by mask_win_reg).
    assert float(jnp.max(jnp.abs(dz_ks[2, :4]))) > 1.0e-4, (
        "Win turn row 2 did not receive kickstarting gradient!"
    )
    # Explicitly confirm exact 0.0 gradient on illegal slots, opponent row 4, lc=1 row 5, lc=0 row 6.
    assert float(jnp.max(jnp.abs(jnp.where(valid_bk, 0.0, dz_ks)))) == 0.0
    assert float(jnp.max(jnp.abs(dz_ks[4]))) == 0.0
    assert float(jnp.max(jnp.abs(dz_ks[5]))) == 0.0
    assert float(jnp.max(jnp.abs(dz_ks[6]))) == 0.0

    # Verify parameter gradients are 100% finite (zero NaNs even with lc=0/1 & -inf padding).
    val_and_grad_ks = jax.jit(
        jax.value_and_grad(
            lambda p: actor_minibatch_loss(
                p, cfg, rl_cfg, **batch_kw, ks_teacher_logp=jnp.asarray(ks_lp), ks_beta=ks_beta
            ),
            has_aux=True,
        )
    )
    (_, aux_ks_p), g_ks_p = val_and_grad_ks(params)
    for k_p, g_leaf in g_ks_p.items():
        assert bool(jnp.all(jnp.isfinite(g_leaf))), f"Non-finite param grad on {k_p}"

    # Verify telemetry exactness (`loss_ks`, `ks_kl_fwd`, `ks_top1_agree`, `ks_grad_ratio`).
    expected_loss_ks = float(loss_with_ks - loss_pg_only)
    assert abs(float(aux_ks["loss_ks"]) - expected_loss_ks) < 1.0e-5
    exp_g_ks_norm = float(jnp.linalg.norm(dz_ks))
    exp_g_pg_norm = float(jnp.linalg.norm(dz_pg))
    exp_ratio = exp_g_ks_norm / max(exp_g_pg_norm, 1.0e-12)
    got_ratio = float(aux_ks["ks_grad_ratio"])
    assert math.isfinite(got_ratio) and abs(got_ratio - exp_ratio) < 1.0e-4, (
        f"ks_grad_ratio mismatch: got={got_ratio:.6f}, exp={exp_ratio:.6f}"
    )
    assert abs(float(aux_ks["ks_g_ks_sq"]) - exp_g_ks_norm**2) < 1.0e-5
    assert abs(float(aux_ks["ks_g_pg_sq"]) - exp_g_pg_norm**2) < 1.0e-5
    assert 0.0 <= float(aux_ks["ks_top1_agree"]) <= 1.0
    assert float(aux_ks_p["ks_kl_fwd"]) > 0.0

    # Verify ragged path (use_dense_bk=False) raises ValueError when use_ks=True.
    ragged_kw = dict(batch_kw)
    ragged_kw["desc_bk"] = None
    ragged_kw["desc_i8"] = jnp.full((B * 8, 16), -1, dtype=jnp.int8)
    ragged_kw["cand_game_id"] = jnp.repeat(jnp.arange(B, dtype=jnp.int32), 8)
    ragged_kw["chosen_flat"] = jnp.arange(B, dtype=jnp.int32) * 8
    ragged_kw["chosen_local"] = None
    ragged_kw["old_logp"] = jnp.full((B * 8,), -math.log(8.0), dtype=jnp.float32)
    ragged_kw["ema_logp"] = jnp.full((B * 8,), -math.log(8.0), dtype=jnp.float32)
    ragged_kw["q_priv"] = jnp.zeros((B * 8,), dtype=jnp.float32)
    raised = False
    try:
        actor_minibatch_loss(
            params, cfg, rl_cfg, **ragged_kw, ks_teacher_logp=jnp.asarray(ks_lp), ks_beta=ks_beta
        )
    except ValueError:
        raised = True
    assert raised, "Expected ValueError when kickstarting is invoked on ragged (non-dense) path"
    del g_off

    print(
        "[PASS] 2. Kickstart Loss, Exact Grad & Zero-NaN Edge Cases "
        f"(max_grad_err={max_grad_err:.2e}, ks_grad_ratio={got_ratio:.3f}, "
        f"loss_ks={float(aux_ks['loss_ks']):.4f}) [{time.perf_counter() - t0:.2f}s]"
    )


class _TinyKsPool:
    """Fast deterministic mock pool for 2-gen CPU kickstarting cutoff & compaction tests."""

    def __init__(self, batch: int = 8, num_cohorts: int = 2) -> None:
        self.batch_per_cohort = batch
        self.num_cohorts = num_cohorts
        self._step = [0] * num_cohorts
        self._views = [self._make_view(c) for c in range(num_cohorts)]

    def _make_view(self, c: int) -> dict[str, np.ndarray]:
        B = self.batch_per_cohort
        rng = np.random.default_rng(700 + c * 53 + self._step[c])
        lcs = np.full((B,), 4, dtype=np.int32)
        lcs[0] = 1  # include forced single-action row to exercise active-hero compaction
        desc_bk = np.full((B, 32, 16), -1, dtype=np.int8)
        aids_bk = np.full((B, 32), -1, dtype=np.int32)
        for b in range(B):
            for k in range(int(lcs[b])):
                desc_bk[b, k, 1] = 1
                desc_bk[b, k, 3] = k
                aids_bk[b, k] = k
        b1 = np.zeros((B, 4, 37), dtype=np.uint8)
        b1[:, :, 0:8] = 1
        term = np.zeros((B,), dtype=np.uint8)
        if self._step[c] > 0 and (self._step[c] % 2 == 0):
            term[:] = 1
        tok_pub = rng.integers(0x3C00, 0x3E00, size=(B, 39, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
        return {
            "tok_pub_u16": tok_pub,
            "tok_pub_pad128_u16": tok_pub.copy(),
            "priv_extra_u16": rng.integers(0x3C00, 0x3E00, size=(B, 39, 16), dtype=np.uint16),
            "events_u32": np.zeros((B, 72), dtype=np.uint32),
            "event_lens": np.ones((B,), dtype=np.int32),
            "desc_bk": desc_bk,
            "cand_action_id_bk": aids_bk,
            "legal_counts": lcs,
            "b1_cd1_u8": b1,
            "b2_wait_u64": np.zeros((B, 3), dtype=np.uint64),
            "b2_danger_u64": np.zeros((B, 3), dtype=np.uint64),
            "actor_seat": (np.arange(B, dtype=np.int32) + self._step[c]) & 3,
            "prev_actor_seat": np.arange(B, dtype=np.int32) & 3,
            "term_done": term,
            "kyoku_done": term,
            "term_rank4": np.tile(np.array([0, 1, 2, 3], dtype=np.int8), (B, 1)),
            "ds4_pts": np.zeros((B, 4), dtype=np.float32),
            "scores4": np.full((B, 4), 250, dtype=np.int32),
            "quad_gen": np.ones((B,), dtype=np.int32),
            "round_key": np.zeros((B,), dtype=np.int32),
            "init_dealer": np.zeros((B,), dtype=np.int32),
            "kyotaku": np.zeros((B,), dtype=np.int32),
            "step_call_opp": np.ones((B,), dtype=np.uint8),
            "step_call_chosen": np.zeros((B,), dtype=np.uint8),
            "step_riichi_opp": np.ones((B,), dtype=np.uint8),
            "step_riichi_ch": np.zeros((B,), dtype=np.uint8),
            "step_win_legal": np.zeros((B,), dtype=np.uint8),
            "step_win_chosen": np.zeros((B,), dtype=np.uint8),
            "step_ron": np.zeros((B,), dtype=np.uint8),
            "step_tsumo": np.zeros((B,), dtype=np.uint8),
            "is_terminated": np.zeros((B,), dtype=np.uint8),
        }

    def reset_cohort(self, c: int, encode_priv: bool = True, skip_compact: bool = False) -> None:
        del encode_priv, skip_compact
        self._step[c] = 0
        self._views[c] = self._make_view(c)

    def step_and_encode(
        self,
        c: int,
        acts: np.ndarray,
        encode_priv: bool = True,
        auto_reset: bool = True,
        skip_compact: bool = False,
    ) -> None:
        del acts, encode_priv, auto_reset, skip_compact
        self._step[c] += 1
        self._views[c] = self._make_view(c)

    def views(self, c: int) -> dict[str, np.ndarray]:
        return self._views[c]


def test_3_schedule_kl_ema_suppression_and_trap_d() -> None:
    """Verify config validation, linear/cosine schedule, `kl_ema` suppression, and Trap D."""
    t0 = time.perf_counter()

    # Config validation checks.
    bad_configs = [
        {"kickstart_beta_start": -0.1, "kickstart_teacher_ckpt": "__synthetic__"},
        {"kickstart_beta_start": 0.5, "kickstart_teacher_ckpt": ""},
        {"kickstart_temp": 0.0},
        {"kickstart_temp": float("nan")},
        {"kickstart_temp": float("inf")},
        {"kickstart_decay_gens": -1},
        {"kickstart_schedule": "exponential"},
    ]
    for bad in bad_configs:
        raised = False
        try:
            V72RlConfig(**bad)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for invalid config kwargs: {bad}"

    # Default OFF: kickstart_beta == 0.0 and kl_ema_beta untouched.
    cfg_off = V72RlConfig(gens=2560, kl_ema_beta=0.05, kl_ema_end=-1.0)
    s_off = generation_schedule(1, cfg_off)
    assert s_off["kickstart_beta"] == 0.0
    assert abs(s_off["kl_ema_beta"] - 0.05) < 1.0e-12

    # Linear schedule + kl_ema suppression: 0.0 -> 0.5*kl_ema -> 1.0*kl_ema.
    cfg_lin = V72RlConfig(
        gens=2560,
        critic_warmup_gens=0,
        kl_ema_beta=0.05,
        kl_ema_end=-1.0,
        kickstart_teacher_ckpt="__synthetic__",
        kickstart_beta_start=0.50,
        kickstart_decay_gens=1280,
        kickstart_schedule="linear",
        kickstart_suppress_kl_ema=True,
    )
    s1 = generation_schedule(1, cfg_lin)
    s641 = generation_schedule(641, cfg_lin)
    s1280 = generation_schedule(1280, cfg_lin)
    s1281 = generation_schedule(1281, cfg_lin)
    assert abs(s1["kickstart_beta"] - 0.50) < 1.0e-12
    assert abs(s1["kl_ema_beta"] - 0.0) < 1.0e-12
    assert abs(s641["kickstart_beta"] - 0.25) < 1.0e-12
    assert abs(s641["kl_ema_beta"] - 0.025) < 1.0e-12
    assert abs(s1280["kickstart_beta"] - (0.50 / 1280.0)) < 1.0e-12
    assert s1280["kl_ema_beta"] > 0.049
    assert s1281["kickstart_beta"] == 0.0
    assert abs(s1281["kl_ema_beta"] - 0.05) < 1.0e-12

    # Cosine schedule + critic_warmup_gens offset.
    cfg_cos = V72RlConfig(
        gens=2560,
        critic_warmup_gens=10,
        kl_ema_beta=0.05,
        kl_ema_end=-1.0,
        kickstart_teacher_ckpt="__synthetic__",
        kickstart_beta_start=0.50,
        kickstart_decay_gens=1280,
        kickstart_schedule="cosine",
        kickstart_suppress_kl_ema=True,
    )
    sc_cw = generation_schedule(10, cfg_cos)
    sc_1 = generation_schedule(11, cfg_cos)  # rl_gen=1
    sc_mid = generation_schedule(651, cfg_cos)  # rl_gen=641 -> frac=0.5 -> cos(pi/2)=0 -> 0.25
    sc_end = generation_schedule(1291, cfg_cos)  # rl_gen=1281 > 1280 -> 0.0
    assert sc_cw["critic_only"] is True and sc_cw["kickstart_beta"] == 0.0
    assert abs(sc_1["kickstart_beta"] - 0.50) < 1.0e-12 and abs(sc_1["kl_ema_beta"] - 0.0) < 1.0e-12
    assert abs(sc_mid["kickstart_beta"] - 0.25) < 1.0e-12
    assert abs(sc_mid["kl_ema_beta"] - 0.025) < 1.0e-12
    assert sc_end["kickstart_beta"] == 0.0 and abs(sc_end["kl_ema_beta"] - 0.05) < 1.0e-12

    # Suppress=False keeps full kl_ema from Gen 1.
    cfg_nosup = V72RlConfig(
        gens=2560,
        critic_warmup_gens=0,
        kl_ema_beta=0.05,
        kl_ema_end=-1.0,
        kickstart_teacher_ckpt="__synthetic__",
        kickstart_beta_start=0.50,
        kickstart_decay_gens=1280,
        kickstart_suppress_kl_ema=False,
    )
    sn1 = generation_schedule(1, cfg_nosup)
    assert abs(sn1["kickstart_beta"] - 0.50) < 1.0e-12
    assert abs(sn1["kl_ema_beta"] - 0.05) < 1.0e-12

    print(
        f"[PASS] 3. Schedule, Config Validation & kl_ema Suppression [{time.perf_counter() - t0:.2f}s]"
    )


def test_4_trainer_trap_d_cutoff_zero_calls_and_compaction_parity() -> None:
    """Verify Trap D, 2-gen cutoff (1 call Gen 1 -> 0 calls Gen 2), compaction & dual warmup."""
    t0 = time.perf_counter()
    a_cfg = V72ModelConfig(width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=False)
    q_cfg = V72ModelConfig(width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=True)
    rl_ks = V72RlConfig(
        gens=4,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        critic_replay_gens=0,
        kl_ema_beta=0.05,
        kl_ema_end=-1.0,
        kl_ema_power=0.0,
        use_vgrp=False,
        kickstart_teacher_ckpt="__synthetic__",
        kickstart_beta_start=0.50,
        kickstart_temp=1.75,
        kickstart_decay_gens=1,
        kickstart_schedule="linear",
        kickstart_suppress_kl_ema=True,
    )
    ap = init_model_params(a_cfg, seed=81)
    qp = init_model_params(q_cfg, seed=82)
    st = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=83)
    tr = Hydra3TpuTrainer(a_cfg, q_cfg, rl_ks, pack_steps=2, seed=84, auto_warmup_compile=False)

    # Trap D assertion: _use_dynamic_kl_ema MUST be True even though kl_ema_end == -1.0!
    assert tr._has_kickstart is True
    assert tr._use_dynamic_kl_ema is True, (
        "Trap D bug: _use_dynamic_kl_ema is False when kickstart_suppress_kl_ema=True & kl_ema_end=-1.0!"
    )

    # Verify compacted vs full H711 teacher parity on n_grp_total == 4 (can_compact_ema=True, 3 compact groups).
    assert tr._ks_teacher_full_fn is not None and tr._ks_teacher_compact_fn is not None
    rng = np.random.default_rng(85)
    G = (rl_ks.num_cohorts * rl_ks.horizon) // tr.pack_steps
    Bm = tr.pack_steps * rl_ks.batch_per_cohort
    tok_g = jnp.asarray(
        rng.normal(0.0, 0.3, (G, Bm, 39, PUBLIC_WIRE_WIDTH)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    desc_g = np.full((G, Bm, 32, 16), -1, dtype=np.int8)
    lc_g = np.full((G, Bm), 4, dtype=np.int32)
    hero_g = np.ones((G, Bm), dtype=np.bool_)
    # Mark 25% of rows inactive (lc=1 or non-hero) so active rows fit inside 3/4 compaction bucket.
    hero_g[0, :] = False
    lc_g[1, :4] = 1
    for g_i in range(G):
        for b_i in range(Bm):
            for k in range(int(lc_g[g_i, b_i])):
                desc_g[g_i, b_i, k, 1] = 1
                desc_g[g_i, b_i, k, 3] = k
    pkt_test = PackedRolloutGroup(
        tok_pub_bf16=tok_g,
        priv_extra_bf16=jnp.zeros((G, Bm, 39, 16), dtype=jnp.bfloat16),
        events_u32=jnp.zeros((G, Bm, 72), dtype=jnp.uint32),
        event_lens=jnp.ones((G, Bm), dtype=jnp.int32),
        desc_bk=jnp.asarray(desc_g),
        legal_counts=jnp.asarray(lc_g),
        b1_cd1_u8=jnp.zeros((G, Bm, 4, 37), dtype=jnp.uint8),
        b2_wait_u32=jnp.zeros((G, Bm, 3, 2), dtype=jnp.uint32),
        b2_danger_u32=jnp.zeros((G, Bm, 3, 2), dtype=jnp.uint32),
        actor_seat=jnp.zeros((G, Bm), dtype=jnp.int32),
    )
    cmp_pair = _build_ema_compact_indices(lc_g, hero_g, G, tr._ema_compact_groups, Bm)
    assert cmp_pair is not None
    lp_full = tr._ks_teacher_full_fn(pkt_test)
    lp_cmp = tr._ks_teacher_compact_fn(pkt_test, jnp.asarray(cmp_pair[0]), jnp.asarray(cmp_pair[1]))
    act_mask = (lc_g >= 2) & hero_g
    cmp_diff = float(jnp.max(jnp.abs(lp_full[act_mask] - lp_cmp[act_mask])))
    assert cmp_diff < 1.0e-6, f"Compacted vs full H711 teacher mismatch: {cmp_diff:.2e}"

    # Verify dual warmup compile succeeds cleanly (both ks_active=True and ks_active=False lowered).
    warm_t = tr.warmup_compile(
        st,
        force_on_cpu=True,
        use_host_partition=False,
        use_2cohort_forks=False,
        use_flat_rollout=False,
        use_flat_raw_k=False,
    )
    assert "compile_ks_teacher_full_s" in warm_t, (
        f"Missing compile_ks_teacher_full_s in warmup: {sorted(warm_t)}"
    )
    assert "compile_actor_mb_step_ks_s" in warm_t, (
        f"Missing compile_actor_mb_step_ks_s in warmup: {sorted(warm_t)}"
    )
    assert "compile_actor_mb_step_s" in warm_t, (
        f"Missing compile_actor_mb_step_s in warmup: {sorted(warm_t)}"
    )

    # Wrap teacher call sites to prove Gen 1 calls H711 once and Gen 2 calls H711 EXACTLY 0 times!
    teacher_calls = {"count": 0}
    orig_full = tr._ks_teacher_full_fn
    orig_cmp = tr._ks_teacher_compact_fn
    orig_cmp_sp = tr._ks_teacher_compact_sp_fn

    def _wrap_teacher(fn: Any):
        def _wrapped(*args, **kwargs):
            teacher_calls["count"] += 1
            return fn(*args, **kwargs)

        return _wrapped

    tr._ks_teacher_full_fn = _wrap_teacher(orig_full)
    if orig_cmp is not None:
        tr._ks_teacher_compact_fn = _wrap_teacher(orig_cmp)
    if orig_cmp_sp is not None:
        tr._ks_teacher_compact_sp_fn = _wrap_teacher(orig_cmp_sp)

    pool = _TinyKsPool(batch=8, num_cohorts=2)
    st, m1 = tr.run_generation(st, pool, gen=1)
    assert abs(m1["kickstart_beta"] - 0.50) < 1.0e-7, f"Gen 1 kickstart_beta={m1['kickstart_beta']}"
    assert abs(m1["kl_ema_beta"] - 0.0) < 1.0e-7, f"Gen 1 kl_ema_beta={m1['kl_ema_beta']}"
    assert m1["ks_loss"] > 0.0 and math.isfinite(m1["ks_loss"]), f"Gen 1 ks_loss={m1['ks_loss']}"
    assert m1["ks_kl_fwd"] > 0.0 and math.isfinite(m1["ks_kl_fwd"])
    assert 0.0 <= m1["ks_top1_agree"] <= 1.0
    assert m1["ks_grad_ratio"] >= 0.0 and math.isfinite(m1["ks_grad_ratio"])
    assert m1["kickstart_ms"] > 0.0
    assert teacher_calls["count"] == 1 and tr._ks_teacher_calls == 1, (
        f"Expected exactly 1 H711 teacher call at Gen 1, got proxy={teacher_calls['count']} "
        f"counter={tr._ks_teacher_calls}"
    )

    st, m2 = tr.run_generation(st, pool, gen=2)
    assert m2["kickstart_beta"] == 0.0, f"Gen 2 kickstart_beta={m2['kickstart_beta']}"
    assert abs(m2["kl_ema_beta"] - 0.05) < 1.0e-7, f"Gen 2 kl_ema_beta={m2['kl_ema_beta']}"
    assert m2["ks_loss"] == 0.0, f"Gen 2 ks_loss={m2['ks_loss']}"
    assert m2["ks_kl_fwd"] == 0.0
    assert m2["ks_top1_agree"] == 0.0
    assert m2["ks_grad_ratio"] == 0.0
    assert m2["kickstart_ms"] == 0.0
    assert teacher_calls["count"] == 1 and tr._ks_teacher_calls == 1, (
        f"Expected 0 H711 teacher calls at Gen 2 (cumulative 1), got proxy={teacher_calls['count']} "
        f"counter={tr._ks_teacher_calls}"
    )
    tr.close()

    print(
        "[PASS] 4. Trainer Trap D, 2-Gen Cutoff & Compaction Parity "
        f"(cmp_diff={cmp_diff:.1e}, gen1_ks_loss={m1['ks_loss']:.4f}, "
        f"gen1_calls=1, gen2_calls=0) [{time.perf_counter() - t0:.2f}s]"
    )


def main() -> None:
    t_all = time.perf_counter()
    test_1_trap_b_wire_v4_v7_bit_exact_parity()
    test_2_kickstart_loss_exact_grad_and_nan_edge_cases()
    test_3_schedule_kl_ema_suppression_and_trap_d()
    test_4_trainer_trap_d_cutoff_zero_calls_and_compaction_parity()
    print(f"ALL ONLINE KICKSTARTING H711 TESTS PASSED in {time.perf_counter() - t_all:.2f}s")


if __name__ == "__main__":
    main()
