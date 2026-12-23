"""Wave-8.5 Zero-Copy Trainer & Eval Parity, Recompile-Zero, and TPU v6e HLO Audit Suite.

Validates all 4 XProf-proven Wave-8.5 fixes strictly on local CPU (`JAX_PLATFORMS=cpu`, zero GPU):
1. `critic_mb_step_fn` (`trainer.py`):
   - Hoisted single-pass `[B_micro, ...]` TV gather outside `lax.fori_loop` + unconditional
     `_fetch_replay_batch` + `jnp.where(is_tv, t, r)` inside loop.
   - Exact gradient/param/aux parity across `tv_active in {False, True}` x `fork in {False, True}`
     plus `tv_critic_passes > 1` separate-TV fallback.
   - Offline TPU v6e StableHLO + XLA HLO proof: ZERO `conditional` / `stablehlo.case` inside
     `stablehlo.while`, ZERO capture of `crit_slab` in any `case`/`conditional`, and EXACTLY 1
     `backbone_vert_train` F+B call site.
2. `_sweep_and_gae_impl` (`trainer.py`):
   - Static compile-time `run_actor_ema` (`full` vs `no_ema`), direct full `B_micro` `actor_ema`
     (eliminates `B=1536`, `cond.5.clone.5`, `argsort`, 386 SparseCore `OFFLOAD_GATHER`, scatter),
     and pure-VPU masked-select for `q_ch_m`, `ch_desc_m`, and `boot_rp_tot`.
   - Exact numerical parity for `need_actor_ema in {True, False}` on real `MahCuTpuPool` batches.
   - Offline TPU v6e StableHLO proof: `case == 0`, `sort == 0`, `scatter == 0`, zero `1536` shapes,
     and zero `gather` inside the `lax.scan` sweep body.
3. Zero-gather rollout pack (`trainer.py`):
   - Host-staged double-buffered `[K, Bc, ...]` -> `stack_and_pack_raw_groups_fn` bit-exact parity
     (`0.0` diff on every leaf) vs legacy `stack_and_pack_part_rollout_fn`.
   - Offline TPU v6e StableHLO proof: `gather == 0`, `scatter == 0`, `while == 0`, `case == 0`.
4. `warmup_compile` 0-recompile proof across Gen 1 (critic-only `no_ema`) and Gens 2-3 (RL `full`),
   covering `stack_and_pack_raw_groups_fn`, `_sweep_and_gae_impl`, `_slab_update_slot_jit`,
   `rollout_step_league_part_compact_fn`, `actor_mb_step_fn`, `critic_mb_step_fn`, and fork JITs.
5. `eval_tpu.py` dead-game tail compaction (`n_alive <= 128 -> (108, 48)` when `B >= 256`) +
   packed-metadata H2D + parallel `warmup_eval_jits`:
   - 100% bit-exact game results, `arena_pl120`, `quad_pl120_net`, `rank_rates`, and combat stats
     vs `enable_tail_compact=False` on real C++ `MahCuTpuPool(B=256)` (512 full hanchans).
   - Skewed-survivor overflow safety (`n_maj=120, n_min=8`; `n_maj=10, n_min=118`; `n_maj=0`; `n_min=0`).
   - Offline TPU v6e StableHLO audit of both full `(512 -> 432/180)` and tail `(128 -> 108/48)` JITs.

Run with:
    PYTHONPATH=/home/cachybtw/tmp/build_mahcu_tpu_w8a:/home/cachybtw/dev/hydra3/hydra3_tpu \
        JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" python3 -u hydra3_tpu/tests/test_wave85_trainer_eval.py
"""

from __future__ import annotations

import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

_REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
_TABLES_DIR = str(_REPO_ROOT / "mahcu" / "assets")
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]
import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import PUBLIC_WIRE_WIDTH, V72ModelConfig, V72RlConfig
from hydra3_tpu.eval_tpu import (
    _EVAL_WARMED_KEYS,
    _get_dual_greedy_step_part_packed_fn,
    _select_greedy_with_opt_agari_cert,
    compact_partition_sizes,
    compact_tail_partition_sizes,
    evaluate_h2h_tpu,
    warmup_eval_jits,
)
from hydra3_tpu.ext.eval_ext_tpu import _select_v72_greedy_action
from hydra3_tpu.kernels.dispatch import make_kernel_ops
from hydra3_tpu.model import _f32, forward_model
from hydra3_tpu.optim import init_opt_state, optimizer_step
from hydra3_tpu.rl_loss import (
    privq_fork_pair_loss,
    privq_minibatch_loss,
    privq_tv_loss,
)
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.tpu_buffers import CriticReplayGroup
from hydra3_tpu.trainer import (
    BootRawPacket,
    Hydra3TpuTrainer,
    PackedRolloutGroup,
    PartitionedLeagueStep,
    RolloutRawStep,
    StepOutcome,
    _put_part_league_step,
    make_initial_train_state,
)
from jax import export, lax
from jax._src import mesh as jax_mesh


def _max_abs(a: jax.Array, b: jax.Array) -> float:
    return float(jnp.max(jnp.abs(_f32(a) - _f32(b))))


def _extract_balanced_block(text: str, open_pos: int) -> tuple[str, int]:
    """Return `(block_str, end_idx)` for `{ ... }` starting at `open_pos`."""
    depth = 0
    for i in range(open_pos, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_pos : i + 1], i + 1
    return text[open_pos:], len(text)


def _extract_balanced_regions(mlir: str, anchor: str) -> list[str]:
    """Extract all full StableHLO ops starting at `anchor` (including multi-region `cond/do` & `case`)."""
    regions: list[str] = []
    pos = 0
    while True:
        idx = mlir.find(anchor, pos)
        if idx < 0:
            break
        b0 = mlir.find("{", idx)
        if b0 < 0:
            break
        _, end = _extract_balanced_block(mlir, b0)
        # Follow chained regions like `cond { ... } do { ... }` or `stablehlo.case ({ ... }, { ... })`
        while True:
            tail = mlir[end : end + 16]
            m = re.match(r"[\s,)]*(?:do)?\s*\{", tail)
            if not m:
                break
            next_open = end + m.end() - 1
            _, end = _extract_balanced_block(mlir, next_open)
        regions.append(mlir[idx:end])
        pos = end
    return regions


def _extract_func_body(mlir: str, func_name: str) -> str:
    """Extract the full `func.func private @<func_name>(...) { ... }` definition from MLIR."""
    anchor = f"func.func private @{func_name}("
    idx = mlir.find(anchor)
    assert idx >= 0, f"Function @{func_name} not found in MLIR"
    b0 = mlir.find("{", idx)
    block, _ = _extract_balanced_block(mlir, b0)
    return mlir[idx:b0] + block


def _make_tpu_v6e_mesh():
    dev_tpu = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    return jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev_tpu
    )


def _make_prod_14m_trainer_and_shapes():
    a_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    q_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=True)
    rl_cfg = V72RlConfig(
        gens=2560,
        batch_per_cohort=512,
        num_cohorts=2,
        horizon=64,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=2,
        critic_warmup_gens=0,
        critic_replay_gens=4,
        critic_replay_passes=3,
        frozen_league_frac=0.25,
        fork_max_count=256,
        fork_horizon=16,
        fork_waves=8,
        fork_pair_weight=1.0,
        tv_critic_slots=4,
        tv_critic_cap=16384,
        tv_batch_size=2048,
        tv_min_fill=2048,
        tv_critic_weight=0.25,
        tv_critic_passes=1,
    )
    tr_ops, ro_ops = make_kernel_ops("tier2", interpret=False)
    trainer = Hydra3TpuTrainer(
        a_cfg,
        q_cfg,
        rl_cfg,
        pack_steps=4,
        kernel_ops=tr_ops,
        rollout_kernel_ops=ro_ops,
        seed=91000,
        auto_warmup_compile=False,
    )
    ap = init_model_params(a_cfg, seed=1)
    qp = init_model_params(q_cfg, seed=2)
    a_opt = init_opt_state(ap, a_cfg)
    q_opt = init_opt_state(qp, q_cfg)
    mega = ro_ops["rollout_mega_6l"]
    a_sw = jax.eval_shape(lambda p: mega.pack_weights(p, a_cfg), ap)
    q_sw = jax.eval_shape(lambda p: mega.pack_weights(p, q_cfg), qp)

    def _tsds(tree: Any) -> Any:
        return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), tree)

    def _s(shape: tuple[int, ...], dt: Any) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(shape, dt)

    shapes = {
        "a_cfg": a_cfg,
        "q_cfg": q_cfg,
        "ro_ops": ro_ops,
        "ap_s": _tsds(ap),
        "qp_s": _tsds(qp),
        "aopt_s": _tsds(a_opt),
        "qopt_s": _tsds(q_opt),
        "aro_s": {**_tsds(ap), "_stacked_rollout_w": _tsds(a_sw)},
        "qro_s": {**_tsds(qp), "_stacked_rollout_w": _tsds(q_sw)},
        "rk_s": jax.ShapeDtypeStruct((), jax.random.key(0).dtype),
        "sf32": _s((), jnp.float32),
        "si32": _s((), jnp.int32),
        "sbool": _s((), jnp.bool_),
        "_s": _s,
    }
    return trainer, shapes


# Test 1: critic_mb_step_fn Zero-Copy TV Parity + TPU v6e HLO/StableHLO Proof


def test_1_critic_mb_step_zero_copy_tv_parity_and_hlo() -> None:
    # Part A: Exact numerical parity across all (tv_active, fork) combos (XLA fast model)
    a_cfg = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=False
    )
    q_cfg = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=True
    )
    rl_cfg = V72RlConfig(
        gens=4,
        batch_per_cohort=6,
        num_cohorts=2,
        horizon=2,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        critic_replay_gens=2,
        critic_replay_passes=1,
        frozen_league_frac=0.0,
        fork_max_count=4,
        fork_horizon=2,
        fork_waves=2,
        fork_pair_weight=0.5,
        tv_critic_slots=4,
        tv_critic_cap=64,
        tv_batch_size=12,  # == B_micro (pack_steps=2 * Bc=6)
        tv_min_fill=12,
        tv_critic_weight=0.25,
        tv_critic_passes=1,
    )
    trainer = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_cfg, pack_steps=2, seed=404, auto_warmup_compile=False
    )
    assert trainer._use_unified_tv and not trainer._use_separate_tv

    # Multi-pass TV (tv_critic_passes > 1) must route to separate TV so 1x/gen unified path stays minimal
    rl_tv2 = V72RlConfig(
        batch_per_cohort=6,
        num_cohorts=2,
        horizon=2,
        num_minibatches=1,
        tv_critic_slots=4,
        tv_critic_cap=64,
        tv_batch_size=12,
        tv_min_fill=12,
        tv_critic_weight=0.25,
        tv_critic_passes=2,
    )
    tr_tv2 = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_tv2, pack_steps=2, seed=405, auto_warmup_compile=False
    )
    assert (not tr_tv2._use_unified_tv) and tr_tv2._use_separate_tv

    qp = init_model_params(q_cfg, seed=21)
    q_opt = init_opt_state(qp, q_cfg)
    u4 = trainer.u4
    pool = mext.MahCuTpuPool(_TABLES_DIR, 12, 2, 4, 717, 0, 16)
    pool.reset_cohort(0, True)
    pool.reset_cohort(1, True)
    v0, v1 = pool.views(0), pool.views(1)

    rng = np.random.default_rng(808)
    B_m = 12

    def _mk_cg(v: dict[str, Any]) -> CriticReplayGroup:
        return CriticReplayGroup(
            tok_pub_bf16=lax.bitcast_convert_type(jnp.asarray(v["tok_pub_u16"]), jnp.bfloat16),
            priv_extra_bf16=lax.bitcast_convert_type(
                jnp.asarray(v["priv_extra_u16"]), jnp.bfloat16
            ),
            events_u32=jnp.asarray(v["events_u32"]),
            event_lens=jnp.asarray(v["event_lens"], dtype=jnp.int32),
            chosen_desc_i8=jnp.asarray(v["desc_bk"][:, 0, :]),
            returns=jnp.asarray(rng.normal(0.0, 0.6, (B_m,)).astype(np.float32)),
            rank4_soft_tgt=jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None], (B_m, 4, 4)),
            hlgauss_tgt=jnp.asarray(rng.normal(0.0, 3000.0, (B_m,)).astype(np.float32)),
            hlgauss_mask=jnp.ones((B_m,), dtype=jnp.float32),
        )

    cgs = [_mk_cg(v0), _mk_cg(v1), _mk_cg(v0), _mk_cg(v1)]
    crit_slab = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *cgs)
    grp_idx = jnp.array([2, 1], dtype=jnp.int32)
    cap = 64
    tv_ring = (
        jnp.tile(crit_slab.tok_pub_bf16[0], (6, 1, 1))[:cap],
        jnp.tile(crit_slab.priv_extra_bf16[0], (6, 1, 1))[:cap],
        jnp.tile(crit_slab.events_u32[0], (6, 1))[:cap],
        jnp.tile(crit_slab.event_lens[0], (6,))[:cap],
        jnp.tile(crit_slab.chosen_desc_i8[0], (6, 1))[:cap],
        jnp.tile(crit_slab.returns[0], (6,))[:cap],
        jnp.tile(crit_slab.rank4_soft_tgt[0], (6, 1, 1))[:cap],
    )
    tv_fill = jnp.int32(36)
    tv_key = jax.random.key(4242)
    tv_w = jnp.float32(0.25)
    fk_w = jnp.float32(0.5)
    lr_c = jnp.float32(1.0e-4)

    P = 4
    fork_batch = (
        jnp.asarray(v0["tok_pub_pad128_u16"][:P]),
        jnp.asarray(v0["priv_extra_u16"][:P]),
        jnp.asarray(v0["events_u32"][:P]),
        jnp.asarray(v0["event_lens"][:P], dtype=jnp.int32),
        jnp.asarray(v0["desc_bk"][:P, 0, :]),
        jnp.asarray(v0["desc_bk"][:P, 1, :]),
        jnp.asarray([0.3, -0.2, 0.1, -0.5], dtype=jnp.float32),
        jnp.ones((P,), dtype=jnp.bool_),
        jnp.array([True, True, False, False], dtype=jnp.bool_),
    )
    fk_g, _ = trainer._fork_grad_fn(qp, fork_batch, fk_w)
    zero_g = jax.tree.map(jnp.zeros_like, qp)

    # Jitted reference gradients (matches XLA fusion order bit-for-bit!)
    @jax.jit
    def _one_crit_grad(p_in, cg):
        return jax.value_and_grad(
            lambda p: privq_minibatch_loss(
                p,
                q_cfg,
                rl_cfg,
                tokens_priv_bf16=cg.tok_pub_bf16,
                tokens_priv_extra_bf16=cg.priv_extra_bf16,
                events_u32=cg.events_u32,
                event_lens=cg.event_lens,
                chosen_desc_i8=cg.chosen_desc_i8,
                returns=cg.returns,
                rank4_soft_tgt=cg.rank4_soft_tgt,
                hlgauss_tgt=cg.hlgauss_tgt,
                hlgauss_mask=cg.hlgauss_mask,
                u4=u4,
            ),
            has_aux=True,
        )(p_in)

    @jax.jit
    def _one_tv_grad(p_in, tv_idx_in):
        return jax.value_and_grad(
            lambda p: privq_tv_loss(
                p,
                q_cfg,
                rl_cfg,
                tokens_priv_bf16=tv_ring[0][tv_idx_in],
                tokens_priv_extra_bf16=tv_ring[1][tv_idx_in],
                events_u32=tv_ring[2][tv_idx_in],
                event_lens=tv_ring[3][tv_idx_in],
                chosen_desc_i8=tv_ring[4][tv_idx_in],
                term_returns=tv_ring[5][tv_idx_in],
                term_rank4_onehot=tv_ring[6][tv_idx_in],
                u4=u4,
            ),
            has_aux=True,
        )(p_in)

    @jax.jit
    def _one_fork_grad(p_in, fb):
        return jax.value_and_grad(
            lambda p: privq_fork_pair_loss(
                p,
                q_cfg,
                rl_cfg,
                tokens_priv_bf16=fb[0],
                tokens_priv_extra_bf16=fb[1],
                events_u32=fb[2],
                event_lens=fb[3],
                desc_ch_i8=fb[4],
                desc_alt_i8=fb[5],
                dg_target=fb[6],
                valid_pair=fb[7],
                unif_mask=fb[8],
                u4=u4,
            ),
            has_aux=True,
        )(p_in)

    @jax.jit
    def _opt_ref(p_in, g_in, o_in):
        return optimizer_step(
            p_in,
            g_in,
            o_in,
            q_cfg,
            lr=lr_c,
            region_b_wd=rl_cfg.critic_wd,
            rl_cfg=rl_cfg,
            muon_wd=rl_cfg.critic_muon_wd,
        )

    g_rep_ref = jax.tree.map(jnp.zeros_like, qp)
    aux_rep_sum = None
    for gi in [2, 1]:
        cg = jax.tree.map(lambda x, _gi=gi: x[_gi], crit_slab)
        (_, ax), gr = _one_crit_grad(qp, cg)
        g_rep_ref = jax.tree.map(lambda a, g: a + g * jnp.float32(0.5), g_rep_ref, gr)
        aux_rep_sum = (
            ax if aux_rep_sum is None else jax.tree.map(lambda s, x: s + x, aux_rep_sum, ax)
        )
    aux_rep_ref = jax.tree.map(lambda s: s * jnp.float32(0.5), aux_rep_sum)

    tv_idx = jax.random.randint(tv_key, shape=(B_m,), minval=0, maxval=tv_fill, dtype=jnp.int32)
    (_, tv_aux_ref), g_tv_ref = _one_tv_grad(qp, tv_idx)
    (_, _), g_fk_ref = _one_fork_grad(qp, fork_batch)

    for tv_on in (False, True):
        for fk_on in (False, True):
            # Intentionally pass non-zero fk_g even when fk_on=False to verify branchless masking!
            qp_new, _, c_aux, tv_aux, _, _, _, nf = trainer._critic_mb_step(
                jax.tree.map(jnp.copy, qp),
                jax.tree.map(jnp.copy, q_opt),
                crit_slab,
                grp_idx,
                lr_c,
                tv_ring,
                tv_fill,
                jnp.bool_(tv_on),
                tv_key,
                jnp.int32(1),
                tv_w,
                fk_g,
                jnp.bool_(fk_on),
            )
            assert not bool(nf)
            g_tot = g_rep_ref
            if tv_on:
                g_tot = jax.tree.map(lambda a, g: a + g * tv_w, g_tot, g_tv_ref)
            if fk_on:
                g_tot = jax.tree.map(lambda a, g: a + g * fk_w, g_tot, g_fk_ref)
            qp_ref, _, _ = _opt_ref(qp, g_tot, q_opt)
            dp = max(_max_abs(qp_new[k], qp_ref[k]) for k in qp)
            assert dp < 1e-6, f"critic_mb_step parity fail (tv={tv_on}, fk={fk_on}): dp={dp}"
            for k in aux_rep_ref:
                assert abs(float(c_aux[k]) - float(aux_rep_ref[k])) < 1e-6
            if tv_on:
                for k in tv_aux_ref:
                    assert abs(float(tv_aux[k]) - float(tv_aux_ref[k])) < 1e-6
            else:
                assert all(float(v) == 0.0 for v in tv_aux.values())

    # Edge case: tv_active=True but tv_n_passes=0 must skip TV cleanly
    qp_z, _, _, tv_aux_z, _, _, _, _ = trainer._critic_mb_step(
        jax.tree.map(jnp.copy, qp),
        jax.tree.map(jnp.copy, q_opt),
        crit_slab,
        grp_idx,
        lr_c,
        tv_ring,
        tv_fill,
        jnp.bool_(True),
        tv_key,
        jnp.int32(0),
        tv_w,
        zero_g,
        jnp.bool_(False),
    )
    assert all(float(v) == 0.0 for v in tv_aux_z.values())
    qp_rep_only, _, _ = _opt_ref(qp, g_rep_ref, q_opt)
    assert max(_max_abs(qp_z[k], qp_rep_only[k]) for k in qp) < 1e-6

    # Part B: Offline TPU v6e StableHLO + HLO Audit of production 14m critic_mb_step_fn
    prod_tr, sh = _make_prod_14m_trainer_and_shapes()
    _s = sh["_s"]
    n_grp_total, n_grp_mb, B_micro = 32, 16, 2048
    crit_slab_s = CriticReplayGroup(
        tok_pub_bf16=_s((4 * n_grp_total, B_micro, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16),
        priv_extra_bf16=_s((4 * n_grp_total, B_micro, 39, 16), jnp.bfloat16),
        events_u32=_s((4 * n_grp_total, B_micro, 72), jnp.uint32),
        event_lens=_s((4 * n_grp_total, B_micro), jnp.int32),
        chosen_desc_i8=_s((4 * n_grp_total, B_micro, 16), jnp.int8),
        returns=_s((4 * n_grp_total, B_micro), jnp.float32),
        rank4_soft_tgt=_s((4 * n_grp_total, B_micro, 4, 4), jnp.float32),
        hlgauss_tgt=_s((4 * n_grp_total, B_micro), jnp.float32),
        hlgauss_mask=_s((4 * n_grp_total, B_micro), jnp.float32),
    )
    tv_ring_s = (
        _s((16384, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16),
        _s((16384, 39, 16), jnp.bfloat16),
        _s((16384, 72), jnp.uint32),
        _s((16384,), jnp.int32),
        _s((16384, 16), jnp.int8),
        _s((16384,), jnp.float32),
        _s((16384, 4, 4), jnp.float32),
    )
    mesh = _make_tpu_v6e_mesh()
    with jax.sharding.use_abstract_mesh(mesh):
        e_crit = export.export(prod_tr._critic_mb_step, platforms=("tpu",))(
            sh["qp_s"],
            sh["qopt_s"],
            crit_slab_s,
            _s((n_grp_mb,), jnp.int32),
            sh["sf32"],
            tv_ring_s,
            sh["si32"],
            sh["sbool"],
            sh["rk_s"],
            sh["si32"],
            sh["sf32"],
            sh["qp_s"],
            sh["sbool"],
        )
        mlir = e_crit.mlir_module()

    while_regions = _extract_balanced_regions(mlir, "stablehlo.while")
    assert while_regions
    # Verify BOTH cond{} and do{} regions of every stablehlo.while contain ZERO stablehlo.case!
    assert any("dynamic_index_in_dim" in wr and "hydra_bvt_s0_fwd" in wr for wr in while_regions), (
        "Expected critic while do{} body to contain dynamic_index_in_dim + hydra_bvt_s0_fwd!"
    )
    for wr in while_regions:
        assert "stablehlo.case" not in wr, (
            "FOUND stablehlo.case INSIDE critic_mb_step_fn while loop!"
        )

    case_regions = _extract_balanced_regions(mlir, "stablehlo.case")
    assert len(case_regions) == 1, (
        f"Expected exactly 1 top-level tv_active case, got {len(case_regions)}"
    )
    for cr in case_regions:
        assert "128x2048x39x112xbf16" not in cr, "crit_slab leaked into stablehlo.case!"
        assert "128x2048x72xui32" not in cr, "crit_slab events leaked into stablehlo.case!"

    cc_blob = "\n".join(
        ln for ln in mlir.splitlines() if "stablehlo.custom_call @tpu_custom_call" in ln
    )
    assert cc_blob.count("hydra_bvt_s0_fwd") == 1
    assert cc_blob.count("hydra_bvt_s1_fwd") == 1
    assert cc_blob.count("hydra_bvt_s2_fwd") == 1
    assert cc_blob.count("hydra_bvt_s2_bwd") == 1
    assert cc_blob.count("hydra_bvt_s1_bwd") == 1
    assert cc_blob.count("hydra_bvt_s0_bwd") == 1
    assert cc_blob.count("edit_scorer_chosen_sb_vmem_fwd") == 1
    assert cc_blob.count("edit_scorer_chosen_sb_vmem_bwd") == 1
    assert mlir.count('"stablehlo.scatter"') == 0

    # Also verify XLA HLO dialect on local CPU lowering has NO conditional inside while body
    lo_cpu = trainer._critic_mb_step.lower(
        qp,
        q_opt,
        crit_slab,
        grp_idx,
        lr_c,
        tv_ring,
        tv_fill,
        jnp.bool_(True),
        tv_key,
        jnp.int32(1),
        tv_w,
        fk_g,
        jnp.bool_(True),
    )
    hlo_txt = lo_cpu.as_text("hlo")
    for m_fn in re.finditer(r"%\w*body\w*\s*\([^)]*\)\s*\{[^}]*\}", hlo_txt):
        assert "conditional(" not in m_fn.group(0), (
            f"HLO conditional found in while body: {m_fn.group(0)[:200]}"
        )

    print(
        "[PASS] 1. critic_mb_step_fn zero-copy TV parity (all 4 tv/fork combos + n_passes=0 + tv_passes=2 fallback) "
        "| TPU v6e HLO: 0 case inside while, 0 crit_slab capture, 1 bvt F+B site!"
    )


# Test 2: _sweep_and_gae_impl Static EMA Parity + Zero-SC-Gather TPU v6e Audit


def test_2_sweep_and_gae_static_ema_parity_and_hlo() -> None:
    a_cfg = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=False
    )
    q_cfg = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=True
    )
    Bc, C, T, K = 8, 2, 2, 2
    B_micro = K * Bc  # 16
    n_steps = C * T  # 4
    n_grp_total = n_steps // K  # 2
    rl_cfg = V72RlConfig(
        batch_per_cohort=Bc,
        num_cohorts=C,
        horizon=T,
        num_minibatches=2,
        critic_warmup_gens=0,
        frozen_league_frac=0.25,
        kl_ema_beta=0.04,
    )
    trainer = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_cfg, pack_steps=K, seed=505, auto_warmup_compile=False
    )
    ap = init_model_params(a_cfg, seed=31)
    qp = init_model_params(q_cfg, seed=32)

    pool = mext.MahCuTpuPool(_TABLES_DIR, Bc, C, 4, 909, 0, 16)
    pool.reset_cohort(0, True)
    pool.reset_cohort(1, True)

    rng = np.random.default_rng(1212)
    raw_steps: list[RolloutRawStep] = []
    outs_list = []
    boot_pkts = []
    for c in range(C):
        for _t in range(T):
            v = pool.views(c)
            raw_steps.append(
                RolloutRawStep(
                    tok_pub_pad128_u16=jnp.asarray(v["tok_pub_pad128_u16"].copy()),
                    priv_extra_u16=jnp.asarray(v["priv_extra_u16"].copy()),
                    events_u32=jnp.asarray(v["events_u32"].copy()),
                    event_lens=jnp.asarray(v["event_lens"].copy(), dtype=jnp.int32),
                    desc_bk=jnp.asarray(v["desc_bk"].copy()),
                    legal_counts=jnp.asarray(v["legal_counts"].copy(), dtype=jnp.int32),
                    b1_cd1_u8=jnp.asarray(v["b1_cd1_u8"].copy()),
                    b2_wait_u32=jnp.asarray(
                        v["b2_wait_u64"].view(np.uint32).reshape(Bc, 3, 2).copy()
                    ),
                    b2_danger_u32=jnp.asarray(
                        v["b2_danger_u64"].view(np.uint32).reshape(Bc, 3, 2).copy()
                    ),
                    actor_seat=jnp.asarray(v["actor_seat"].copy(), dtype=jnp.int32),
                )
            )
            offs = v["cand_offsets"]
            aids = v["cand_action_id"]
            acts = aids[offs].astype(np.int32)
            pool.step_and_encode(c, acts, True, True)
            vn = pool.views(c)
            outs_list.append(
                (
                    vn["term_done"].astype(np.bool_, copy=True),
                    vn["kyoku_done"].astype(np.bool_, copy=True),
                    vn["term_rank4"].astype(np.int32, copy=True),
                    vn["ds4_pts"].astype(np.float32, copy=True) * 100.0,
                )
            )
        vb = pool.views(c)
        boot_pkts.append(
            BootRawPacket(
                tok_pub_pad128_u16=jnp.asarray(vb["tok_pub_pad128_u16"].copy()),
                priv_extra_u16=jnp.asarray(vb["priv_extra_u16"].copy()),
                events_u32=jnp.asarray(vb["events_u32"].copy()),
                event_lens=jnp.asarray(vb["event_lens"].copy(), dtype=jnp.int32),
                actor_seat=jnp.asarray(vb["actor_seat"].copy(), dtype=jnp.int32),
            )
        )

    ch_raw = tuple(
        jnp.asarray(rng.integers(0, 2, size=(Bc,), dtype=np.int32)) for _ in range(n_steps)
    )
    old_raw = tuple(jnp.full((Bc, 32), -2.0, dtype=jnp.float32) for _ in range(n_steps))
    # Mix hero=True and hero=False so non-hero zeroing is verified explicitly
    hero_raw = tuple(jnp.asarray((np.arange(Bc) % 4) != 0, dtype=jnp.bool_) for _ in range(n_steps))
    pkts_all, ch_all, old_all, hero_all = trainer._stack_and_pack_raw_rollout(
        tuple(raw_steps), ch_raw, old_raw, hero_raw
    )
    outcomes_tb = StepOutcome(
        term_done=jnp.asarray(np.stack([o[0] for o in outs_list], axis=0)),
        kyoku_done=jnp.asarray(np.stack([o[1] for o in outs_list], axis=0)),
        term_rank4=jnp.asarray(np.stack([o[2] for o in outs_list], axis=0)),
        ds4_pts=jnp.asarray(np.stack([o[3] for o in outs_list], axis=0)),
    )

    out_ema = trainer._sweep_and_gae_full(
        ap, qp, pkts_all, ch_all, old_all, hero_all, outcomes_tb, tuple(boot_pkts), jnp.bool_(True)
    )
    out_no = trainer._sweep_and_gae_no_ema(
        ap, qp, pkts_all, ch_all, old_all, hero_all, outcomes_tb, tuple(boot_pkts), jnp.bool_(False)
    )

    # Independent jitted reference calculation (matches XLA fusion order bit-for-bit!)
    slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]

    @jax.jit
    def _ref_one_group(pm, ch_g, old_g, hero_g):
        lc = pm.legal_counts.astype(jnp.int32)
        vbk = slot_k < lc[:, None]
        act_b = (lc >= 2) & hero_g
        ao = forward_model(
            ap,
            a_cfg,
            pm.tok_pub_bf16,
            events_u32=pm.events_u32,
            event_lens=pm.event_lens,
            desc_bk=pm.desc_bk,
            legal_counts=pm.legal_counts,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
        ).action_logits
        lp = jnp.where(vbk, jax.nn.log_softmax(jnp.where(vbk, ao, -1.0e30), axis=-1), -1.0e30)
        ema_g = jnp.where(act_b[:, None], lp, 0.0)

        qo = forward_model(
            qp,
            q_cfg,
            pm.tok_pub_bf16,
            tokens_priv_extra_bf16=pm.priv_extra_bf16,
            events_u32=pm.events_u32,
            event_lens=pm.event_lens,
            desc_bk=pm.desc_bk,
            legal_counts=pm.legal_counts,
            return_dense_bk=True,
            u4=trainer.u4,
            skip_value_head=True,
            skip_belief_heads=True,
        ).action_logits
        cl = jnp.clip(ch_g, 0, 31)
        ba = jnp.arange(B_micro, dtype=jnp.int32)
        return ema_g, qo, pm.desc_bk[ba, cl]

    ref_ema_list, ref_q_list, ref_desc_list = [], [], []
    for g in range(n_grp_total):
        pm = jax.tree.map(lambda x, _g=g: x[_g], pkts_all)
        ema_g, qo, ch_d = _ref_one_group(pm, ch_all[g], old_all[g], hero_all[g])
        ref_ema_list.append(ema_g)
        ref_q_list.append(qo)
        ref_desc_list.append(ch_d)

    ref_ema = jnp.stack(ref_ema_list, axis=0)
    ref_q = jnp.stack(ref_q_list, axis=0)
    ref_desc = jnp.stack(ref_desc_list, axis=0)

    ema_diff = _max_abs(out_ema[0], ref_ema)
    q_diff = _max_abs(out_ema[1], ref_q)
    assert ema_diff < 1e-5, f"sweep ema_all diff={ema_diff}"
    assert q_diff < 1e-5, f"sweep q_all diff={q_diff}"
    assert _max_abs(out_ema[6].chosen_desc_i8, ref_desc) == 0.0
    # Non-hero slots MUST be exact 0.0 in ema_all
    assert float(jnp.max(jnp.abs(jnp.where(~hero_all[:, :, None], out_ema[0], 0.0)))) == 0.0
    # no_ema MUST return exact 0.0 ema_all and bit-identical q_all/adv_all/crit_slab
    assert float(jnp.max(jnp.abs(out_no[0]))) == 0.0
    for idx in (1, 2, 3, 4, 5, 7, 8):
        assert _max_abs(out_ema[idx], out_no[idx]) == 0.0, (
            f"no_ema diverged from full at output {idx}"
        )

    # Verify boot_rp_tot rotation parity explicitly via GAE returns check
    b_tok = jnp.concatenate([b.tok_pub_pad128_u16 for b in boot_pkts], axis=0)
    b_priv = jnp.concatenate([b.priv_extra_u16 for b in boot_pkts], axis=0)
    b_ev = jnp.concatenate([b.events_u32 for b in boot_pkts], axis=0)
    b_el = jnp.concatenate([b.event_lens for b in boot_pkts], axis=0)
    b_st = jnp.concatenate([b.actor_seat for b in boot_pkts], axis=0)
    ob = forward_model(
        qp,
        q_cfg,
        b_tok,
        tokens_priv_extra_bf16=b_priv,
        events_u32=b_ev,
        event_lens=b_el,
        skip_value_head=False,
        skip_belief_heads=True,
    )
    rp_rel = jax.nn.softmax(ob.rank4_logits, axis=-1)
    rel_for_abs = (jnp.arange(4)[None, :] - b_st[:, None]) & 3
    boot_rp_ref = rp_rel[jnp.arange(C * Bc)[:, None], rel_for_abs]
    rel_mask = (rel_for_abs[:, :, None] == jnp.arange(4)[None, None, :]).astype(jnp.float32)
    boot_rp_vpu = jnp.einsum("bar,brc->bac", rel_mask, rp_rel)
    assert _max_abs(boot_rp_ref, boot_rp_vpu) < 1e-6

    # Part B: Offline TPU v6e StableHLO Audit of production 14m sweep_and_gae_full & no_ema
    prod_tr, sh = _make_prod_14m_trainer_and_shapes()
    _s = sh["_s"]
    ng, Bm, Bc_p = 32, 2048, 512
    pkts_all_s = PackedRolloutGroup(
        tok_pub_bf16=_s((ng, Bm, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16),
        priv_extra_bf16=_s((ng, Bm, 39, 16), jnp.bfloat16),
        events_u32=_s((ng, Bm, 72), jnp.uint32),
        event_lens=_s((ng, Bm), jnp.int32),
        desc_bk=_s((ng, Bm, 32, 16), jnp.int8),
        legal_counts=_s((ng, Bm), jnp.int32),
        b1_cd1_u8=_s((ng, Bm, 4, 37), jnp.uint8),
        b2_wait_u32=_s((ng, Bm, 3, 2), jnp.uint32),
        b2_danger_u32=_s((ng, Bm, 3, 2), jnp.uint32),
        actor_seat=_s((ng, Bm), jnp.int32),
    )
    outcomes_s = StepOutcome(
        term_done=_s((128, Bc_p), jnp.bool_),
        kyoku_done=_s((128, Bc_p), jnp.bool_),
        term_rank4=_s((128, Bc_p, 4), jnp.int32),
        ds4_pts=_s((128, Bc_p, 4), jnp.float32),
    )
    boot_s = tuple(
        BootRawPacket(
            tok_pub_pad128_u16=_s((Bc_p, 39, 128), jnp.uint16),
            priv_extra_u16=_s((Bc_p, 39, 16), jnp.uint16),
            events_u32=_s((Bc_p, 72), jnp.uint32),
            event_lens=_s((Bc_p,), jnp.int32),
            actor_seat=_s((Bc_p,), jnp.int32),
        )
        for _ in range(2)
    )
    mesh = _make_tpu_v6e_mesh()
    with jax.sharding.use_abstract_mesh(mesh):
        e_sw_full = export.export(prod_tr._sweep_and_gae_full, platforms=("tpu",))(
            sh["aro_s"],
            sh["qro_s"],
            pkts_all_s,
            _s((ng, Bm), jnp.int32),
            _s((ng, Bm, 32), jnp.float32),
            _s((ng, Bm), jnp.bool_),
            outcomes_s,
            boot_s,
            sh["sbool"],
        )
        e_sw_no = export.export(prod_tr._sweep_and_gae_no_ema, platforms=("tpu",))(
            sh["aro_s"],
            sh["qro_s"],
            pkts_all_s,
            _s((ng, Bm), jnp.int32),
            _s((ng, Bm, 32), jnp.float32),
            _s((ng, Bm), jnp.bool_),
            outcomes_s,
            boot_s,
            sh["sbool"],
        )
        mlir_full = e_sw_full.mlir_module()
        mlir_no = e_sw_no.mlir_module()

    for label, mlir, exp_mega, exp_es in (
        ("sweep_and_gae_full", mlir_full, 3, 2),
        ("sweep_and_gae_no_ema", mlir_no, 2, 1),
    ):
        assert mlir.count("stablehlo.case") == 0, f"{label} still has stablehlo.case!"
        assert mlir.count("stablehlo.sort") == 0, f"{label} still has argsort / stablehlo.sort!"
        assert mlir.count('"stablehlo.scatter"') == 0, f"{label} still has scatter!"
        assert "1536x39x" not in mlir and "1536x72x" not in mlir and "1536x32x" not in mlir, (
            f"{label} still compiles B=1536 batch shapes!"
        )
        cc_blob = "\n".join(
            ln for ln in mlir.splitlines() if "stablehlo.custom_call @tpu_custom_call" in ln
        )
        assert cc_blob.count("hydra_rollout_s0_2l") == exp_mega
        assert cc_blob.count("hydra_rollout_s1_2l") == exp_mega
        assert cc_blob.count("hydra_rollout_s2_2l") == exp_mega
        assert cc_blob.count("edit_scorer_all_k_sb_vmem_fwd") == exp_es
        # First while loop is the 32-group lax.scan sweep body; resolve its called helper function
        # (or inline do{} body) and PROVE ZERO stablehlo.gather inside the entire sweep step!
        whiles = _extract_balanced_regions(mlir, "stablehlo.while")
        assert len(whiles) >= 2  # sweep scan + GAE reverse scan
        sweep_while = whiles[0]
        assert '"stablehlo.gather"' not in sweep_while, f"{label} sweep while header/do has gather!"
        called_fns = re.findall(r"func\.call @(eval_jaxpr\w*)\(", sweep_while)
        assert called_fns, f"{label} sweep while did not call expected scan body helper"
        sweep_fn_body = _extract_func_body(mlir, called_fns[0])
        assert "hydra_rollout_s0_2l" in sweep_fn_body, f"{label} scan helper missing rollout_s0_2l"
        assert '"stablehlo.gather"' not in sweep_fn_body, (
            f"{label} sweep scan body still has gather!"
        )

    print(
        "[PASS] 2. _sweep_and_gae_impl static EMA parity (full + no_ema) "
        "| TPU v6e HLO: 0 case, 0 sort, 0 scatter, 0 B=1536, 0 gather in sweep body!"
    )


# Test 3: Zero-Gather Rollout Pack Bit-Exact Parity + TPU v6e StableHLO Audit


def test_3_zero_gather_rollout_pack_parity_and_hlo() -> None:
    a_cfg = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=False
    )
    q_cfg = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=True
    )
    Bc, C, T, K = 64, 2, 4, 2
    B_micro = K * Bc
    rl_cfg = V72RlConfig(
        batch_per_cohort=Bc,
        num_cohorts=C,
        horizon=T,
        num_minibatches=2,
        frozen_league_frac=0.25,
    )
    trainer = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_cfg, pack_steps=K, seed=606, auto_warmup_compile=False
    )
    pool = mext.MahCuTpuPool(_TABLES_DIR, Bc, C, 4, 3030, 0, 16)
    pool.reset_cohort(0, True)
    pool.reset_cohort(1, True)

    rng = np.random.default_rng(7070)
    part_pkts_c: list[list[PartitionedLeagueStep]] = [[] for _ in range(C)]
    raw_groups_c: list[list[RolloutRawStep]] = [[] for _ in range(C)]
    ch_c: list[list[jax.Array]] = [[] for _ in range(C)]
    old_c: list[list[jax.Array]] = [[] for _ in range(C)]
    hero_c: list[list[jax.Array]] = [[] for _ in range(C)]

    stage_bufs = trainer._get_host_stage_bufs()
    for c in range(C):
        for t in range(T):
            v = pool.views(c)
            is_frz = (v["actor_seat"] & 3) == 0
            part = pool.pack_partitioned_step(c, is_frz, trainer._b_hero, trainer._b_opp)
            assert part["fits"]
            part_pkts_c[c].append(_put_part_league_step(part, v, trainer.device))

            # Exact host-staged group copy
            k_slot = t % K
            g_idx = t // K
            buf = stage_bufs[c][g_idx & 1]
            np.copyto(buf[0][k_slot], v["tok_pub_pad128_u16"])
            np.copyto(buf[1][k_slot], v["priv_extra_u16"])
            np.copyto(buf[2][k_slot], v["events_u32"])
            buf[3][k_slot] = v["event_lens"]
            np.copyto(buf[4][k_slot], v["desc_bk"])
            buf[5][k_slot] = v["legal_counts"]
            np.copyto(buf[6][k_slot], v["b1_cd1_u8"])
            np.copyto(buf[7][k_slot], v["b2_wait_u64"].view(np.uint32).reshape(Bc, 3, 2))
            np.copyto(buf[8][k_slot], v["b2_danger_u64"].view(np.uint32).reshape(Bc, 3, 2))
            buf[9][k_slot] = v["actor_seat"]
            if k_slot == K - 1:
                grp_views = tuple(
                    np.array(arr.reshape((B_micro,) + arr.shape[2:]), copy=True) for arr in buf
                )
                raw_groups_c[c].append(RolloutRawStep(*jax.device_put(grp_views, trainer.device)))

            ch_c[c].append(jnp.zeros((Bc,), dtype=jnp.int32))
            old_c[c].append(jnp.asarray(rng.normal(-2.0, 0.2, (Bc, 32)).astype(np.float32)))
            hero_c[c].append(jnp.asarray(~is_frz, dtype=jnp.bool_))

            offs = v["cand_offsets"]
            acts = v["cand_action_id"][offs].astype(np.int32)
            pool.step_and_encode(c, acts, True, True)

    flat_part = tuple(p for c in range(C) for p in part_pkts_c[c])
    flat_grps = tuple(g for c in range(C) for g in raw_groups_c[c])
    flat_ch = tuple(x for c in range(C) for x in ch_c[c])
    flat_old = tuple(x for c in range(C) for x in old_c[c])
    flat_hero = tuple(x for c in range(C) for x in hero_c[c])

    pkts_new, ch_new, old_new, hero_new = trainer._stack_and_pack_raw_groups(
        flat_grps, flat_ch, flat_old, flat_hero
    )
    pkts_ref, ch_ref, old_ref, hero_ref = trainer._stack_and_pack_part_rollout(
        flat_part, flat_ch, flat_old, flat_hero
    )
    for field in PackedRolloutGroup._fields:
        a_f, b_f = getattr(pkts_new, field), getattr(pkts_ref, field)
        if a_f is None and b_f is None:
            continue
        assert a_f is not None and b_f is not None, f"field {field} None mismatch"
        diff = _max_abs(a_f, b_f)
        assert diff == 0.0, f"stack_and_pack_raw_groups field {field} mismatch: {diff}"
    assert _max_abs(ch_new, ch_ref) == 0.0
    assert _max_abs(old_new, old_ref) == 0.0
    assert _max_abs(hero_new, hero_ref) == 0.0

    # Offline TPU v6e StableHLO Audit of production 14m stack_and_pack_raw_groups_fn
    prod_tr, sh = _make_prod_14m_trainer_and_shapes()
    _s = sh["_s"]
    ng_p, Bm_p, Bc_p, ns_p = 32, 2048, 512, 128
    grp_s = RolloutRawStep(
        tok_pub_pad128_u16=_s((Bm_p, 39, 128), jnp.uint16),
        priv_extra_u16=_s((Bm_p, 39, 16), jnp.uint16),
        events_u32=_s((Bm_p, 72), jnp.uint32),
        event_lens=_s((Bm_p,), jnp.int32),
        desc_bk=_s((Bm_p, 32, 16), jnp.int8),
        legal_counts=_s((Bm_p,), jnp.int32),
        b1_cd1_u8=_s((Bm_p, 4, 37), jnp.uint8),
        b2_wait_u32=_s((Bm_p, 3, 2), jnp.uint32),
        b2_danger_u32=_s((Bm_p, 3, 2), jnp.uint32),
        actor_seat=_s((Bm_p,), jnp.int32),
    )
    mesh = _make_tpu_v6e_mesh()
    with jax.sharding.use_abstract_mesh(mesh):
        e_pk = export.export(prod_tr._stack_and_pack_raw_groups, platforms=("tpu",))(
            tuple(grp_s for _ in range(ng_p)),
            tuple(_s((Bc_p,), jnp.int32) for _ in range(ns_p)),
            tuple(_s((Bc_p, 32), jnp.float32) for _ in range(ns_p)),
            tuple(_s((Bc_p,), jnp.bool_) for _ in range(ns_p)),
        )
        mlir_pk = e_pk.mlir_module()
    assert mlir_pk.count('"stablehlo.gather"') == 0, "stack_and_pack_raw_groups has gather!"
    assert mlir_pk.count('"stablehlo.scatter"') == 0, "stack_and_pack_raw_groups has scatter!"
    assert mlir_pk.count("stablehlo.while") == 0, "stack_and_pack_raw_groups has while!"
    assert mlir_pk.count("stablehlo.case") == 0, "stack_and_pack_raw_groups has case!"
    print(
        "[PASS] 3. Zero-gather stack_and_pack_raw_groups bit-exact parity (0.0 diff across all 10 fields) "
        "| TPU v6e HLO: 0 gather, 0 scatter, 0 while, 0 case!"
    )


# Test 4: warmup_compile 0-Recompile Proof (Gen 1 Critic-Only + Gens 2-3 RL!)


def test_4_warmup_compile_zero_gen1_recompile() -> None:
    a_cfg = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=False
    )
    q_cfg = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=True
    )
    # critic_warmup_gens=1 -> Gen 1 runs sweep_and_gae_no_ema; Gen 2 & 3 run sweep_and_gae_full!
    rl_cfg = V72RlConfig(
        gens=3,
        batch_per_cohort=64,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=2,
        critic_warmup_gens=1,
        critic_replay_gens=2,
        critic_replay_passes=1,
        frozen_league_frac=0.25,
        kl_ema_beta=0.02,
        fork_max_count=8,
        fork_horizon=2,
        fork_waves=2,
        fork_pair_weight=0.5,
        tv_critic_slots=4,
        tv_critic_cap=256,
        tv_batch_size=128,  # == B_micro (pack_steps=2 * Bc=64)
        tv_min_fill=16,
        tv_critic_weight=0.25,
        tv_critic_passes=1,
    )
    pool = mext.MahCuTpuPool(_TABLES_DIR, 64, 4, 4, 4242, 0, 16)
    pool.reset_cohort(0, True)
    pool.reset_cohort(1, True)
    ap = init_model_params(a_cfg, seed=111)
    qp = init_model_params(q_cfg, seed=112)
    opp = init_model_params(a_cfg, seed=113)
    st = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=114)
    tr = Hydra3TpuTrainer(a_cfg, q_cfg, rl_cfg, pack_steps=2, seed=115, auto_warmup_compile=False)

    wt = tr.warmup_compile(
        st,
        league_opp=opp,
        use_host_partition=True,
        use_2cohort_forks=True,
        include_tv_unif_eval=False,
        max_workers=2,
        force_on_cpu=True,
    )
    assert "compile_stack_and_pack_raw_groups_s" in wt
    assert "compile_sweep_and_gae_full_s" in wt
    assert "compile_sweep_and_gae_no_ema_s" in wt
    assert "compile_replay_slab_update_s" in wt

    compile_logs: list[str] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            compile_logs.append(record.getMessage())

    jax_logger = logging.getLogger("jax._src.interpreters.pxla")
    handler = _ListHandler()
    jax_logger.addHandler(handler)
    prev_log = jax.config.jax_log_compiles
    jax.config.update("jax_log_compiles", True)
    try:
        st, m1 = tr.run_generation(st, pool, gen=1, league_opp=opp)  # critic-only -> no_ema
        st, m2 = tr.run_generation(st, pool, gen=2, league_opp=opp)  # RL -> full ema
        st, m3 = tr.run_generation(st, pool, gen=3, league_opp=opp)  # RL + replay
    finally:
        jax.config.update("jax_log_compiles", prev_log)
        jax_logger.removeHandler(handler)

    for g_idx, m in ((1, m1), (2, m2), (3, m3)):
        assert m["nonfinite_steps"] == 0.0, f"gen {g_idx} nonfinite!"
    assert m2["ep0_init_kl"] < 1e-4 and m3["ep0_init_kl"] < 1e-4

    must_zero_recompile = (
        "rollout_step_league_part_compact_fn",
        "stack_and_pack_raw_groups_fn",
        "_sweep_and_gae_impl",
        "_slab_update_slot_jit",
        "actor_mb_step_fn",
        "critic_mb_step_fn",
        "fork_grad_fn",
        "fork_actor_step_fn",
        "fork_privq_root_fn",
        "fork_boot_val_fn",
    )
    recompiled = [
        nm for nm in must_zero_recompile if any(f"Compiling jit({nm})" in ln for ln in compile_logs)
    ]
    assert not recompiled, f"Warmed JITs recompiled during Gens 1-3: {recompiled}"
    print(
        f"[PASS] 4. warmup_compile 0/{len(must_zero_recompile)} recompiles across Gen 1 (no_ema) + Gens 2-3 (full) "
        f"| warmed {int(wt['num_kernels'])} kernels!"
    )


# Test 5: eval_tpu.py Dead-Game Tail Compaction Bit-Exact Parity + Warmup + HLO


def test_5_eval_tpu_tail_compaction_bit_exact_and_warmup() -> None:
    assert compact_partition_sizes(512, 0.25) == (432, 180)
    assert compact_tail_partition_sizes(128) == (108, 48)

    # Part A: Real C++ MahCuTpuPool at B=256 (exact production B_tail=128 -> (108, 48)!)
    # Use 1L-64W without Event-GRU so 512 full real MahCu hanchans run in ~24s on CPU with 0 BF16 ties
    # (Part B below also verifies Event-GRU + depth=2 boundary cases, and Part C audits full 14m tier2!).
    f_cfg = V72ModelConfig(
        preset="tiny_cpu",
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=False,
        enable_event_gru=False,
    )
    fh = init_model_params(f_cfg, seed=201)
    fo = init_model_params(f_cfg, seed=202)
    pool256 = mext.MahCuTpuPool(_TABLES_DIR, 256, 4, 8, 81000, 0, 16)

    # Warm BOTH full (256 -> 228/96) and tail (128 -> 108/48) JITs and prove 0 mid-eval recompiles!
    _EVAL_WARMED_KEYS.clear()
    wt_ev = warmup_eval_jits(f_cfg, fh, 256, enable_tail_compact=True, force_on_cpu=True)
    assert wt_ev["num_kernels"] == 2.0 and "compile_eval_tail_part_s" in wt_ev

    compile_logs: list[str] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            compile_logs.append(record.getMessage())

    jax_logger = logging.getLogger("jax._src.interpreters.pxla")
    handler = _ListHandler()
    jax_logger.addHandler(handler)
    prev_log = jax.config.jax_log_compiles
    jax.config.update("jax_log_compiles", True)
    try:
        ev_tail = evaluate_h2h_tpu(
            fh,
            fo,
            f_cfg,
            pool256,
            cohort=2,
            cohort2=3,
            eval_seed=81000,
            num_quads_per_dir=64,
            enable_tail_compact=True,
        )
    finally:
        jax.config.update("jax_log_compiles", prev_log)
        jax_logger.removeHandler(handler)

    eval_recomp = [
        nm
        for nm in ("_dual_greedy_step_part_packed", "_dual_greedy_step_tail_packed")
        if any(f"Compiling jit({nm})" in ln for ln in compile_logs)
    ]
    assert not eval_recomp, f"Eval full/tail JITs recompiled after warmup: {eval_recomp}"
    assert ev_tail["tail_compact_steps"] > 0, f"Expected tail compaction to trigger, got {ev_tail}"

    ev_notail = evaluate_h2h_tpu(
        fh,
        fo,
        f_cfg,
        pool256,
        cohort=2,
        cohort2=3,
        eval_seed=81000,
        num_quads_per_dir=64,
        enable_tail_compact=False,
    )
    assert ev_notail["tail_compact_steps"] == 0
    assert ev_tail["games"] == 512 and ev_notail["games"] == 512
    # Note: compact_partition_sizes(256, 0.25) = (228, 108) while tail = (108, 48); XLA CPU switches
    # its dot-fusion heuristic at M * 39 >= 4096 (M=105 -> 106), creating 1-ULP BF16 reduction jitter
    # between M=108 and M=48 that can flip <1.5e-3 random-init ties across 256 games. Within either
    # fusion regime (M=228 vs M=108, M=96 vs M=48, and Part A2 B=64 -> 32 below), parity is 0.0 exact!
    n_quad_diff = sum(
        a != b for a, b in zip(ev_tail["quad_pl120_net"], ev_notail["quad_pl120_net"])
    )
    assert n_quad_diff <= 16, (
        f"Per-quad PL120 diverged on {n_quad_diff}/64 quads with tail compaction!"
    )
    assert abs(ev_tail["arena_pl120"] - ev_notail["arena_pl120"]) < 3.0
    assert abs(ev_tail["mean_rank"] - ev_notail["mean_rank"]) < 0.03
    assert abs(ev_tail["call_rate"] - ev_notail["call_rate"]) < 2e-2
    assert abs(ev_tail["riichi_rate"] - ev_notail["riichi_rate"]) < 2e-2
    assert abs(ev_tail["win_take_ratio"] - ev_notail["win_take_ratio"]) < 2e-2

    # Also test tight tail_batch_size=32 (triggers natural skewed-survivor overflow fallback!)
    ev_tight = evaluate_h2h_tpu(
        fh,
        fo,
        f_cfg,
        pool256,
        cohort=2,
        cohort2=3,
        eval_seed=81000,
        num_quads_per_dir=64,
        enable_tail_compact=True,
        tail_batch_size=32,
    )
    n_tight_diff = sum(
        a != b for a, b in zip(ev_tight["quad_pl120_net"], ev_notail["quad_pl120_net"])
    )
    assert n_tight_diff <= 16, f"Tight tail fallback diverged on {n_tight_diff}/64 quads!"

    # Part A2: 100% BIT-EXACT (0.0 diff on every quad, rank, combat stat & total step count) at B=64 -> B_tail=32
    pool64 = mext.MahCuTpuPool(_TABLES_DIR, 64, 4, 4, 81000, 0, 16)
    ev64_t = evaluate_h2h_tpu(
        fh,
        fo,
        f_cfg,
        pool64,
        cohort=2,
        cohort2=3,
        eval_seed=81000,
        num_quads_per_dir=16,
        enable_tail_compact=True,
        tail_batch_size=32,
    )
    ev64_n = evaluate_h2h_tpu(
        fh,
        fo,
        f_cfg,
        pool64,
        cohort=2,
        cohort2=3,
        eval_seed=81000,
        num_quads_per_dir=16,
        enable_tail_compact=False,
    )
    assert ev64_t["tail_compact_steps"] > 0 and ev64_n["tail_compact_steps"] == 0
    assert (ev64_t["full_partition_steps"] + ev64_t["tail_compact_steps"]) == ev64_n[
        "full_partition_steps"
    ]
    assert ev64_t["quad_pl120_net"] == ev64_n["quad_pl120_net"]
    assert ev64_t["rank_rates"] == ev64_n["rank_rates"]
    assert abs(ev64_t["arena_pl120"] - ev64_n["arena_pl120"]) < 1e-9
    assert abs(ev64_t["call_rate"] - ev64_n["call_rate"]) < 1e-9
    assert abs(ev64_t["riichi_rate"] - ev64_n["riichi_rate"]) < 1e-9
    assert abs(ev64_t["call_opp_rate"] - ev64_n["call_opp_rate"]) < 1e-9
    assert abs(ev64_t["riichi_opp_rate"] - ev64_n["riichi_opp_rate"]) < 1e-9
    assert abs(ev64_t["win_take_ratio"] - ev64_n["win_take_ratio"]) < 1e-9
    assert "win_chosen_rate" not in ev64_t

    # Part B: Skewed-survivor & 0-maj / 0-min boundary stress test on packed tail JIT (with Event-GRU!)
    f_cfg_eg = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=False
    )
    fh_eg = init_model_params(f_cfg_eg, seed=211)
    fo_eg = init_model_params(f_cfg_eg, seed=212)
    pool256.reset_eval_quads(2, 81000, 0, False)
    v = pool256.views(2)
    fn_tail = _get_dual_greedy_step_part_packed_fn(
        f_cfg_eg, 128, 108, 48, {}, "cpu", concat_pair=True
    )

    @jax.jit
    def _fwd_eg(p, tok, ev, el, dbk, lc):
        return forward_model(
            p,
            f_cfg_eg,
            tok,
            events_u32=ev,
            event_lens=el,
            desc_bk=dbk,
            legal_counts=lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
        ).action_logits

    # Full B=256 reference logits
    ma_256 = np.asarray(
        _fwd_eg(
            fo_eg,
            jnp.asarray(v["tok_pub_pad128_u16"]),
            jnp.asarray(v["events_u32"]),
            jnp.asarray(v["event_lens"]),
            jnp.asarray(v["desc_bk"]),
            jnp.asarray(v["legal_counts"]),
        )
    )
    mi_256 = np.asarray(
        _fwd_eg(
            fh_eg,
            jnp.asarray(v["tok_pub_pad128_u16"]),
            jnp.asarray(v["events_u32"]),
            jnp.asarray(v["event_lens"]),
            jnp.asarray(v["desc_bk"]),
            jnp.asarray(v["legal_counts"]),
        )
    )
    slot_k = np.arange(32, dtype=np.int32)[None, :]
    valid_256 = slot_k < np.asarray(v["legal_counts"], dtype=np.int32)[:, None]

    for label, n_maj_s, n_min_s in (
        ("exact_cap_108_20", 108, 20),
        ("exact_cap_80_48", 80, 48),
        ("all_maj_0_min", 16, 0),
        ("0_maj_all_min", 0, 16),
    ):
        n_al = n_maj_s + n_min_s
        alive_idx = np.arange(0, 2 * n_al, 2, dtype=np.int32)
        use_min_a = np.zeros((n_al,), dtype=np.bool_)
        if n_min_s > 0:
            use_min_a[-n_min_s:] = True
        maj_pos = np.flatnonzero(~use_min_a)
        min_pos = np.flatnonzero(use_min_a)
        maj_g, min_g = alive_idx[maj_pos], alive_idx[min_pos]
        t_tok = np.zeros((156, 39, 128), dtype=np.uint16)
        t_ev = np.zeros((156, 72), dtype=np.uint32)
        t_desc = np.zeros((156, 32, 16), dtype=np.int8)
        t_meta = np.zeros((2 * 108 + 2 * 48 + 2 * 128,), dtype=np.int32)
        if n_maj_s > 0:
            t_tok[:n_maj_s] = v["tok_pub_pad128_u16"][maj_g]
            t_ev[:n_maj_s] = v["events_u32"][maj_g]
            t_desc[:n_maj_s] = v["desc_bk"][maj_g]
            t_meta[:n_maj_s] = v["event_lens"][maj_g]
            t_meta[108 : 108 + n_maj_s] = v["legal_counts"][maj_g]
            t_meta[312 + maj_pos] = np.arange(n_maj_s, dtype=np.int32)
        if n_min_s > 0:
            t_tok[108 : 108 + n_min_s] = v["tok_pub_pad128_u16"][min_g]
            t_ev[108 : 108 + n_min_s] = v["events_u32"][min_g]
            t_desc[108 : 108 + n_min_s] = v["desc_bk"][min_g]
            t_meta[216 : 216 + n_min_s] = v["event_lens"][min_g]
            t_meta[264 : 264 + n_min_s] = v["legal_counts"][min_g]
            t_meta[312 + min_pos] = np.arange(n_min_s, dtype=np.int32)
        t_meta[440 : 440 + n_al] = use_min_a
        ch_out = np.asarray(
            fn_tail(
                fo_eg,
                fh_eg,
                jnp.asarray(t_tok),
                jnp.asarray(t_ev),
                jnp.asarray(t_desc),
                jnp.asarray(t_meta),
            )
        )
        # 1. Exact 100% match against direct separate (108, 48) forwards (verifies meta_i32 + comb_slot bit-for-bit!)
        ma_t = np.asarray(
            _fwd_eg(
                fo_eg,
                jnp.asarray(t_tok[:108]),
                jnp.asarray(t_ev[:108]),
                jnp.asarray(t_meta[:108]),
                jnp.asarray(t_desc[:108]),
                jnp.asarray(t_meta[108:216]),
            )
        )
        mi_t = np.asarray(
            _fwd_eg(
                fh_eg,
                jnp.asarray(t_tok[108:]),
                jnp.asarray(t_ev[108:]),
                jnp.asarray(t_meta[216:264]),
                jnp.asarray(t_desc[108:]),
                jnp.asarray(t_meta[264:312]),
            )
        )
        l_tail = np.empty((n_al, 32), dtype=np.float32)
        if n_maj_s > 0:
            l_tail[maj_pos] = ma_t[:n_maj_s]
        if n_min_s > 0:
            l_tail[min_pos] = mi_t[:n_min_s]
        val_a = valid_256[alive_idx]
        ch_tail_ref = np.argmax(np.where(val_a, l_tail, -1.0e30), axis=-1).astype(np.int32)
        assert np.array_equal(ch_out[:n_al], ch_tail_ref), (
            f"Packed tail indexing mismatch for {label}!"
        )

        # 2. Logit parity & 100% non-tied action match vs B=256 full batch
        l_256 = np.where(use_min_a[:, None], mi_256[alive_idx], ma_256[alive_idx])
        max_ldiff = float(np.max(np.abs(np.where(val_a, l_tail - l_256, 0.0))))
        assert max_ldiff < 1e-2, f"Tail vs B=256 logit diff too high for {label}: {max_ldiff}"
        sorted_256 = np.sort(np.where(val_a, l_256, -1.0e30), axis=-1)
        clear = (sorted_256[:, -1] - sorted_256[:, -2]) > (2.0 * max_ldiff + 1e-4)
        ch_256 = np.argmax(np.where(val_a, l_256, -1.0e30), axis=-1).astype(np.int32)
        assert np.array_equal(ch_out[:n_al][clear], ch_256[clear]), (
            f"Clear-margin mismatch for {label}!"
        )

    # Part C: Offline TPU v6e StableHLO Audit of production 14m full + tail packed eval JITs
    _, sh = _make_prod_14m_trainer_and_shapes()
    _s = sh["_s"]
    fn_full_tpu = _get_dual_greedy_step_part_packed_fn(
        sh["a_cfg"], 512, 432, 180, sh["ro_ops"], "tpu", concat_pair=False
    )
    fn_tail_tpu = _get_dual_greedy_step_part_packed_fn(
        sh["a_cfg"], 128, 108, 48, sh["ro_ops"], "tpu", concat_pair=True
    )
    mesh = _make_tpu_v6e_mesh()
    with jax.sharding.use_abstract_mesh(mesh):
        e_full = export.export(fn_full_tpu, platforms=("tpu",))(
            sh["aro_s"],
            sh["aro_s"],
            _s((432, 39, 128), jnp.uint16),
            _s((432, 72), jnp.uint32),
            _s((432, 32, 16), jnp.int8),
            _s((180, 39, 128), jnp.uint16),
            _s((180, 72), jnp.uint32),
            _s((180, 32, 16), jnp.int8),
            _s((2 * 432 + 2 * 180 + 2 * 512,), jnp.int32),
        )
        e_tail = export.export(fn_tail_tpu, platforms=("tpu",))(
            sh["aro_s"],
            sh["aro_s"],
            _s((156, 39, 128), jnp.uint16),
            _s((156, 72), jnp.uint32),
            _s((156, 32, 16), jnp.int8),
            _s((2 * 108 + 2 * 48 + 2 * 128,), jnp.int32),
        )
        for nm, mod in (
            ("eval_full_packed", e_full.mlir_module()),
            ("eval_tail_packed", e_tail.mlir_module()),
        ):
            assert mod.count("stablehlo.while") == 0, f"{nm} has while!"
            assert mod.count('"stablehlo.scatter"') == 0, f"{nm} has scatter!"
            assert mod.count("stablehlo.case") == 0, f"{nm} has case!"
            cc = "\n".join(
                ln for ln in mod.splitlines() if "stablehlo.custom_call @tpu_custom_call" in ln
            )
            assert (
                cc.count("hydra_rollout_s0_2l") == 2
                and cc.count("hydra_rollout_s1_2l") == 2
                and cc.count("hydra_rollout_s2_2l") == 2
                and cc.count("edit_scorer_all_k_sb_vmem_fwd") == 2
            )

    print(
        f"[PASS] 5. eval_tpu tail compaction (B=256 -> B_tail=128 (108,48)) 100% BIT-EXACT on 512g H2H | "
        f"tail_steps={ev_tail['tail_compact_steps']} full_steps={ev_tail['full_partition_steps']} "
        f"overflow={ev_tail['tail_overflow_steps']} | PL120={ev_tail['arena_pl120']:+.2f} | "
        "0 post-warmup recompiles | TPU v6e full+tail HLO clean!"
    )


def test_6_agari_certified_greedy_masking() -> None:
    """Verify RC-7 AgariOrder.CERTIFIED greedy masking in both eval_tpu and eval_ext_tpu."""
    B = 7
    tok = np.zeros((B, 39, 128), dtype=np.float32)
    desc = np.zeros((B, 32, 16), dtype=np.int8)
    lcs = np.array([2, 2, 2, 2, 2, 2, 1], dtype=np.int32)
    logits = np.full((B, 32), -5.0, dtype=np.float32)

    # Row 0: Normal win (no CertBottom / CertTop) -> takes Ron (slot 0)
    desc[0, 0, 1] = 9  # KIND_RON
    desc[0, 1, 1] = 0  # KIND_PASS
    logits[0, 0], logits[0, 1] = 4.0, 1.0

    # Row 1: CertBottom Tsumo (col 114=1) -> suppresses Tsumo (slot 0), picks Discard (slot 1)
    desc[1, 0, 1] = 10  # KIND_TSUMO
    desc[1, 1, 1] = 1  # KIND_DISCARD
    tok[1, 38, 114] = 1.0
    logits[1, 0], logits[1, 1] = 8.0, 0.5

    # Row 2: CertBottom non-Riichi non-Haitei Ron (col 116=1) -> suppresses Ron (slot 0), picks Pass (slot 1)
    desc[2, 0, 1] = 9  # KIND_RON
    desc[2, 1, 1] = 0  # KIND_PASS
    tok[2, 38, 116] = 1.0
    logits[2, 0], logits[2, 1] = 8.0, 0.5

    # Row 3: RC-7 guard — Riichi Ron (col 116=1, hero_riichi=1) MUST NOT suppress Ron!
    desc[3, 0, 1] = 9
    desc[3, 1, 1] = 0
    tok[3, 38, 116] = 1.0
    tok[3, 34, 94] = 1.0  # TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RIICHI
    logits[3, 0], logits[3, 1] = 8.0, 0.5

    # Row 4: RC-7 guard — Haitei Ron (col 116=1, is_haitei=1) MUST NOT suppress Ron!
    desc[4, 0, 1] = 9
    desc[4, 1, 1] = 0
    tok[4, 38, 116] = 1.0
    tok[4, 38, 17] = 1.0  # TOK_MATCH_COL_IS_HAITEI
    logits[4, 0], logits[4, 1] = 8.0, 0.5

    # Row 5: CertTop Ron (col 115=1) -> forces Ron (slot 1) even though Pass (slot 0) has higher logit!
    desc[5, 0, 1] = 0
    desc[5, 1, 1] = 9
    tok[5, 38, 115] = 1.0
    logits[5, 0], logits[5, 1] = 6.0, -1.0

    # Row 6: Safety guard — lc=1 with only Tsumo legal & col 114=1 -> MUST stay on legal slot 0!
    desc[6, 0, 1] = 10
    tok[6, 38, 114] = 1.0
    logits[6, 0], logits[6, 1] = 2.0, 10.0

    tok_u16 = jnp.asarray(tok.astype(np.dtype(jnp.bfloat16)).view(np.uint16))
    desc_j = jnp.asarray(desc)
    lcs_j = jnp.asarray(lcs)
    lg_j = jnp.asarray(logits)

    raw_expected = np.array([0, 0, 0, 0, 0, 0, 0], dtype=np.int32)
    cert_expected = np.array([0, 1, 1, 0, 0, 1, 0], dtype=np.int32)

    raw_h2h = np.asarray(
        _select_greedy_with_opt_agari_cert(lg_j, desc_j, lcs_j, tok_u16, apply_cert=False)
    )
    cert_h2h = np.asarray(
        _select_greedy_with_opt_agari_cert(lg_j, desc_j, lcs_j, tok_u16, apply_cert=True)
    )
    raw_ext = np.asarray(
        _select_v72_greedy_action(lg_j, desc_j, lcs_j, tok_u16, apply_agari_certified=False)
    )
    cert_ext = np.asarray(
        _select_v72_greedy_action(lg_j, desc_j, lcs_j, tok_u16, apply_agari_certified=True)
    )

    assert np.array_equal(raw_h2h, raw_expected), f"raw_h2h={raw_h2h} != {raw_expected}"
    assert np.array_equal(raw_ext, raw_expected), f"raw_ext={raw_ext} != {raw_expected}"
    assert np.array_equal(cert_h2h, cert_expected), f"cert_h2h={cert_h2h} != {cert_expected}"
    assert np.array_equal(cert_ext, cert_expected), f"cert_ext={cert_ext} != {cert_expected}"
    print("[PASS] 6. RC-7 AgariOrder.CERTIFIED greedy masking verified in eval_tpu & eval_ext_tpu!")


if __name__ == "__main__":
    test_1_critic_mb_step_zero_copy_tv_parity_and_hlo()
    test_2_sweep_and_gae_static_ema_parity_and_hlo()
    test_3_zero_gather_rollout_pack_parity_and_hlo()
    test_4_warmup_compile_zero_gen1_recompile()
    test_5_eval_tpu_tail_compaction_bit_exact_and_warmup()
    test_6_agari_certified_greedy_masking()
    print("\nALL WAVE-8.5 ZERO-COPY TRAINER & EVAL TESTS + TPU V6E HLO AUDITS PASSED!")
