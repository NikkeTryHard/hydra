"""Wave-8 Slice C Integration, Parity, Race-Detection, Parallel-Warmup & Offline TPU v6e Audit.

Verifies every Slice C integration deliverable strictly on CPU (`JAX_PLATFORMS=cpu`, zero GPU):
1. `dispatch.py`: Wave-8 Option-A VMEM EditScorer default in `tier2` + `HYDRA3_TPU_LEGACY_EDIT_SC=1` fallback.
2. `model.py`: Raw `u16` bitcast + `[B, 39, 128]` wire + `desc_bk [B, 32, 16]` parity.
3. `trainer.py` hoisted `stack_backbone_weights_stage01`/`unstack_backbone_dweights_stage01` + unified
   `lax.fori_loop` Replay+G1-TV + co-accumulated `_fork_grad_fn` gradient & optimizer update parity on
   `14m` `tier2` (`interpret=True`, `detect_races=True`).
4. `eval_tpu.py` Wave-8 host AVX-512 `pack_partitioned_step` + 2-cohort ping-pong + `edit_scorer_vmem`:
   100% action & `arena_pl120` parity vs unpartitioned reference on real C++ `MahCuTpuPool`.
5. 2-Cohort Ping-Pong CRN Forks (`aux cohorts 2 & 3`) + vectorized root selection exact parity vs 1-cohort.
6. End-to-end `Hydra3TpuTrainer.run_generation` (real C++ `MahCuTpuPool`, League + Replay + 1x/gen G1-TV
   + 2-cohort CRN Forks + `tier2` `interpret=True` `detect_races=True` + `warmup_compile` 0-recompile proof).
7. Offline TPU `v6e` (`TPU v6 lite`) StableHLO audit of production `14m` (`B_micro=2048, B_hero=432,
   B_opp=180, B_act=1536, P=256`): 0 `searchsorted` while loops, 0 `edit_scorer_sc` gathers/scatters,
   EXACTLY 1 `backbone_vert_train` call site in `critic_mb_step_fn` (not 2 or 3!), 0 dead `_full_eval`
   `lax.cond` in league rollout / eval, and compact StableHLO IR size table.

Run strictly with:
    PYTHONPATH=/home/cachybtw/tmp/build_mahcu_tpu_w8a:/home/cachybtw/dev/hydra3/hydra3_tpu \
        JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" python3 -u hydra3_tpu/tests/test_wave8_pipeline.py
"""

from __future__ import annotations

import os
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
from hydra3_tpu.config import PUBLIC_WIRE_WIDTH, V72ModelConfig, V72RlConfig, payoff_vector
from hydra3_tpu.eval_tpu import (
    _get_dual_greedy_step_full_fn,
    _get_dual_greedy_step_part_fn,
    compact_partition_sizes,
    evaluate_h2h_tpu,
)
from hydra3_tpu.kernels.dispatch import make_kernel_ops
from hydra3_tpu.model import _f32, forward_model
from hydra3_tpu.optim import init_opt_state, optimizer_step
from hydra3_tpu.rl_loss import (
    actor_minibatch_loss,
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
    StepOutcome,
    make_initial_train_state,
)
from jax import export, lax
from jax._src import mesh as jax_mesh


def _max_abs(a: jax.Array, b: jax.Array) -> float:
    return float(jnp.max(jnp.abs(_f32(a) - _f32(b))))


def _rel(a: jax.Array, b: jax.Array) -> float:
    af, bf = _f32(a), _f32(b)
    return float(jnp.linalg.norm(af - bf) / jnp.maximum(jnp.linalg.norm(af), 1.0e-8))


# Test 1: dispatch.py Wave-8 VMEM EditScorer Default + Legacy Fallback


def test_dispatch_vmem_default_and_legacy_fallback() -> None:
    prev = os.environ.pop("HYDRA3_TPU_LEGACY_EDIT_SC", None)
    try:
        tr_ops, ro_ops = make_kernel_ops("tier2", interpret=True)
        for name, ops in (("train_ops", tr_ops), ("rollout_ops", ro_ops)):
            ak = ops["edit_scorer_all_k"]
            ch = ops["edit_scorer_chosen"]
            ak_fn = getattr(ak, "func", ak)
            ch_fn = getattr(ch, "func", ch)
            assert ak_fn.__name__ == "edit_scorer_all_k_vmem", f"{name} all_k={ak_fn.__name__}"
            assert ch_fn.__name__ == "edit_scorer_chosen_vmem", f"{name} chosen={ch_fn.__name__}"

        os.environ["HYDRA3_TPU_LEGACY_EDIT_SC"] = "1"
        tr_leg, ro_leg = make_kernel_ops("tier2", interpret=True)
        for name, ops in (("train_ops", tr_leg), ("rollout_ops", ro_leg)):
            ak_fn = getattr(ops["edit_scorer_all_k"], "func", ops["edit_scorer_all_k"])
            ch_fn = getattr(ops["edit_scorer_chosen"], "func", ops["edit_scorer_chosen"])
            assert ak_fn.__name__ == "edit_scorer_all_k", f"legacy {name} all_k={ak_fn.__name__}"
            assert ch_fn.__name__ == "edit_scorer_chosen", f"legacy {name} chosen={ch_fn.__name__}"
    finally:
        if prev is None:
            os.environ.pop("HYDRA3_TPU_LEGACY_EDIT_SC", None)
        else:
            os.environ["HYDRA3_TPU_LEGACY_EDIT_SC"] = prev
    print(
        "[PASS] 1. dispatch.py wires edit_scorer_vmem by default (+ HYDRA3_TPU_LEGACY_EDIT_SC=1 fallback)"
    )


# Test 2: model.py 128-aligned u16 + desc_bk Bit-Exact Parity (XLA & Tier-2)


def test_model_pad128_u16_and_desc_bk_parity() -> None:
    pool = mext.MahCuTpuPool(_TABLES_DIR, 12, 2, 4, 101, 0, 16)
    pool.reset_cohort(0, True)
    v = pool.views(0)

    a_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    q_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=True)
    ap = init_model_params(a_cfg, seed=11)
    qp = init_model_params(q_cfg, seed=22)
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)

    tok96_bf = lax.bitcast_convert_type(jnp.asarray(v["tok_pub_u16"]), jnp.bfloat16)
    tok128_u16 = jnp.asarray(v["tok_pub_pad128_u16"])
    priv_bf = lax.bitcast_convert_type(jnp.asarray(v["priv_extra_u16"]), jnp.bfloat16)
    priv_u16 = jnp.asarray(v["priv_extra_u16"])
    ev = jnp.asarray(v["events_u32"])
    el = jnp.asarray(v["event_lens"], dtype=jnp.int32)
    desc_c = jnp.asarray(v["desc_compact"])
    gid = jnp.asarray(v["cand_game_id"])
    offs = jnp.asarray(v["cand_offsets"], dtype=jnp.int32)
    lcs = jnp.asarray(v["legal_counts"], dtype=jnp.int32)
    dbk = jnp.asarray(v["desc_bk"])

    # Pure XLA bit-exact match
    a_ref = forward_model(
        ap,
        a_cfg,
        tok96_bf,
        events_u32=ev,
        event_lens=el,
        desc_i8=desc_c,
        cand_game_id=gid,
        cand_offsets=offs,
        legal_counts=lcs,
        return_dense_bk=True,
    )
    a_w8 = forward_model(
        ap,
        a_cfg,
        tok128_u16,
        events_u32=ev,
        event_lens=el,
        desc_bk=dbk,
        legal_counts=lcs,
        return_dense_bk=True,
    )
    assert _max_abs(a_ref.action_logits, a_w8.action_logits) == 0.0
    assert _max_abs(a_ref.encoded, a_w8.encoded) == 0.0

    q_ref = forward_model(
        qp,
        q_cfg,
        tok96_bf,
        tokens_priv_extra_bf16=priv_bf,
        events_u32=ev,
        event_lens=el,
        desc_i8=desc_c,
        cand_game_id=gid,
        cand_offsets=offs,
        legal_counts=lcs,
        return_dense_bk=True,
        u4=u4,
    )
    q_w8 = forward_model(
        qp,
        q_cfg,
        tok128_u16,
        tokens_priv_extra_bf16=priv_u16,
        events_u32=ev,
        event_lens=el,
        desc_bk=dbk,
        legal_counts=lcs,
        return_dense_bk=True,
        u4=u4,
    )
    assert _max_abs(q_ref.action_logits, q_w8.action_logits) == 0.0

    # Tier-2 Wave-8 Pallas (interpret=True, detect_races=True) parity vs XLA
    tr_ops, ro_ops = make_kernel_ops("tier2", interpret=True)
    a_t2_ro = forward_model(
        ap,
        a_cfg,
        tok128_u16,
        events_u32=ev,
        event_lens=el,
        desc_bk=dbk,
        legal_counts=lcs,
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
        kernel_ops=ro_ops,
    )
    a_t2_tr = forward_model(
        ap,
        a_cfg,
        tok128_u16,
        events_u32=ev,
        event_lens=el,
        desc_bk=dbk,
        legal_counts=lcs,
        return_dense_bk=True,
        kernel_ops=tr_ops,
    )
    ro_diff = _max_abs(a_ref.action_logits, a_t2_ro.action_logits)
    tr_diff = _max_abs(a_ref.action_logits, a_t2_tr.action_logits)
    assert ro_diff < 5e-2 and tr_diff < 5e-2, (
        f"tier2 forward diff too high: ro={ro_diff}, tr={tr_diff}"
    )
    print(
        f"[PASS] 2. model.py 128-aligned u16 + desc_bk bit-exact XLA (0.0) & tier2 parity (ro={ro_diff:.2e}, tr={tr_diff:.2e})"
    )


# Test 3: Hoisted Backbone Stack/Unstack + Unified fori_loop TV + Fork Co-Accum Parity


def test_hoisted_actor_critic_and_unified_tv_parity() -> None:
    """Verify hoisted 2x3L actor_mb_step & unified Replay+TV+Fork critic_mb_step vs unhoisted ref."""
    a_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    q_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=True)
    # 2 cohorts x 2 horizon = 4 steps, pack_steps=2 -> n_grp_total=2, num_minibatches=1 -> n_grp_mb=2!
    # B_micro = 2 * 6 = 12 -> triggers m_tile=512 (n_sb=4) in backbone_vert_train!
    rl_cfg = V72RlConfig(
        gens=2,
        batch_per_cohort=6,
        num_cohorts=2,
        horizon=2,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        critic_replay_gens=0,
        critic_replay_passes=0,
        frozen_league_frac=0.0,
        fork_max_count=4,
        fork_horizon=2,
        fork_waves=2,
        fork_pair_weight=0.5,
        tv_critic_slots=4,
        tv_critic_cap=64,
        tv_batch_size=12,  # == B_micro -> exercises unified lax.fori_loop TV path!
        tv_min_fill=12,
        tv_critic_weight=0.25,
        tv_critic_passes=1,
    )
    tr_ops, ro_ops = make_kernel_ops("tier2", interpret=True)
    trainer = Hydra3TpuTrainer(
        a_cfg,
        q_cfg,
        rl_cfg,
        pack_steps=2,
        kernel_ops=tr_ops,
        rollout_kernel_ops=ro_ops,
        seed=314,
        auto_warmup_compile=False,
    )
    assert trainer._can_hoist_actor_bb and trainer._can_hoist_privq_bb
    assert trainer._use_unified_tv

    ap = init_model_params(a_cfg, seed=41)
    qp = init_model_params(q_cfg, seed=42)
    a_opt = init_opt_state(ap, a_cfg)
    q_opt = init_opt_state(qp, q_cfg)
    u4 = trainer.u4

    pool = mext.MahCuTpuPool(_TABLES_DIR, 12, 2, 4, 515, 0, 16)
    pool.reset_cohort(0, True)
    pool.reset_cohort(1, True)
    v0, v1 = pool.views(0), pool.views(1)

    def _mk_grp(v: dict[str, Any]) -> PackedRolloutGroup:
        return PackedRolloutGroup(
            tok_pub_bf16=lax.bitcast_convert_type(jnp.asarray(v["tok_pub_u16"]), jnp.bfloat16),
            priv_extra_bf16=lax.bitcast_convert_type(
                jnp.asarray(v["priv_extra_u16"]), jnp.bfloat16
            ),
            events_u32=jnp.asarray(v["events_u32"]),
            event_lens=jnp.asarray(v["event_lens"], dtype=jnp.int32),
            desc_bk=jnp.asarray(v["desc_bk"]),
            legal_counts=jnp.asarray(v["legal_counts"], dtype=jnp.int32),
            b1_cd1_u8=jnp.asarray(v["b1_cd1_u8"]),
            b2_wait_u32=jnp.asarray(v["b2_wait_u64"].view(np.uint32).reshape(-1, 3, 2)),
            b2_danger_u32=jnp.asarray(v["b2_danger_u64"].view(np.uint32).reshape(-1, 3, 2)),
            actor_seat=jnp.asarray(v["actor_seat"], dtype=jnp.int32),
        )

    pkts_all = jax.tree.map(lambda a, b: jnp.stack([a, b], axis=0), _mk_grp(v0), _mk_grp(v1))
    rng = np.random.default_rng(707)
    n_g, B_m = 2, 12
    ch_local = jnp.zeros((n_g, B_m), dtype=jnp.int32)
    old_lp = jnp.full((n_g, B_m, 32), -2.0, dtype=jnp.float32)
    ema_lp = jnp.full((n_g, B_m, 32), -2.1, dtype=jnp.float32)
    q_all = jnp.asarray(rng.normal(0.0, 0.3, (n_g, B_m, 32)).astype(np.float32))
    hero_all = jnp.ones((n_g, B_m), dtype=jnp.bool_)
    adv_all = jnp.asarray(rng.normal(0.0, 0.4, (n_g, B_m)).astype(np.float32))
    rk4_all = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None, None], (n_g, B_m, 4, 4))
    hlg_all = jnp.asarray(rng.normal(0.0, 3000.0, (n_g, B_m)).astype(np.float32))
    hlgm_all = jnp.ones((n_g, B_m), dtype=jnp.float32)

    # A. Actor hoisted vs unhoisted reference
    lr_a = jnp.float32(8.0e-5)
    aq = jnp.float32(0.5)
    es = jnp.float32(0.01)
    ku = jnp.float32(0.0003)

    ap_new, _, a_aux, _a_gn, _, _, a_nf = trainer._actor_mb_step(
        jax.tree.map(jnp.copy, ap),
        jax.tree.map(jnp.copy, a_opt),
        pkts_all,
        ch_local,
        old_lp,
        ema_lp,
        q_all,
        hero_all,
        adv_all,
        rk4_all,
        hlg_all,
        hlgm_all,
        jnp.int32(0),
        aq,
        es,
        ku,
        lr_a,
    )
    assert not bool(a_nf)

    # Unhoisted single-microbatch jitted ref (avoids 4x LLVM unroll on CPU interpret=True!)
    @jax.jit
    def _one_actor_grad(ap_in, pkt_g, ch_g, old_g, ema_g, q_g, hero_g, adv_g, rk4_g, hlg_g, hlgm_g):
        return jax.value_and_grad(
            lambda p: actor_minibatch_loss(
                p,
                a_cfg,
                rl_cfg,
                tokens_bf16=pkt_g.tok_pub_bf16,
                events_u32=pkt_g.events_u32,
                event_lens=pkt_g.event_lens,
                desc_bk=pkt_g.desc_bk,
                legal_counts=pkt_g.legal_counts,
                chosen_local=ch_g,
                old_logp=old_g,
                ema_logp=ema_g,
                q_priv=q_g,
                adv_td=adv_g,
                hero_mask=hero_g,
                rank4_soft_tgt=rk4_g,
                hlgauss_tgt=hlg_g,
                hlgauss_mask=hlgm_g,
                b1_target_u8=pkt_g.b1_cd1_u8,
                b2_wait_u64=pkt_g.b2_wait_u32,
                b2_danger_u64=pkt_g.b2_danger_u32,
                alpha_q=aq,
                ent_scale=es,
                kl_unif_beta=ku,
                kernel_ops=tr_ops,
            ),
            has_aux=True,
        )(ap_in)

    @jax.jit
    def _actor_opt_ref(ap_in, g_in, aopt_in):
        return optimizer_step(
            ap_in, g_in, aopt_in, a_cfg, lr=lr_a, region_b_wd=rl_cfg.region_b_wd, rl_cfg=rl_cfg
        )

    g_a_ref = jax.tree.map(jnp.zeros_like, ap)
    aux_a_sum = None
    for gi in range(n_g):
        pkt_g = jax.tree.map(lambda x, _gi=gi: x[_gi], pkts_all)
        (_, ax), gr = _one_actor_grad(
            ap,
            pkt_g,
            ch_local[gi],
            old_lp[gi],
            ema_lp[gi],
            q_all[gi],
            hero_all[gi],
            adv_all[gi],
            rk4_all[gi],
            hlg_all[gi],
            hlgm_all[gi],
        )
        g_a_ref = jax.tree.map(lambda a, g: a + g * jnp.float32(0.5), g_a_ref, gr)
        aux_a_sum = ax if aux_a_sum is None else jax.tree.map(lambda s, x: s + x, aux_a_sum, ax)
    ap_ref, _, _ = _actor_opt_ref(ap, g_a_ref, a_opt)
    a_aux_ref = jax.tree.map(lambda s: s * jnp.float32(0.5), aux_a_sum)
    a_param_diff = max(_max_abs(ap_new[k], ap_ref[k]) for k in ap)
    a_loss_diff = abs(float(a_aux["loss_total"]) - float(a_aux_ref["loss_total"]))
    assert a_param_diff < 1e-6 and a_loss_diff < 1e-6, (
        f"Hoisted actor mismatch: p={a_param_diff}, l={a_loss_diff}"
    )

    # B. Critic hoisted + unified fori_loop G1-TV + co-accumulated CRN Fork vs reference
    ch_desc_all = pkts_all.desc_bk[:, :, 0, :]
    ret_all = jnp.asarray(rng.normal(0.0, 0.6, (n_g, B_m)).astype(np.float32))
    crit_slab = CriticReplayGroup(
        tok_pub_bf16=pkts_all.tok_pub_bf16,
        priv_extra_bf16=pkts_all.priv_extra_bf16,
        events_u32=pkts_all.events_u32,
        event_lens=pkts_all.event_lens,
        chosen_desc_i8=ch_desc_all,
        returns=ret_all,
        rank4_soft_tgt=rk4_all,
        hlgauss_tgt=hlg_all,
        hlgauss_mask=hlgm_all,
    )
    # Build TV ring [64, ...]
    cap = 64
    tv_ring = (
        jnp.tile(pkts_all.tok_pub_bf16[0], (6, 1, 1))[:cap],
        jnp.tile(pkts_all.priv_extra_bf16[0], (6, 1, 1))[:cap],
        jnp.tile(pkts_all.events_u32[0], (6, 1))[:cap],
        jnp.tile(pkts_all.event_lens[0], (6,))[:cap],
        jnp.tile(ch_desc_all[0], (6, 1))[:cap],
        jnp.tile(ret_all[0], (6,))[:cap],
        jnp.tile(rk4_all[0], (6, 1, 1))[:cap],
    )
    tv_fill = jnp.int32(32)
    tv_key = jax.random.key(9876)
    tv_w = jnp.float32(0.25)
    fk_w = jnp.float32(0.5)
    lr_c = jnp.float32(1.0e-4)

    # Fork batch P=4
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

    fk_g, fk_aux = trainer._fork_grad_fn(qp, fork_batch, fk_w)
    qp_new, _, _c_aux, tv_aux, _c_gn, _, _, c_nf = trainer._critic_mb_step(
        jax.tree.map(jnp.copy, qp),
        jax.tree.map(jnp.copy, q_opt),
        crit_slab,
        jnp.arange(n_g, dtype=jnp.int32),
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
    assert not bool(c_nf)

    # Single-step jitted refs (1 compile per distinct function -> fast CPU interpret=True!)
    @jax.jit
    def _one_crit_grad(qp_in, cg):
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
                kernel_ops=tr_ops,
            ),
            has_aux=True,
        )(qp_in)

    @jax.jit
    def _one_tv_grad(qp_in, tv_idx_in):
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
                kernel_ops=tr_ops,
            ),
            has_aux=True,
        )(qp_in)

    @jax.jit
    def _one_fork_grad(qp_in, fb):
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
                kernel_ops=tr_ops,
            ),
            has_aux=True,
        )(qp_in)

    @jax.jit
    def _crit_opt_ref(qp_in, g_in, qopt_in):
        return optimizer_step(
            qp_in, g_in, qopt_in, q_cfg, lr=lr_c, region_b_wd=rl_cfg.critic_wd, rl_cfg=rl_cfg
        )

    g_c_ref = jax.tree.map(jnp.zeros_like, qp)
    for gi in range(n_g):
        cg = jax.tree.map(lambda x, _gi=gi: x[_gi], crit_slab)
        (_, _), gr = _one_crit_grad(qp, cg)
        g_c_ref = jax.tree.map(lambda a, g: a + g * jnp.float32(0.5), g_c_ref, gr)

    tv_idx = jax.random.randint(tv_key, shape=(B_m,), minval=0, maxval=tv_fill, dtype=jnp.int32)
    (_, tv_aux_ref), gr_tv = _one_tv_grad(qp, tv_idx)
    g_c_ref = jax.tree.map(lambda a, g: a + g * tv_w, g_c_ref, gr_tv)

    (_, fk_aux_ref), gr_fk = _one_fork_grad(qp, fork_batch)
    g_c_ref = jax.tree.map(lambda a, g: a + g * fk_w, g_c_ref, gr_fk)

    qp_ref, _, _ = _crit_opt_ref(qp, g_c_ref, q_opt)
    c_param_diff = max(_max_abs(qp_new[k], qp_ref[k]) for k in qp)
    tv_mse_diff = abs(float(tv_aux["tv_q_mse"]) - float(tv_aux_ref["tv_q_mse"]))
    tv_ce_diff = abs(float(tv_aux["tv_q_rk4_ce"]) - float(tv_aux_ref["tv_q_rk4_ce"]))
    tv_vce_diff = abs(float(tv_aux["tv_v_rk4_ce"]) - float(tv_aux_ref["tv_v_rk4_ce"]))
    fk_diff = abs(float(fk_aux["fork_loss"]) - float(fk_aux_ref["fork_loss"]))
    assert c_param_diff < 1e-6, f"Critic hoisted+unified TV+fork param diff={c_param_diff}"
    assert max(tv_mse_diff, tv_ce_diff, tv_vce_diff, fk_diff) < 1e-6

    # Also verify tv_active=False skips TV cleanly (exact 0.0 TV aux)
    _, _, _, tv_aux_off, _, _, _, _ = trainer._critic_mb_step(
        jax.tree.map(jnp.copy, qp),
        jax.tree.map(jnp.copy, q_opt),
        crit_slab,
        jnp.arange(n_g, dtype=jnp.int32),
        lr_c,
        tv_ring,
        tv_fill,
        jnp.bool_(False),
        tv_key,
        jnp.int32(1),
        tv_w,
        jax.tree.map(jnp.zeros_like, qp),
        jnp.bool_(False),
    )
    assert all(float(v) == 0.0 for v in tv_aux_off.values())
    print(
        f"[PASS] 3. Hoisted 14m tier2 (detect_races=True) parity | "
        f"actor_dp={a_param_diff:.2e} critic_tv_fork_dp={c_param_diff:.2e} "
        f"tv_aux_diff={max(tv_mse_diff, tv_ce_diff, tv_vce_diff):.2e}"
    )


# Test 4: eval_tpu.py Host-Partitioned + 2-Cohort Ping-Pong + EditScorer VMEM Parity


def test_eval_h2h_host_partition_and_2cohort_parity() -> None:
    a_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    hero_p = init_model_params(a_cfg, seed=71)
    opp_p = init_model_params(a_cfg, seed=72)
    _, ro_ops = make_kernel_ops("tier2", interpret=True)

    # Part A: Single-step parity at B=64 with real MahCuTpuPool (XLA bit-exact 64/64 + tier2 detect_races=True!)
    B = 64
    B_maj, B_min = compact_partition_sizes(B, 0.25)
    assert (B_maj, B_min) == (60, 36) and compact_partition_sizes(512, 0.25) == (432, 180)
    pool = mext.MahCuTpuPool(_TABLES_DIR, B, 4, 4, 888, 0, 16)
    pool.reset_eval_quads(2, 81000, 0, False)
    v = pool.views(2)
    seat_rot = np.arange(B, dtype=np.int32) & 3
    use_minor = v["actor_seat"] == seat_rot
    part = pool.pack_partitioned_step(2, use_minor, B_maj, B_min)
    assert part["fits"]

    # A1. XLA single-step must be 64/64 bit-exact
    fn_part_xla = _get_dual_greedy_step_part_fn(a_cfg, B, B_maj, B_min, {}, "cpu")
    fn_full_xla = _get_dual_greedy_step_full_fn(a_cfg, B, {}, "cpu", use_desc_bk=True)
    ch_part_xla = fn_part_xla(
        opp_p,
        hero_p,
        jnp.asarray(part["maj_tok_pad128_u16"]),
        jnp.asarray(part["maj_events_u32"]),
        jnp.asarray(part["maj_event_lens"]),
        jnp.asarray(part["maj_desc_bk"]),
        jnp.asarray(part["maj_legal_counts"]),
        jnp.asarray(part["min_tok_pad128_u16"]),
        jnp.asarray(part["min_events_u32"]),
        jnp.asarray(part["min_event_lens"]),
        jnp.asarray(part["min_desc_bk"]),
        jnp.asarray(part["min_legal_counts"]),
        jnp.asarray(part["inv_slot"]),
        jnp.asarray(part["use_minor_u8"]),
    )
    ch_full_xla = fn_full_xla(
        opp_p,
        hero_p,
        jnp.asarray(v["tok_pub_pad128_u16"]),
        jnp.asarray(v["events_u32"]),
        jnp.asarray(v["event_lens"]),
        jnp.asarray(v["desc_bk"]),
        jnp.asarray(v["legal_counts"]),
        jnp.asarray(use_minor),
    )
    assert bool(jnp.all(ch_part_xla == ch_full_xla)), (
        f"XLA single-step eval action mismatch: {int(jnp.sum(ch_part_xla != ch_full_xla))}/64"
    )

    # A2. Tier-2 Wave-8 Pallas (interpret=True, detect_races=True) logit & non-tied action parity
    # (3-game packed BF16 softmax reduction order across slot%3 can nudge random-init ties by ~4e-3)
    ma_p = forward_model(
        opp_p,
        a_cfg,
        jnp.asarray(part["maj_tok_pad128_u16"]),
        events_u32=jnp.asarray(part["maj_events_u32"]),
        event_lens=jnp.asarray(part["maj_event_lens"]),
        desc_bk=jnp.asarray(part["maj_desc_bk"]),
        legal_counts=jnp.asarray(part["maj_legal_counts"]),
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
        kernel_ops=ro_ops,
    ).action_logits
    mi_p = forward_model(
        hero_p,
        a_cfg,
        jnp.asarray(part["min_tok_pad128_u16"]),
        events_u32=jnp.asarray(part["min_events_u32"]),
        event_lens=jnp.asarray(part["min_event_lens"]),
        desc_bk=jnp.asarray(part["min_desc_bk"]),
        legal_counts=jnp.asarray(part["min_legal_counts"]),
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
        kernel_ops=ro_ops,
    ).action_logits
    comb = jnp.where(
        jnp.asarray(part["use_minor_u8"]) != 0,
        jnp.asarray(part["inv_slot"]) + B_maj,
        jnp.asarray(part["inv_slot"]),
    )
    l_part_t2 = jnp.concatenate([ma_p, mi_p], axis=0)[comb]
    ma_f = forward_model(
        opp_p,
        a_cfg,
        jnp.asarray(v["tok_pub_pad128_u16"]),
        events_u32=jnp.asarray(v["events_u32"]),
        event_lens=jnp.asarray(v["event_lens"]),
        desc_bk=jnp.asarray(v["desc_bk"]),
        legal_counts=jnp.asarray(v["legal_counts"]),
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
        kernel_ops=ro_ops,
    ).action_logits
    mi_f = forward_model(
        hero_p,
        a_cfg,
        jnp.asarray(v["tok_pub_pad128_u16"]),
        events_u32=jnp.asarray(v["events_u32"]),
        event_lens=jnp.asarray(v["event_lens"]),
        desc_bk=jnp.asarray(v["desc_bk"]),
        legal_counts=jnp.asarray(v["legal_counts"]),
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
        kernel_ops=ro_ops,
    ).action_logits
    l_full_t2 = jnp.where(jnp.asarray(use_minor)[:, None], mi_f, ma_f)
    t2_logit_diff = _max_abs(l_part_t2, l_full_t2)
    assert t2_logit_diff < 1e-2, f"Tier-2 partitioned vs full logit diff too high: {t2_logit_diff}"

    fn_part = _get_dual_greedy_step_part_fn(a_cfg, B, B_maj, B_min, ro_ops, "cpu")
    ch_part = fn_part(
        opp_p,
        hero_p,
        jnp.asarray(part["maj_tok_pad128_u16"]),
        jnp.asarray(part["maj_events_u32"]),
        jnp.asarray(part["maj_event_lens"]),
        jnp.asarray(part["maj_desc_bk"]),
        jnp.asarray(part["maj_legal_counts"]),
        jnp.asarray(part["min_tok_pad128_u16"]),
        jnp.asarray(part["min_events_u32"]),
        jnp.asarray(part["min_event_lens"]),
        jnp.asarray(part["min_desc_bk"]),
        jnp.asarray(part["min_legal_counts"]),
        jnp.asarray(part["inv_slot"]),
        jnp.asarray(part["use_minor_u8"]),
    )
    slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
    valid_bk = slot_k < jnp.asarray(v["legal_counts"], dtype=jnp.int32)[:, None]
    ch_from_l = jnp.argmax(jnp.where(valid_bk, l_part_t2, -1.0e30), axis=-1).astype(jnp.int32)
    assert bool(jnp.all(ch_part == ch_from_l)), "Compiled _dual_greedy_step_part != direct argmax!"
    ch_full_t2 = jnp.argmax(jnp.where(valid_bk, l_full_t2, -1.0e30), axis=-1).astype(jnp.int32)
    # Every game whose top1-top2 margin exceeds 2*t2_logit_diff must match identically
    sorted_f = np.sort(np.asarray(jnp.where(valid_bk, l_full_t2, -1.0e30)), axis=-1)
    margins = sorted_f[:, -1] - sorted_f[:, -2]
    clear = margins > (2.0 * t2_logit_diff + 1e-4)
    assert bool(np.all(np.asarray(ch_part)[clear] == np.asarray(ch_full_t2)[clear]))

    # Part B: Full bidirectional evaluate_h2h_tpu parity (host-partitioned 2-cohort vs unpartitioned 1-cohort!)
    # Use a compact 2L-64W config under XLA so all 128 full real MahCu hanchans finish in ~5s on CPU
    # (Part A already verified full 14m tier2 detect_races=True!).
    f_cfg = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=False
    )
    fh = init_model_params(f_cfg, seed=81)
    fo = init_model_params(f_cfg, seed=82)

    ev_w8 = evaluate_h2h_tpu(
        fh, fo, f_cfg, pool, cohort=2, cohort2=3, eval_seed=81000, num_quads_per_dir=16
    )

    class _NoPartPoolProxy:
        """Proxy hiding pack_partitioned_step to force full unpartitioned single-cohort reference."""

        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.batch_per_cohort = inner.batch_per_cohort
            self.num_cohorts = 3  # forces single-cohort

        def reset_eval_quads(self, *a, **kw):
            return self._inner.reset_eval_quads(*a, **kw)

        def step_and_encode(self, *a, **kw):
            return self._inner.step_and_encode(*a, **kw)

        def views(self, c: int):
            return self._inner.views(c)

    ev_ref = evaluate_h2h_tpu(
        fh,
        fo,
        f_cfg,
        _NoPartPoolProxy(pool),
        cohort=2,
        cohort2=None,
        eval_seed=81000,
        num_quads_per_dir=16,
    )
    assert ev_w8["games"] == 128 and ev_ref["games"] == 128
    assert abs(ev_w8["arena_pl120"] - ev_ref["arena_pl120"]) < 1e-6, (
        f"Eval PL120 mismatch: w8={ev_w8['arena_pl120']} vs ref={ev_ref['arena_pl120']}"
    )
    assert ev_w8["quad_pl120_net"] == ev_ref["quad_pl120_net"], "Per-quad PL120 diverged!"
    assert ev_w8["rank_rates"] == ev_ref["rank_rates"]
    assert abs(ev_w8["call_rate"] - ev_ref["call_rate"]) < 1e-9
    assert abs(ev_w8["riichi_rate"] - ev_ref["riichi_rate"]) < 1e-9
    print(
        f"[PASS] 4. eval_tpu Wave-8 host-partition + 2-cohort ping-pong parity | "
        f"XLA 64/64 exact, 14m tier2 max_logit_diff={t2_logit_diff:.2e} | "
        f"128g H2H PL120={ev_w8['arena_pl120']:+.2f} (0.00 diff vs ref)"
    )


# Test 5: 2-Cohort Ping-Pong CRN Forks vs 1-Cohort Exact Parity


def test_2cohort_vs_1cohort_crn_fork_parity() -> None:
    f_cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=False)
    q_cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=True)
    rl_cfg = V72RlConfig(
        batch_per_cohort=12,
        num_cohorts=2,
        horizon=2,
        num_minibatches=2,
        fork_max_count=6,
        fork_horizon=4,
        fork_waves=2,
    )
    ap = init_model_params(f_cfg, seed=91)
    qp = init_model_params(q_cfg, seed=92)
    tr = Hydra3TpuTrainer(f_cfg, q_cfg, rl_cfg, pack_steps=1, seed=555, auto_warmup_compile=False)

    pool = mext.MahCuTpuPool(_TABLES_DIR, 12, 4, 4, 666, 0, 16)
    pool.reset_cohort(0, True)
    pool.save_fork_snaps(0, np.arange(6, dtype=np.int32), 0)
    unif = np.array([True, True, False, False, False, False], dtype=np.bool_)
    ref_aids = np.full((6,), -1, dtype=np.int32)

    fb_2c = tr._run_crn_forks(
        ap, qp, pool, gen=3, num_pairs=6, unif_mask_np=unif, ref_action_ids_np=ref_aids
    )

    class _3CohortProxy:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.batch_per_cohort = inner.batch_per_cohort
            self.num_cohorts = 3

        def materialize_crn_forks(
            self, dst_c: int, num_pairs: int, seed: int, enc_priv: bool = True
        ):
            return self._inner.materialize_crn_forks(dst_c, num_pairs, seed, enc_priv, 0)

        def step_and_encode(self, *a, **kw):
            return self._inner.step_and_encode(*a, **kw)

        def encode_priv_only(self, *a, **kw):
            return self._inner.encode_priv_only(*a, **kw)

        def views(self, c: int):
            return self._inner.views(c)

    fb_1c = tr._run_crn_forks(
        ap,
        qp,
        _3CohortProxy(pool),
        gen=3,
        num_pairs=6,
        unif_mask_np=unif,
        ref_action_ids_np=ref_aids,
    )
    for idx, name in enumerate(
        ("tok", "priv", "ev", "el", "desc_ch", "desc_alt", "dg_p", "valid_p", "unif")
    ):
        diff = float(jnp.max(jnp.abs(_f32(fb_2c[idx]) - _f32(fb_1c[idx]))))
        assert diff < 1e-6, f"2-cohort vs 1-cohort CRN fork mismatch on {name}: diff={diff}"
    print(
        "[PASS] 5. 2-Cohort Ping-Pong CRN Forks + vectorized root selection == 1-Cohort (max diff < 1e-6)"
    )


# Test 6: End-to-End Wave-8 Trainer (Tier-2 detect_races=True + Warmup 0-Recompile!)


def test_end_to_end_trainer_tier2_and_warmup_zero_recompile() -> None:
    # End-to-end 3-gen Hydra3TpuTrainer.run_generation on real C++ MahCuTpuPool (Bc=64, 4 cohorts):
    # exercises host AVX-512 pack_partitioned_step, 128-aligned u16 H2D, desc_bk, 2-cohort ping-pong
    # CRN forks, CriticReplayRing, exact 1x/gen unified fori_loop G1-TV, AND warmup_compile 0-recompile!
    # (Full 14m tier2 detect_races=True forward+backward+eval kernels are already verified in Tests 2, 3, 4
    # and full 14m production TPU v6e StableHLO IR is audited in Test 7.)
    f_a_cfg = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=False
    )
    f_q_cfg = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=True
    )
    rl_64 = V72RlConfig(
        gens=3,
        batch_per_cohort=64,
        num_cohorts=2,
        horizon=2,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=2,
        critic_warmup_gens=0,
        critic_replay_gens=2,
        critic_replay_passes=1,
        frozen_league_frac=0.25,
        fork_max_count=8,
        fork_horizon=2,
        fork_waves=2,
        fork_pair_weight=0.5,
        tv_critic_slots=4,
        tv_critic_cap=256,
        tv_batch_size=64,  # == B_micro (pack_steps=1 * Bc=64) -> unified fori_loop TV!
        tv_min_fill=16,
        tv_critic_weight=0.25,
        tv_critic_passes=1,
    )
    pool64 = mext.MahCuTpuPool(_TABLES_DIR, 64, 4, 4, 1234, 0, 16)
    pool64.reset_cohort(0, True)
    pool64.reset_cohort(1, True)
    ap_f = init_model_params(f_a_cfg, seed=101)
    qp_f = init_model_params(f_q_cfg, seed=102)
    opp_f = init_model_params(f_a_cfg, seed=103)
    st64 = make_initial_train_state(ap_f, qp_f, f_a_cfg, f_q_cfg, seed=104)
    tr64 = Hydra3TpuTrainer(
        f_a_cfg, f_q_cfg, rl_64, pack_steps=1, seed=105, auto_warmup_compile=False
    )
    assert tr64._use_unified_tv

    wt = tr64.warmup_compile(
        st64,
        league_opp=opp_f,
        use_host_partition=True,
        use_2cohort_forks=True,
        include_tv_unif_eval=False,
        max_workers=2,
        force_on_cpu=True,
    )
    assert wt["num_kernels"] >= 8.0 and wt["total_s"] > 0.0

    # Verify warmed executables hit cache with 0 recompile during Gen 1, Gen 2 & Gen 3!
    import logging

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
        st64, m1 = tr64.run_generation(st64, pool64, gen=1, league_opp=opp_f)
        # Seed TV ring before Gen 2 & Gen 3 so we verify exact 1x/gen unified G1-TV step count!
        assert tr64._tv_ring is not None
        if tr64._tv_ring.v_fill < tr64._tv_min_fill:
            v0_t = pool64.views(0)
            for _i in range(tr64._tv_min_fill):
                tr64._tv_ring.v_tok_pub[_i] = v0_t["tok_pub_u16"][_i]
                tr64._tv_ring.v_priv_ex[_i] = v0_t["priv_extra_u16"][_i]
                tr64._tv_ring.v_events[_i] = v0_t["events_u32"][_i]
                tr64._tv_ring.v_ev_lens[_i] = v0_t["event_lens"][_i]
                tr64._tv_ring.v_ch_desc[_i] = v0_t["desc_bk"][_i, 0]
                tr64._tv_ring.v_ret[_i] = float(tr64.u4_np[_i & 3])
                tr64._tv_ring.v_rk4[_i] = np.eye(4, dtype=np.float32)
            tr64._tv_ring.v_fill = tr64._tv_min_fill
            tr64._tv_ring._v_dirty_count = tr64._tv_ring.cap
        st64, m2 = tr64.run_generation(st64, pool64, gen=2, league_opp=opp_f)
        st64, m3 = tr64.run_generation(st64, pool64, gen=3, league_opp=opp_f)
    finally:
        jax.config.update("jax_log_compiles", prev_log)
        jax_logger.removeHandler(handler)

    for g_idx, m in ((1, m1), (2, m2), (3, m3)):
        assert m["nonfinite_steps"] == 0.0, f"gen {g_idx} nonfinite={m['nonfinite_steps']}"
        assert m["ep0_init_kl"] < 1e-4, f"gen {g_idx} ep0_init_kl={m['ep0_init_kl']}"
        assert m["fork_valid_n"] > 0.0, f"gen {g_idx} fork_valid_n={m['fork_valid_n']}"
    assert m2["tv_active"] == 1.0 and int(m2["tv_opt_steps"]) == int(m1["tv_opt_steps"]) + 1, (
        f"Expected exact 1x/gen TV step in Gen 2! m1={m1['tv_opt_steps']}, m2={m2['tv_opt_steps']}"
    )
    assert m3["tv_active"] == 1.0 and int(m3["tv_opt_steps"]) == int(m2["tv_opt_steps"]) + 1, (
        f"Expected exact 1x/gen TV step in Gen 3! m2={m2['tv_opt_steps']}, m3={m3['tv_opt_steps']}"
    )
    assert m3["replay_gens_fill"] == 2.0
    warmed_names = (
        "rollout_step_league_part_compact_fn",
        "actor_mb_step_fn",
        "critic_mb_step_fn",
        "fork_grad_fn",
        "fork_actor_step_fn",
        "fork_privq_root_fn",
        "fork_boot_val_fn",
    )
    recompiled = [
        nm for nm in warmed_names if any(f"Compiling jit({nm})" in ln for ln in compile_logs)
    ]
    assert not recompiled, (
        f"Warmed JITs unexpectedly recompiled during run_generation: {recompiled}"
    )
    print(
        f"[PASS] 6. End-to-End Wave-8 Trainer (3 gens, Bc=64, 4 cohorts, League+Replay+1x/gen TV+2C Forks) | "
        f"warmup_compile 0/{len(warmed_names)} recompiles | "
        f"ep0_kl={m1['ep0_init_kl']:.2e}/{m2['ep0_init_kl']:.2e}/{m3['ep0_init_kl']:.2e} | "
        f"tv_steps={int(m1['tv_opt_steps'])}->{int(m2['tv_opt_steps'])}->{int(m3['tv_opt_steps'])}, nf=0"
    )


# Test 7: Offline TPU v6e StableHLO Audit (Exact Production 14m Shapes!)


def test_offline_tpu_v6e_stablehlo_audit() -> None:
    """Export production 14m Wave-8 JITs (`B_micro=2048, B_hero=432, B_opp=180, P=256`) to TPU v6e."""
    dev_tpu = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev_tpu
    )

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
    assert (trainer._b_hero, trainer._b_opp) == (432, 180)
    assert trainer._sweep_b_act == 1536
    assert trainer._use_unified_tv

    # Construct abstract ShapeDtypeStructs matching exact 14m production tensors
    ap = init_model_params(a_cfg, seed=1)
    qp = init_model_params(q_cfg, seed=2)
    a_opt = init_opt_state(ap, a_cfg)
    q_opt = init_opt_state(qp, q_cfg)
    mega = ro_ops["rollout_mega_6l"]
    a_sw = jax.eval_shape(lambda p: mega.pack_weights(p, a_cfg), ap)
    q_sw = jax.eval_shape(lambda p: mega.pack_weights(p, q_cfg), qp)

    def _tsds(tree: Any) -> Any:
        return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), tree)

    ap_s = _tsds(ap)
    qp_s = _tsds(qp)
    aopt_s = _tsds(a_opt)
    qopt_s = _tsds(q_opt)
    aro_s = {**ap_s, "_stacked_rollout_w": _tsds(a_sw)}
    qro_s = {**qp_s, "_stacked_rollout_w": _tsds(q_sw)}
    rk_s = jax.ShapeDtypeStruct((), jax.random.key(0).dtype)
    sf32 = jax.ShapeDtypeStruct((), jnp.float32)
    si32 = jax.ShapeDtypeStruct((), jnp.int32)
    sbool = jax.ShapeDtypeStruct((), jnp.bool_)

    def _s(shape: tuple[int, ...], dt: Any) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(shape, dt)

    n_grp_total, n_grp_mb, B_micro, Bc = 32, 16, 2048, 512
    B_hero, B_opp, P = 432, 180, 256

    pkts_all_s = PackedRolloutGroup(
        tok_pub_bf16=_s((n_grp_total, B_micro, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16),
        priv_extra_bf16=_s((n_grp_total, B_micro, 39, 16), jnp.bfloat16),
        events_u32=_s((n_grp_total, B_micro, 72), jnp.uint32),
        event_lens=_s((n_grp_total, B_micro), jnp.int32),
        desc_bk=_s((n_grp_total, B_micro, 32, 16), jnp.int8),
        legal_counts=_s((n_grp_total, B_micro), jnp.int32),
        b1_cd1_u8=_s((n_grp_total, B_micro, 4, 37), jnp.uint8),
        b2_wait_u32=_s((n_grp_total, B_micro, 3, 2), jnp.uint32),
        b2_danger_u32=_s((n_grp_total, B_micro, 3, 2), jnp.uint32),
        actor_seat=_s((n_grp_total, B_micro), jnp.int32),
    )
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
    part_s = PartitionedLeagueStep(
        maj_tok_pad128_u16=_s((B_hero, 39, 128), jnp.uint16),
        maj_events_u32=_s((B_hero, 72), jnp.uint32),
        maj_event_lens=_s((B_hero,), jnp.int32),
        maj_desc_bk=_s((B_hero, 32, 16), jnp.int8),
        maj_legal_counts=_s((B_hero,), jnp.int32),
        min_tok_pad128_u16=_s((B_opp, 39, 128), jnp.uint16),
        min_events_u32=_s((B_opp, 72), jnp.uint32),
        min_event_lens=_s((B_opp,), jnp.int32),
        min_desc_bk=_s((B_opp, 32, 16), jnp.int8),
        min_legal_counts=_s((B_opp,), jnp.int32),
        inv_slot=_s((Bc,), jnp.int32),
        use_minor_u8=_s((Bc,), jnp.uint8),
        priv_extra_u16=_s((Bc, 39, 16), jnp.uint16),
        b1_cd1_u8=_s((Bc, 4, 37), jnp.uint8),
        b2_wait_u32=_s((Bc, 3, 2), jnp.uint32),
        b2_danger_u32=_s((Bc, 3, 2), jnp.uint32),
        actor_seat=_s((Bc,), jnp.int32),
    )
    boot_s = tuple(
        BootRawPacket(
            tok_pub_pad128_u16=_s((Bc, 39, 128), jnp.uint16),
            priv_extra_u16=_s((Bc, 39, 16), jnp.uint16),
            events_u32=_s((Bc, 72), jnp.uint32),
            event_lens=_s((Bc,), jnp.int32),
            actor_seat=_s((Bc,), jnp.int32),
        )
        for _ in range(2)
    )
    outcomes_s = StepOutcome(
        term_done=_s((128, Bc), jnp.bool_),
        kyoku_done=_s((128, Bc), jnp.bool_),
        term_rank4=_s((128, Bc, 4), jnp.int32),
        ds4_pts=_s((128, Bc, 4), jnp.float32),
    )
    eval_part_fn = _get_dual_greedy_step_part_fn(a_cfg, Bc, B_hero, B_opp, ro_ops, "tpu")

    def _audit_mlir(name: str, mlir: str) -> dict[str, Any]:
        n_bytes = len(mlir)
        n_while = mlir.count("stablehlo.while")
        n_scatter = mlir.count('"stablehlo.scatter"')
        n_gather = mlir.count('"stablehlo.gather"')
        n_case = mlir.count("stablehlo.case")
        cc_lines = [
            ln for ln in mlir.splitlines() if "stablehlo.custom_call @tpu_custom_call" in ln
        ]
        n_tpu_cc = len(cc_lines)
        cc_blob = "\n".join(cc_lines)
        counts = {
            "bvt_s0_fwd": cc_blob.count("hydra_bvt_s0_fwd"),
            "bvt_s1_fwd": cc_blob.count("hydra_bvt_s1_fwd"),
            "bvt_s2_fwd": cc_blob.count("hydra_bvt_s2_fwd"),
            "bvt_s2_bwd": cc_blob.count("hydra_bvt_s2_bwd"),
            "bvt_s1_bwd": cc_blob.count("hydra_bvt_s1_bwd"),
            "bvt_s0_bwd": cc_blob.count("hydra_bvt_s0_bwd"),
            "rollout_s0": cc_blob.count("hydra_rollout_s0_2l"),
            "rollout_s1": cc_blob.count("hydra_rollout_s1_2l"),
            "rollout_s2": cc_blob.count("hydra_rollout_s2_2l"),
            "edit_all_k_fwd": cc_blob.count("edit_scorer_all_k_sb_vmem_fwd"),
            "edit_all_k_bwd": cc_blob.count("edit_scorer_all_k_sb_vmem_bwd"),
            "edit_chosen_sb_fwd": cc_blob.count("edit_scorer_chosen_sb_vmem_fwd"),
            "edit_chosen_sb_bwd": cc_blob.count("edit_scorer_chosen_sb_vmem_bwd"),
            "edit_chosen_vmem_fwd": cc_blob.count("edit_scorer_chosen_vmem_fwd"),
            "edit_chosen_vmem_bwd": cc_blob.count("edit_scorer_chosen_vmem_bwd"),
            "edit_chosen_fwd": (
                cc_blob.count("edit_scorer_chosen_sb_vmem_fwd")
                + cc_blob.count("edit_scorer_chosen_vmem_fwd")
            ),
            "edit_chosen_bwd": (
                cc_blob.count("edit_scorer_chosen_sb_vmem_bwd")
                + cc_blob.count("edit_scorer_chosen_vmem_bwd")
            ),
            "egru": sum(1 for ln in cc_lines if "event_gru" in ln or "egru" in ln),
        }
        assert "searchsorted" not in mlir, f"{name} contains searchsorted!"
        assert "edit_scorer_sc" not in mlir, f"{name} contains legacy edit_scorer_sc!"
        return {
            "name": name,
            "bytes": n_bytes,
            "tpu_cc": n_tpu_cc,
            "while": n_while,
            "scatter": n_scatter,
            "gather": n_gather,
            "case": n_case,
            "counts": counts,
        }

    # Export each production JIT inside the TPU v6 lite abstract mesh
    # Note: wrap functions that close over CPU `u4` inside a TPU-neutral lambda? Wait: `u4` is a 4-float constant!
    # We replace trainer.u4 temporarily or construct cleanly inside the abstract mesh so constants have no CPU sharding.
    results: list[dict[str, Any]] = []
    with jax.sharding.use_abstract_mesh(mesh):
        # Export critic_mb_step_fn
        e_crit = export.export(trainer._critic_mb_step, platforms=("tpu",))(
            qp_s,
            qopt_s,
            crit_slab_s,
            _s((n_grp_mb,), jnp.int32),
            sf32,
            tv_ring_s,
            si32,
            sbool,
            rk_s,
            si32,
            sf32,
            qp_s,
            sbool,
        )
        r_crit = _audit_mlir("critic_mb_step_fn", e_crit.mlir_module())
        # CRITICAL: EXACTLY 1 Pass-3.5 3x2L backbone_vert_train F+B call site (NOT 2, NOT 3!)
        assert r_crit["counts"]["bvt_s0_fwd"] == 1, f"critic bvt_s0_fwd={r_crit['counts']}"
        assert r_crit["counts"]["bvt_s1_fwd"] == 1, f"critic bvt_s1_fwd={r_crit['counts']}"
        assert r_crit["counts"]["bvt_s2_fwd"] == 1, f"critic bvt_s2_fwd={r_crit['counts']}"
        assert r_crit["counts"]["bvt_s2_bwd"] == 1, f"critic bvt_s2_bwd={r_crit['counts']}"
        assert r_crit["counts"]["bvt_s1_bwd"] == 1, f"critic bvt_s1_bwd={r_crit['counts']}"
        assert r_crit["counts"]["bvt_s0_bwd"] == 1, f"critic bvt_s0_bwd={r_crit['counts']}"
        assert (
            r_crit["counts"]["edit_chosen_sb_fwd"] == 1
            and r_crit["counts"]["edit_chosen_sb_bwd"] == 1
            and r_crit["counts"]["edit_chosen_fwd"] == 1
            and r_crit["counts"]["edit_chosen_bwd"] == 1
        )
        assert r_crit["scatter"] == 0, (
            f"Unexpected scatter in critic_mb_step_fn: {r_crit['scatter']}"
        )
        results.append(r_crit)

        # Export actor_mb_step_fn
        e_act = export.export(trainer._actor_mb_step, platforms=("tpu",))(
            ap_s,
            aopt_s,
            pkts_all_s,
            _s((n_grp_total, B_micro), jnp.int32),
            _s((n_grp_total, B_micro, 32), jnp.float32),
            _s((n_grp_total, B_micro, 32), jnp.float32),
            _s((n_grp_total, B_micro, 32), jnp.float32),
            _s((n_grp_total, B_micro), jnp.bool_),
            _s((n_grp_total, B_micro), jnp.float32),
            _s((n_grp_total, B_micro, 4, 4), jnp.float32),
            _s((n_grp_total, B_micro), jnp.float32),
            _s((n_grp_total, B_micro), jnp.float32),
            si32,
            sf32,
            sf32,
            sf32,
            sf32,
        )
        r_act = _audit_mlir("actor_mb_step_fn", e_act.mlir_module())
        assert (
            r_act["counts"]["bvt_s0_fwd"] == 1
            and r_act["counts"]["bvt_s2_fwd"] == 1
            and r_act["counts"]["bvt_s2_bwd"] == 1
            and r_act["counts"]["bvt_s0_bwd"] == 1
        )
        assert r_act["counts"]["edit_all_k_fwd"] == 1 and r_act["counts"]["edit_all_k_bwd"] == 1
        assert r_act["scatter"] == 0, f"Unexpected scatter in actor_mb_step_fn: {r_act['scatter']}"
        results.append(r_act)

        # Export sweep_and_gae_compact
        e_sw = export.export(trainer._sweep_and_gae_compact, platforms=("tpu",))(
            aro_s,
            qro_s,
            pkts_all_s,
            _s((n_grp_total, B_micro), jnp.int32),
            _s((n_grp_total, B_micro, 32), jnp.float32),
            _s((n_grp_total, B_micro), jnp.bool_),
            outcomes_s,
            boot_s,
            sbool,
        )
        r_sw = _audit_mlir("sweep_and_gae_compact", e_sw.mlir_module())
        # Exactly 3 Pass-3.5 3x2L rollout calls (actor_ema, privq_ema, boot — NOT 4!)
        assert (
            r_sw["counts"]["rollout_s0"] == 3
            and r_sw["counts"]["rollout_s1"] == 3
            and r_sw["counts"]["rollout_s2"] == 3
        ), f"Expected 3x 3x2L rollout in sweep, got {r_sw['counts']}"
        assert r_sw["counts"]["edit_all_k_fwd"] == 2
        results.append(r_sw)

        # Export rollout_step_league_part_compact
        e_ro = export.export(trainer._rollout_step_league_part_compact, platforms=("tpu",))(
            aro_s, aro_s, part_s, rk_s
        )
        r_ro = _audit_mlir("rollout_step_league_part", e_ro.mlir_module())
        assert r_ro["while"] == 0 and r_ro["scatter"] == 0 and r_ro["case"] == 0, (
            f"Bad rollout IR: {r_ro}"
        )
        assert (
            r_ro["counts"]["rollout_s0"] == 2
            and r_ro["counts"]["rollout_s1"] == 2
            and r_ro["counts"]["rollout_s2"] == 2
            and r_ro["counts"]["edit_all_k_fwd"] == 2
        )
        results.append(r_ro)

        # Export eval_tpu _dual_greedy_step_part
        e_ev = export.export(eval_part_fn, platforms=("tpu",))(
            aro_s,
            aro_s,
            part_s.maj_tok_pad128_u16,
            part_s.maj_events_u32,
            part_s.maj_event_lens,
            part_s.maj_desc_bk,
            part_s.maj_legal_counts,
            part_s.min_tok_pad128_u16,
            part_s.min_events_u32,
            part_s.min_event_lens,
            part_s.min_desc_bk,
            part_s.min_legal_counts,
            part_s.inv_slot,
            part_s.use_minor_u8,
        )
        r_ev = _audit_mlir("_dual_greedy_step_part", e_ev.mlir_module())
        assert r_ev["while"] == 0 and r_ev["scatter"] == 0 and r_ev["case"] == 0, (
            f"Bad eval IR: {r_ev}"
        )
        assert (
            r_ev["counts"]["rollout_s0"] == 2
            and r_ev["counts"]["rollout_s1"] == 2
            and r_ev["counts"]["rollout_s2"] == 2
            and r_ev["counts"]["edit_all_k_fwd"] == 2
        )
        results.append(r_ev)

        # Export fork_grad_fn + fork_actor_step
        fork_b_s = (
            _s((P, 39, 128), jnp.uint16),
            _s((P, 39, 16), jnp.uint16),
            _s((P, 72), jnp.uint32),
            _s((P,), jnp.int32),
            _s((P, 16), jnp.int8),
            _s((P, 16), jnp.int8),
            _s((P,), jnp.float32),
            _s((P,), jnp.bool_),
            _s((P,), jnp.bool_),
        )
        e_fg = export.export(trainer._fork_grad_fn, platforms=("tpu",))(qp_s, fork_b_s, sf32)
        r_fg = _audit_mlir("fork_grad_fn", e_fg.mlir_module())
        assert (
            r_fg["counts"]["bvt_s0_fwd"] == 1
            and r_fg["counts"]["bvt_s2_fwd"] == 1
            and r_fg["counts"]["edit_chosen_vmem_fwd"] == 2
            and r_fg["counts"]["edit_chosen_vmem_bwd"] == 2
            and r_fg["counts"]["edit_chosen_fwd"] == 2
            and r_fg["counts"]["edit_chosen_bwd"] == 2
        )
        assert r_fg["while"] == 0 and r_fg["scatter"] == 0
        results.append(r_fg)

        e_fa = export.export(trainer._fork_actor_step, platforms=("tpu",))(
            aro_s,
            _s((P, 39, 128), jnp.uint16),
            _s((P, 72), jnp.uint32),
            _s((P,), jnp.int32),
            _s((P, 32, 16), jnp.int8),
            _s((P,), jnp.int32),
        )
        r_fa = _audit_mlir("fork_actor_step", e_fa.mlir_module())
        assert r_fa["while"] == 0 and r_fa["scatter"] == 0 and r_fa["case"] == 0
        assert (
            r_fa["counts"]["rollout_s0"] == 1
            and r_fa["counts"]["rollout_s1"] == 1
            and r_fa["counts"]["rollout_s2"] == 1
            and r_fa["counts"]["edit_all_k_fwd"] == 1
        )
        results.append(r_fa)

    total_kb = sum(r["bytes"] for r in results) / 1024.0
    print("\n[PASS] 7. Offline TPU v6e StableHLO Audit (14m Production Shapes):")
    for r in results:
        c = r["counts"]
        print(
            f"  - {r['name']:26s} | {r['bytes'] / 1024.0:7.1f} KiB | tpu_cc={r['tpu_cc']:2d} | "
            f"while={r['while']} scatter={r['scatter']} gather={r['gather']:2d} case={r['case']} | "
            f"bvt={c['bvt_s0_fwd']}/{c['bvt_s2_bwd']} mega={c['rollout_s0']} "
            f"es_k={c['edit_all_k_fwd']}/{c['edit_all_k_bwd']} es_ch={c['edit_chosen_fwd']}/{c['edit_chosen_bwd']}"
        )
    print(
        f"  TOTAL StableHLO MLIR across all 7 production JITs: {total_kb / 1024.0:.2f} MiB (vs Wave-7 27.1 MiB!)"
    )


if __name__ == "__main__":
    test_dispatch_vmem_default_and_legacy_fallback()
    test_model_pad128_u16_and_desc_bk_parity()
    test_hoisted_actor_critic_and_unified_tv_parity()
    test_eval_h2h_host_partition_and_2cohort_parity()
    test_2cohort_vs_1cohort_crn_fork_parity()
    test_end_to_end_trainer_tier2_and_warmup_zero_recompile()
    test_offline_tpu_v6e_stablehlo_audit()
    print("\nALL WAVE-8 SLICE C PIPELINE & TPU V6E STABLEHLO TESTS PASSED!")
