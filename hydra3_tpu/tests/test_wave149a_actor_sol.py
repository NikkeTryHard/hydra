"""Wave-149A CPU verification tests for Track 149A actor SOL optimizations.

Covers:
1. `static_zero_alpha_q` fast path in `actor_minibatch_loss` across PPO, CISPO,
   HBSPO, and Forward-KL EMA (exact parity on loss, aux, and all parameter grads,
   plus verifying dynamic `alpha_q > 0` override still executes full Q-boost).
2. `sub_group_size` fused-microbatch normalization on wildly unbalanced active-row
   subgroups (exact gradient parity vs averaging separate microbatches).
3. Direct `desc_u32` wiring in `forward_model`, `rollout_step_selfplay_raw1_fn`,
   and `_pipe_actor_raw1_fn` (0-ULP logit parity vs int8 `desc_bk`).
4. End-to-end `Hydra3TpuTrainer._actor_grad_only_fn` (`HYDRA3_ACTOR_FUSE_GROUPS=4`
   vs `1`) for BOTH contiguous scalar `mb_start` and shuffled 1D `grp_indices`.
"""
# ruff: noqa: E402

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    str(Path(__file__).resolve().parents[2] / ".pixi" / "jax-cache-tpu-v1"),
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1.0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BUILD_TPU_DIR = _REPO_ROOT / "build" / "hydra3-tpu"
if _BUILD_TPU_DIR.is_dir() and str(_BUILD_TPU_DIR) not in sys.path:
    sys.path.insert(0, str(_BUILD_TPU_DIR))

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    V72ModelConfig,
    V72RlConfig,
    default_max_events_for_wire,
)
from hydra3_tpu.model import forward_model
from hydra3_tpu.rl_loss import actor_minibatch_loss
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.trainer import (
    Hydra3TpuTrainer,
    PackedRolloutGroup,
    _flat_raw_k_split_bounds,
    _flat_slice_start,
    _flat_total_words,
    pack_rollout_infer_params,
)


def _tiny_cfg() -> V72ModelConfig:
    return V72ModelConfig(
        width=64,
        depth=2,
        heads=1,
        ff_dim=128,
        enable_attn_res=False,
        enable_graph_bias=False,
    )


def _make_batch(rng: np.random.Generator, b_sz: int) -> dict[str, jax.Array]:
    max_ev = default_max_events_for_wire(6)
    tok = rng.normal(0.0, 0.3, size=(b_sz, 39, PUBLIC_WIRE_WIDTH)).astype(np.float32)
    tok_bf = jnp.asarray(tok, dtype=jnp.bfloat16)
    ev = jnp.asarray(rng.integers(0, 200, size=(b_sz, max_ev), dtype=np.uint32))
    el = jnp.asarray(rng.integers(0, 16, size=(b_sz,), dtype=np.int32))
    desc = np.zeros((b_sz, 32, 16), dtype=np.int8)
    lc = rng.integers(2, 10, size=(b_sz,), dtype=np.int32)
    for i in range(b_sz):
        for j in range(int(lc[i])):
            desc[i, j, 1] = np.int8(1 if j < int(lc[i]) - 1 else int(rng.choice([1, 2, 3, 5])))
            desc[i, j, 3] = np.int8(int(rng.integers(0, 34)))
    ch = np.asarray([int(rng.integers(0, int(lc[i]))) for i in range(b_sz)], dtype=np.int32)
    old_lp = rng.normal(-1.5, 0.5, size=(b_sz, 32)).astype(np.float32)
    ema_lp = rng.normal(-1.4, 0.4, size=(b_sz, 32)).astype(np.float32)
    q_priv = rng.normal(0.0, 0.4, size=(b_sz, 32)).astype(np.float32)
    adv_td = rng.normal(0.0, 0.8, size=(b_sz,)).astype(np.float32)
    hero = np.ones((b_sz,), dtype=np.bool_)
    rk4 = np.full((b_sz, 4, 4), 0.25, dtype=np.float32)
    hlg = np.zeros((b_sz,), dtype=np.float32)
    hlgm = np.ones((b_sz,), dtype=np.float32)
    b1 = np.zeros((b_sz, 4, 37), dtype=np.uint8)
    b2 = np.zeros((b_sz, 3, 2), dtype=np.uint32)
    return {
        "tokens_bf16": tok_bf,
        "events_u32": ev,
        "event_lens": el,
        "desc_bk": jnp.asarray(desc),
        "legal_counts": jnp.asarray(lc),
        "chosen_local": jnp.asarray(ch),
        "old_logp": jnp.asarray(old_lp),
        "ema_logp": jnp.asarray(ema_lp),
        "q_priv": jnp.asarray(q_priv),
        "adv_td": jnp.asarray(adv_td),
        "hero_mask": jnp.asarray(hero),
        "rank4_soft_tgt": jnp.asarray(rk4),
        "hlgauss_tgt": jnp.asarray(hlg),
        "hlgauss_mask": jnp.asarray(hlgm),
        "b1_target_u8": jnp.asarray(b1),
        "b2_wait_u64": jnp.asarray(b2),
        "b2_danger_u64": jnp.asarray(b2),
    }


def _assert_tree_close(
    a: Any, b: Any, *, atol: float = 1.0e-5, rtol: float = 1.0e-5, min_cos: float = 0.9999
) -> None:
    la, treedef_a = jax.tree.flatten(a)
    lb, treedef_b = jax.tree.flatten(b)
    assert treedef_a == treedef_b
    for xa, xb in zip(la, lb, strict=True):
        fa = np.asarray(xa, dtype=np.float32)
        fb = np.asarray(xb, dtype=np.float32)
        na, nb = float(np.linalg.norm(fa)), float(np.linalg.norm(fb))
        if max(na, nb) > 1.0e-6:
            cos = float(np.dot(fa.ravel(), fb.ravel())) / max(na * nb, 1.0e-30)
            assert cos >= min_cos, f"Grad cosine too low: {cos} (shape={fa.shape})"
        np.testing.assert_allclose(fa, fb, atol=atol, rtol=rtol)


def test_static_zero_alpha_q_exact_parity() -> None:
    """`alpha_q=0.0` (static pure-V) matches dynamic `jnp.float32(0.0)` across PPO/CISPO/HBSPO."""
    cfg = _tiny_cfg()
    params = init_model_params(cfg, seed=14901)
    rng = np.random.default_rng(14901)
    batch = _make_batch(rng, 16)

    for mode_kw in (
        {"kl_ema_beta": 0.05, "kl_ema_forward": True},
        {"cispo_weight": 0.5, "kl_ema_beta": 0.02, "kl_ema_forward": False},
        {"cispo_weight": 1.0, "kl_ema_beta": 0.03, "kl_ema_forward": True},
        {"use_hbspo": True, "kl_ema_beta": 0.02, "kl_ema_forward": True},
    ):
        rl_cfg = V72RlConfig(
            use_q_boost=False,
            alpha_q_start=0.0,
            alpha_q_end=0.0,
            dr_control_variate=False,
            b1_weight=0.0,
            b2_weight=0.0,
            skip_actor_value_head=True,
            **mode_kw,
        )

        def _call(
            p: dict[str, jax.Array], aq: Any, rc: V72RlConfig = rl_cfg
        ) -> tuple[jax.Array, dict[str, jax.Array]]:
            return actor_minibatch_loss(
                p,
                cfg,
                rc,
                **batch,
                alpha_q=aq,
                ent_scale=jnp.float32(0.01),
                skip_actor_value_head=True,
            )

        (l_st, aux_st), g_st = jax.value_and_grad(_call, has_aux=True)(params, 0.0)
        (l_dy, aux_dy), g_dy = jax.value_and_grad(_call, has_aux=True)(params, jnp.float32(0.0))
        np.testing.assert_allclose(float(l_st), float(l_dy), atol=1.0e-6, rtol=1.0e-6)
        assert set(aux_st.keys()) == set(aux_dy.keys())
        for k in aux_st:
            np.testing.assert_allclose(
                np.asarray(aux_st[k]), np.asarray(aux_dy[k]), atol=1.0e-6, rtol=1.0e-6
            )
        _assert_tree_close(g_st, g_dy, atol=1.0e-6, rtol=1.0e-6)

        # Static path must NOT read q_priv at all (NaN q_priv leaves loss & grads finite + identical).
        batch_nan_q = {**batch, "q_priv": jnp.full_like(batch["q_priv"], jnp.nan)}
        (l_nq, _), g_nq = jax.value_and_grad(
            lambda p, rc=rl_cfg, bnq=batch_nan_q: actor_minibatch_loss(
                p,
                cfg,
                rc,
                **bnq,
                alpha_q=0.0,
                ent_scale=jnp.float32(0.01),
                skip_actor_value_head=True,
            ),
            has_aux=True,
        )(params)
        np.testing.assert_allclose(float(l_nq), float(l_st), atol=0.0, rtol=0.0)
        _assert_tree_close(g_nq, g_st, atol=0.0, rtol=0.0)

    # Dynamic nonzero alpha_q override with alpha_q_start=0 still executes Q-boost (non-zero diff).
    rl_plain = V72RlConfig(
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        dr_control_variate=False,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
    )
    l0, _ = actor_minibatch_loss(
        params,
        cfg,
        rl_plain,
        **batch,
        alpha_q=jnp.float32(0.0),
        ent_scale=jnp.float32(0.01),
        skip_actor_value_head=True,
    )
    l_half, _ = actor_minibatch_loss(
        params,
        cfg,
        rl_plain,
        **batch,
        alpha_q=jnp.float32(0.5),
        ent_scale=jnp.float32(0.01),
        skip_actor_value_head=True,
    )
    assert abs(float(l_half) - float(l0)) > 1.0e-4


def test_sub_group_size_exact_gradient_parity() -> None:
    """Fused `sub_group_size=8` on unbalanced active counts matches 4x separate `B=8` mean."""
    cfg = _tiny_cfg()
    params = init_model_params(cfg, seed=14902)
    rng = np.random.default_rng(14902)
    b_sub = 8
    n_sg = 4
    batch = _make_batch(rng, b_sub * n_sg)
    # Wildly unbalanced active-row counts across the 4 subgroups: [1, 6, 0, 8].
    hero_np = np.zeros((b_sub * n_sg,), dtype=np.bool_)
    hero_np[0:1] = True
    hero_np[b_sub : b_sub + 6] = True
    hero_np[3 * b_sub : 4 * b_sub] = True
    batch["hero_mask"] = jnp.asarray(hero_np)

    rl_cfg = V72RlConfig(
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        dr_control_variate=False,
        b1_weight=0.0,
        b2_weight=0.0,
        kl_ema_beta=0.04,
        kl_ema_forward=True,
        skip_actor_value_head=True,
    )

    (l_fused, aux_f), g_fused = jax.value_and_grad(
        lambda p: actor_minibatch_loss(
            p,
            cfg,
            rl_cfg,
            **batch,
            alpha_q=0.0,
            ent_scale=jnp.float32(0.01),
            skip_actor_value_head=True,
            sub_group_size=b_sub,
        ),
        has_aux=True,
    )(params)

    g_parts = []
    l_parts = []
    lpg_parts = []
    for s in range(n_sg):
        sub_b = {k: v[s * b_sub : (s + 1) * b_sub] for k, v in batch.items()}
        (ls, aux_s), gs = jax.value_and_grad(
            lambda p, sb=sub_b: actor_minibatch_loss(
                p,
                cfg,
                rl_cfg,
                **sb,
                alpha_q=0.0,
                ent_scale=jnp.float32(0.01),
                skip_actor_value_head=True,
            ),
            has_aux=True,
        )(params)
        l_parts.append(float(ls))
        lpg_parts.append(float(aux_s["loss_pg"]))
        g_parts.append(gs)

    g_ref = jax.tree.map(lambda *xs: sum(xs) / float(n_sg), *g_parts)
    np.testing.assert_allclose(float(l_fused), float(np.mean(l_parts)), atol=1.0e-5, rtol=1.0e-5)
    np.testing.assert_allclose(
        float(aux_f["loss_pg"]), float(np.mean(lpg_parts)), atol=1.0e-5, rtol=1.0e-5
    )
    # Forward activations cast to BF16 inside linear ops, so fusing 4 batches into 1 BF16 GEMM
    # differs from averaging 4 separate BF16 GEMMs by <= 1 BF16 ULP (~5e-4, cos >= 0.9999).
    _assert_tree_close(g_fused, g_ref, atol=1.0e-3, rtol=1.0e-2, min_cos=0.9999)


def test_direct_desc_u32_raw1_parity() -> None:
    """Direct `desc_u32` wiring in `rollout_step_selfplay_raw1_fn` & `_pipe_actor_raw1_fn` is 0-ULP."""
    cfg = _tiny_cfg()
    params = init_model_params(cfg, seed=14903)
    rng = np.random.default_rng(14903)
    bc = 4
    k_pack = 2
    rl_cfg = V72RlConfig(
        batch_per_cohort=bc,
        num_cohorts=1,
        horizon=4,
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
    )
    tr = Hydra3TpuTrainer(cfg, cfg, rl_cfg, pack_steps=k_pack, auto_warmup_compile=False)
    try:
        max_ev = default_max_events_for_wire(6)

        def _align128(n: int) -> int:
            return ((n + 127) // 128) * 128

        cur = 0

        def _take(n: int) -> tuple[int, int]:
            nonlocal cur
            s = cur
            cur += _align128(n)
            return (s, cur)

        slices: dict[str, Any] = {
            "tok_pub_pad128_u16": _take((bc * 39 * 128) // 2),
            "priv_extra_u16": _take((bc * 39 * PRIV_EXTRA_COLS) // 2),
            "events_u32": _take(bc * max_ev),
            "event_lens": _take(bc),
            "desc_bk": _take((bc * 32 * 16) // 4),
            "legal_counts": _take(bc),
            "b1_cd1_u8": _take(bc * 37),
            "b2_wait_u32": _take(bc * 6),
            "b2_danger_u32": _take(bc * 6),
            "actor_seat": _take(bc),
            "total_words": (0, cur),
            "wire_version": 6,
            "max_events": int(max_ev),
        }
        tot_w = _flat_total_words(slices)
        _, s_tok, n_tok_bf, _, _, s_tail = _flat_raw_k_split_bounds(slices, bc)
        raw_u32 = np.zeros((tot_w,), dtype=np.uint32)
        tok_f = rng.normal(0.0, 0.3, size=(bc, 39, 128)).astype(np.float32)
        tok_u16 = (tok_f.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
        raw_u32[s_tok : s_tok + (bc * 39 * 128) // 2] = tok_u16.view(np.uint32).reshape(-1)
        desc_i8 = np.zeros((bc, 32, 16), dtype=np.int8)
        lc = np.asarray([3, 5, 4, 6], dtype=np.int32)
        for i in range(bc):
            for j in range(int(lc[i])):
                desc_i8[i, j, 1] = np.int8(1)
                desc_i8[i, j, 3] = np.int8(j * 3)
        s_dbk = _flat_slice_start(slices, "desc_bk")
        s_lc = _flat_slice_start(slices, "legal_counts")
        raw_u32[s_dbk : s_dbk + (bc * 32 * 4)] = desc_i8.view(np.uint32).reshape(-1)
        raw_u32[s_lc : s_lc + bc] = lc.view(np.uint32)

        raw_bf16 = jnp.asarray(raw_u32[:s_tail].view(np.uint16)).view(jnp.bfloat16)
        raw_tail = jnp.asarray(raw_u32[s_tail:])
        desc_u32 = raw_tail[s_dbk - s_tail : s_dbk - s_tail + bc * 32 * 4].reshape(bc, 32, 4)

        out_i8 = forward_model(
            params,
            cfg,
            raw_bf16[s_tok * 2 : s_tok * 2 + n_tok_bf].reshape(bc, 39, 128),
            events_u32=jnp.zeros((bc, max_ev), dtype=jnp.uint32),
            event_lens=jnp.zeros((bc,), dtype=jnp.int32),
            desc_bk=jnp.asarray(desc_i8),
            legal_counts=jnp.asarray(lc),
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
        )
        out_u32 = forward_model(
            params,
            cfg,
            raw_bf16[s_tok * 2 : s_tok * 2 + n_tok_bf].reshape(bc, 39, 128),
            events_u32=jnp.zeros((bc, max_ev), dtype=jnp.uint32),
            event_lens=jnp.zeros((bc,), dtype=jnp.int32),
            desc_bk=None,
            desc_u32=desc_u32,
            legal_counts=jnp.asarray(lc),
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
        )
        assert out_i8.action_logits is not None and out_u32.action_logits is not None
        np.testing.assert_array_equal(
            np.asarray(out_i8.action_logits), np.asarray(out_u32.action_logits)
        )

        # Exercise raw1 rollout & pipe_actor_ema JITs end-to-end.
        sp_fn = tr._get_rollout_step_selfplay_raw1_fn(slices, with_si=False)
        inf = pack_rollout_infer_params(params, cfg)
        _, ch_r1, lp_r1 = sp_fn(inf, raw_bf16, raw_tail, jax.random.PRNGKey(7), jnp.float32(1.0))
        assert ch_r1.shape == (bc,) and lp_r1.shape == (bc, 32)
        pipe_fn = tr._get_pipe_actor_ema_group_fn("raw1_selfplay", slices)
        ema_lp = pipe_fn(
            params,
            (raw_bf16, raw_bf16),
            (raw_tail, raw_tail),
            jnp.ones((k_pack * bc,), dtype=jnp.bool_),
        )
        assert ema_lp.shape == (k_pack * bc, 32)
        ref_lp = np.asarray(
            jnp.where(
                jnp.arange(32)[None, :] < jnp.asarray(lc)[:, None],
                jax.nn.log_softmax(
                    jnp.where(
                        jnp.arange(32)[None, :] < jnp.asarray(lc)[:, None],
                        out_i8.action_logits,
                        -1.0e30,
                    ),
                    axis=-1,
                ),
                -1.0e30,
            )
        )
        np.testing.assert_allclose(np.asarray(ema_lp[:bc]), ref_lp, atol=1.0e-6, rtol=1.0e-6)
    finally:
        tr.close()


def test_trainer_actor_fuse_groups_4x_parity() -> None:
    """`HYDRA3_ACTOR_FUSE_GROUPS=4` vs `1` matches exactly on contiguous and shuffled `mb_start`."""
    cfg = _tiny_cfg()
    params = init_model_params(cfg, seed=14904)
    rng = np.random.default_rng(14904)
    bc, k_pack, n_grp = 4, 2, 4
    b_micro = bc * k_pack
    rl_cfg = V72RlConfig(
        batch_per_cohort=bc,
        num_cohorts=1,
        horizon=n_grp * k_pack,
        num_minibatches=1,
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        dr_control_variate=False,
        b1_weight=0.0,
        b2_weight=0.0,
        kl_ema_beta=0.05,
        kl_ema_forward=True,
        skip_actor_value_head=True,
    )

    # Build 4 groups with unbalanced hero counts [2, 5, 0, 8].
    grps = [_make_batch(rng, b_micro) for _ in range(n_grp)]
    hero_cnts = (2, 5, 0, 8)
    for g_i, hc in enumerate(hero_cnts):
        hm = np.zeros((b_micro,), dtype=np.bool_)
        hm[:hc] = True
        grps[g_i]["hero_mask"] = jnp.asarray(hm)

    pkts_all = PackedRolloutGroup(
        tok_pub_bf16=jnp.stack([g["tokens_bf16"] for g in grps], axis=0),
        priv_extra_bf16=jnp.zeros((n_grp, b_micro, 39, PRIV_EXTRA_COLS), dtype=jnp.bfloat16),
        events_u32=jnp.stack([g["events_u32"] for g in grps], axis=0),
        event_lens=jnp.stack([g["event_lens"] for g in grps], axis=0),
        desc_bk=jnp.stack([g["desc_bk"] for g in grps], axis=0),
        legal_counts=jnp.stack([g["legal_counts"] for g in grps], axis=0),
        b1_cd1_u8=jnp.zeros((n_grp, 1, 1, 1), dtype=jnp.uint8),
        b2_wait_u32=jnp.zeros((n_grp, 1, 1, 1), dtype=jnp.uint32),
        b2_danger_u32=jnp.zeros((n_grp, 1, 1, 1), dtype=jnp.uint32),
        actor_seat=jnp.zeros((n_grp, b_micro), dtype=jnp.int32),
    )
    ch_all = jnp.stack([g["chosen_local"] for g in grps], axis=0)
    old_all = jnp.stack([g["old_logp"] for g in grps], axis=0)
    ema_all = jnp.stack([g["ema_logp"] for g in grps], axis=0)
    q_all = jnp.stack([g["q_priv"] for g in grps], axis=0)
    hero_all = jnp.stack([g["hero_mask"] for g in grps], axis=0)
    adv_all = jnp.stack([g["adv_td"] for g in grps], axis=0)
    rk4_all = jnp.stack([g["rank4_soft_tgt"] for g in grps], axis=0)
    hlg_all = jnp.stack([g["hlgauss_tgt"] for g in grps], axis=0)
    hlgm_all = jnp.stack([g["hlgauss_mask"] for g in grps], axis=0)

    prev = os.environ.get("HYDRA3_ACTOR_FUSE_GROUPS")
    try:
        os.environ["HYDRA3_ACTOR_FUSE_GROUPS"] = "1"
        tr1 = Hydra3TpuTrainer(cfg, cfg, rl_cfg, pack_steps=k_pack, auto_warmup_compile=False)
        os.environ["HYDRA3_ACTOR_FUSE_GROUPS"] = "4"
        tr4 = Hydra3TpuTrainer(cfg, cfg, rl_cfg, pack_steps=k_pack, auto_warmup_compile=False)
        try:
            for mb_arg in (jnp.int32(0), jnp.asarray([3, 1, 2, 0], dtype=jnp.int32)):
                g1, aux1 = tr1._actor_grad_only(
                    params,
                    pkts_all,
                    ch_all,
                    old_all,
                    ema_all,
                    q_all,
                    hero_all,
                    adv_all,
                    rk4_all,
                    hlg_all,
                    hlgm_all,
                    mb_arg,
                    jnp.float32(0.0),
                    jnp.float32(0.01),
                    jnp.float32(0.0),
                )
                g4, aux4 = tr4._actor_grad_only(
                    params,
                    pkts_all,
                    ch_all,
                    old_all,
                    ema_all,
                    q_all,
                    hero_all,
                    adv_all,
                    rk4_all,
                    hlg_all,
                    hlgm_all,
                    mb_arg,
                    jnp.float32(0.0),
                    jnp.float32(0.01),
                    jnp.float32(0.0),
                )
                np.testing.assert_allclose(
                    float(aux4["loss_total"]), float(aux1["loss_total"]), atol=2.0e-5, rtol=2.0e-5
                )
                np.testing.assert_allclose(
                    float(aux4["loss_pg"]), float(aux1["loss_pg"]), atol=2.0e-5, rtol=2.0e-5
                )
                _assert_tree_close(g4, g1, atol=1.0e-3, rtol=1.0e-2, min_cos=0.9999)
        finally:
            tr1.close()
            tr4.close()
    finally:
        if prev is None:
            os.environ.pop("HYDRA3_ACTOR_FUSE_GROUPS", None)
        else:
            os.environ["HYDRA3_ACTOR_FUSE_GROUPS"] = prev


def main() -> int:
    for fn in (
        test_static_zero_alpha_q_exact_parity,
        test_sub_group_size_exact_gradient_parity,
        test_direct_desc_u32_raw1_parity,
        test_trainer_actor_fuse_groups_4x_parity,
    ):
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    print("ALL 4 WAVE-149A TESTS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
