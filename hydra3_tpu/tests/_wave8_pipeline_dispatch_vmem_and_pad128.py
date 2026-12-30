from __future__ import annotations

from ._h3_w8p_common import (
    _TABLES_DIR,
    V72ModelConfig,
    _f32,
    forward_model,
    init_model_params,
    jax,
    jnp,
    lax,
    make_kernel_ops,
    mext,
    os,
    payoff_vector,
)


def _max_abs(a: jax.Array, b: jax.Array) -> float:
    return float(jnp.max(jnp.abs(_f32(a) - _f32(b))))


def _rel(a: jax.Array, b: jax.Array) -> float:
    af, bf = _f32(a), _f32(b)
    return float(jnp.linalg.norm(af - bf) / jnp.maximum(jnp.linalg.norm(af), 1.0e-8))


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
