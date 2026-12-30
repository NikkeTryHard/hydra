from __future__ import annotations

from ._h3_w7_common import (
    _sc_gather_rows_impl,
    _sc_scatter_add_rows_impl,
    edit_scorer_chosen,
    edit_scorer_chosen_forward,
    export,
    jax,
    jnp,
    np,
)
from ._wave7_gru_edit_k2_recurrence_and_gru_fp32 import (
    _make_edit_batch,
    _make_scorer_params,
    _max_abs,
)


def test_edit_scorer_chosen_and_sparsecore_mlir() -> None:
    rng = np.random.default_rng(901)
    B = 24
    enc_bf16 = jnp.asarray(
        rng.normal(0.0, 0.5, (B, 39, 384)).astype(np.float32), dtype=jnp.bfloat16
    )
    lcs = np.ones(B, dtype=np.int32)
    desc_tc, _, _, _ = _make_edit_batch(rng, B, lcs)
    ch_desc = desc_tc[:B]  # [B, 16]

    for is_priv, emit_reg in ((False, False), (True, True)):
        cfg, sc_params, sc_keys = _make_scorer_params(is_priv=is_priv, seed=41 if is_priv else 29)
        r_ch = edit_scorer_chosen_forward(
            sc_params, cfg, enc_bf16, ch_desc, emit_regret_head=emit_reg
        )
        c_ch = edit_scorer_chosen(sc_params, cfg, enc_bf16, ch_desc, emit_regret_head=emit_reg)
        c_ch_3d = edit_scorer_chosen(
            sc_params, cfg, enc_bf16, ch_desc[:, None, :], emit_regret_head=emit_reg
        )

        f_abs = max(_max_abs(a, b) for a, b in zip(r_ch, c_ch) if a is not None)
        assert f_abs < 1e-5, f"edit_scorer_chosen priv={is_priv} fwd_abs={f_abs}"
        assert c_ch_3d[0].shape == (B, 1) and _max_abs(c_ch[0], c_ch_3d[0][:, 0]) == 0.0

        def _loss_ch(fn, p, e, _cfg=cfg, _emit_reg=emit_reg):
            a, q, rg = fn(p, _cfg, e, ch_desc, emit_regret_head=_emit_reg)
            s = jnp.mean(a * jnp.sin(jnp.arange(B, dtype=jnp.float32)))
            if q is not None:
                s = s + jnp.mean(q * jnp.cos(jnp.arange(B * 4, dtype=jnp.float32).reshape(B, 4)))
            if rg is not None:
                s = s + 0.3 * jnp.mean(rg)
            return s

        gr = jax.grad(
            lambda p, e, _loss=_loss_ch: _loss(edit_scorer_chosen_forward, p, e), argnums=(0, 1)
        )(sc_params, enc_bf16)
        gc = jax.grad(lambda p, e, _loss=_loss_ch: _loss(edit_scorer_chosen, p, e), argnums=(0, 1))(
            sc_params, enc_bf16
        )
        gp = max(_max_abs(gr[0][k], gc[0][k]) for k in sc_keys)
        ge = _max_abs(gr[1], gc[1])
        assert gp < 2e-3 and ge < 1e-3, f"edit_scorer_chosen priv={is_priv} gp={gp}, ge={ge}"
        print(
            f"[PASS] edit_scorer_chosen priv={is_priv} (fwd_abs={f_abs:.2e}, gp={gp:.2e}, ge={ge:.2e})"
        )

    # Verify offline TPU v6e SparseCore MLIR lowering for both gather and atomic scatter-add!
    from jax._src import mesh as jax_mesh

    dev = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev
    )
    with jax.sharding.use_abstract_mesh(mesh):
        eg = export.export(
            jax.jit(lambda t, i, m: _sc_gather_rows_impl(t, i, m, num_cores=2, num_subcores=16)),
            platforms=("tpu",),
        )(
            jax.ShapeDtypeStruct((2048 * 34, 384), jnp.bfloat16),
            jax.ShapeDtypeStruct((32768,), jnp.int32),
            jax.ShapeDtypeStruct((32768,), jnp.bool_),
        )
        es = export.export(
            jax.jit(
                lambda d, i, m: _sc_scatter_add_rows_impl(
                    d, i, m, 2048 * 34, num_cores=2, num_subcores=16
                )
            ),
            platforms=("tpu",),
        )(
            jax.ShapeDtypeStruct((32768, 384), jnp.float32),
            jax.ShapeDtypeStruct((32768,), jnp.int32),
            jax.ShapeDtypeStruct((32768,), jnp.bool_),
        )
    assert len(eg.mlir_module()) > 1000 and len(es.mlir_module()) > 1000
    print(
        f"[PASS] TPU v6e SparseCore MLIR lowering "
        f"(gather={len(eg.mlir_module())}B, atomic_scatter_add={len(es.mlir_module())}B)"
    )
