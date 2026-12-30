"""TPU v6e backbone Pallas kernels: mini_ops."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from hydra3_tpu.config import V72ModelConfig
from hydra3_tpu.kernels.attn_s39_packed import unpack_games_3_3d

from .mini_bwd_dual512 import _stage_bwd_dual512_noar_pallas
from .mini_bwd_stage import _stage_bwd_2l_noar_pallas
from .mini_common import (
    StackedMiniNoArBackboneWeights,
    _allow_dual_512,
    _effective_dual512_stage_depths,
    _pack_games_3_typed,
    _resolve_dual512_bwd_plan,
    _resolve_tiling,
    _supports_dual512_bwd_shape,
    pack_mini_backbone_train_weights,
    unpack_mini_backbone_train_grads,
)
from .mini_fwd_dispatch import _make_mini_run_fwd_stages


def make_backbone_mini_noar_op(
    edge_type_39: np.ndarray,
    *,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
    dual512_bwd: bool | None = None,
    fwd_stage_depth: int | None = None,
    bwd_stage_depth: int | None = None,
    fwd_dual1024: bool | None = None,
):
    """Build dedicated `D in (4, 6), enable_attn_res=False` vertical VMEM training operator."""
    et_arr = np.asarray(edge_type_39, dtype=np.int32)
    use_dual_bwd_cfg, fwd_sd_cfg, bwd_sd_cfg = _resolve_dual512_bwd_plan(
        dual512_bwd, fwd_stage_depth, bwd_stage_depth
    )

    _run_fwd_stages = _make_mini_run_fwd_stages(
        use_dual_bwd_cfg,
        fwd_sd_cfg,
        bwd_sd_cfg,
        fwd_dual1024,
        interpret,
        lp_scheduler,
    )

    @partial(jax.custom_vjp, nondiff_argnums=(15, 16, 17, 18))
    def _vert_noar_op(
        r0_sb: jax.Array,  # [n_sb, 128, W] bf16 (n_sb EVEN)
        wqgkv_all,
        wqgkv_t_all,
        wo_all,
        wo_t_all,
        wgu_all,
        wgu_t_all,
        wdn_all,
        wdn_t_all,
        gpa_t_all,
        gqt_all,
        gkt_all,
        gpf_t_all,
        gfin_t,
        bht_all,
        depth: int,
        H: int,
        F: int,
        eps: float,
    ) -> jax.Array:
        enc_sb, _, _ = _run_fwd_stages(
            r0_sb,
            wqgkv_all.astype(jnp.bfloat16),
            wo_all.astype(jnp.bfloat16),
            wgu_all.astype(jnp.bfloat16),
            wdn_all.astype(jnp.bfloat16),
            gpa_t_all.astype(jnp.bfloat16),
            gqt_all.astype(jnp.bfloat16),
            gkt_all.astype(jnp.bfloat16),
            gpf_t_all.astype(jnp.bfloat16),
            gfin_t.astype(jnp.bfloat16),
            bht_all.astype(jnp.float32),
            depth,
            H,
            F,
            eps,
        )
        return enc_sb

    def _fwd(
        r0_sb,
        wqgkv_all,
        wqgkv_t_all,
        wo_all,
        wo_t_all,
        wgu_all,
        wgu_t_all,
        wdn_all,
        wdn_t_all,
        gpa_t_all,
        gqt_all,
        gkt_all,
        gpf_t_all,
        gfin_t,
        bht_all,
        depth,
        H,
        F,
        eps,
    ):
        wq = wqgkv_all.astype(jnp.bfloat16)
        wq_t = wqgkv_t_all.astype(jnp.bfloat16)
        wo = wo_all.astype(jnp.bfloat16)
        wo_t = wo_t_all.astype(jnp.bfloat16)
        wg = wgu_all.astype(jnp.bfloat16)
        wg_t = wgu_t_all.astype(jnp.bfloat16)
        wd = wdn_all.astype(jnp.bfloat16)
        wd_t = wdn_t_all.astype(jnp.bfloat16)
        gpa_t = gpa_t_all.astype(jnp.bfloat16)
        gq_t = gqt_all.astype(jnp.bfloat16)
        gk_t = gkt_all.astype(jnp.bfloat16)
        gpf_t = gpf_t_all.astype(jnp.bfloat16)
        gfin_bf = gfin_t.astype(jnp.bfloat16)
        bht = bht_all.astype(jnp.float32)

        enc_sb, saved_acts, saved_lses = _run_fwd_stages(
            r0_sb, wq, wo, wg, wd, gpa_t, gq_t, gk_t, gpf_t, gfin_bf, bht, depth, H, F, eps
        )
        all_inputs = (
            r0_sb,
            wqgkv_all,
            wqgkv_t_all,
            wo_all,
            wo_t_all,
            wgu_all,
            wgu_t_all,
            wdn_all,
            wdn_t_all,
            gpa_t_all,
            gqt_all,
            gkt_all,
            gpf_t_all,
            gfin_t,
            bht_all,
        )
        dt_carriers = tuple(jnp.empty((0,), dtype=a.dtype) for a in all_inputs)
        res = (
            saved_acts,
            saved_lses,
            wq,
            wq_t,
            wo_t,
            wg,
            wg_t,
            wd_t,
            gpa_t,
            gq_t,
            gk_t,
            gpf_t,
            gfin_bf,
            bht,
            dt_carriers,
        )
        return enc_sb, res

    def _bwd(depth, H, F, eps, res, d_enc_sb):
        (
            saved_acts,
            saved_lses,
            wq,
            wq_t,
            wo_t,
            wg,
            wg_t,
            wd_t,
            gpa_t,
            gq_t,
            gk_t,
            gpf_t,
            gfin_bf,
            bht,
            dt_carriers,
        ) = res
        n_sb_orig, sb_len, W = d_enc_sb.shape
        assert sb_len == 128 and n_sb_orig % 2 == 0
        dual, sb_c, sb_per_tile, pad_sb, n_sb_pad = _resolve_tiling(n_sb_orig, W)
        m_c = sb_c * 128
        m_tile = sb_per_tile * 128
        n_tiles_fwd = n_sb_pad // sb_per_tile
        n_coh = 2 if dual else 1

        d_enc_bf = d_enc_sb if d_enc_sb.dtype == jnp.bfloat16 else d_enc_sb.astype(jnp.bfloat16)
        if pad_sb > 0:
            d_enc_bf = jnp.pad(
                d_enc_bf, ((0, pad_sb), (0, 0), (0, 0)), constant_values=jnp.bfloat16(0.0)
            )

        dw_by_stage: dict[int, tuple[jax.Array, ...]] = {}
        dgfin_t: jax.Array | None = None
        dh0_tiled: jax.Array | None = None

        use_dual_bwd = use_dual_bwd_cfg and _supports_dual512_bwd_shape(depth, W, F, H, dual)
        if use_dual_bwd:
            eff_fwd_sd, bwd_sd = _effective_dual512_stage_depths(W, F, H, fwd_sd_cfg, bwd_sd_cfg)
            n_stages = depth // bwd_sd
            act_layout = (
                "packed_all"
                if eff_fwd_sd == 6
                else ("packed_stage" if eff_fwd_sd == 3 else "unpacked")
            )
            d_enc_tiled = d_enc_bf.reshape(n_tiles_fwd, m_tile, W)
            dh_carry_pair: tuple[jax.Array, jax.Array] | None = None

            for stg_idx in range(n_stages - 1, -1, -1):
                is_last = stg_idx == n_stages - 1
                if act_layout == "packed_all":
                    coh_acts_d: tuple[tuple[jax.Array, ...], ...] = tuple(
                        (saved_acts[ci][0], saved_acts[ci][1]) if is_last else (saved_acts[ci][0],)
                        for ci in range(2)
                    )
                    coh_lses_d: tuple[jax.Array, jax.Array] = (
                        saved_lses[0][0],
                        saved_lses[1][0],
                    )
                elif act_layout == "packed_stage":
                    coh_acts_d = tuple(
                        (saved_acts[ci][1], saved_acts[ci][2]) if is_last else (saved_acts[ci][0],)
                        for ci in range(2)
                    )
                    coh_lses_d = (saved_lses[0][stg_idx], saved_lses[1][stg_idx])
                else:
                    base_h = 4 * stg_idx
                    act_idxs = (
                        (base_h, base_h + 1, base_h + 2, base_h + 3, base_h + 4)
                        if is_last
                        else (base_h, base_h + 1, base_h + 2, base_h + 3)
                    )
                    coh_acts_d = tuple(
                        tuple(saved_acts[ci][k] for k in act_idxs) for ci in range(2)
                    )
                    coh_lses_d = (saved_lses[0][stg_idx], saved_lses[1][stg_idx])

                res_s = _stage_bwd_dual512_noar_pallas(
                    stg_idx,
                    coh_acts_d,
                    None if is_last else dh_carry_pair,
                    coh_lses_d,
                    d_enc_tiled if is_last else None,
                    wq,
                    wq_t,
                    wo_t,
                    wg,
                    wg_t,
                    wd_t,
                    gpa_t,
                    gq_t,
                    gk_t,
                    gpf_t,
                    gfin_bf if is_last else None,
                    bht,
                    depth=depth,
                    stage_depth=bwd_sd,
                    act_layout=act_layout,
                    is_last=is_last,
                    H=H,
                    F=F,
                    eps=eps,
                    sb_c=sb_c,
                    interpret=interpret,
                    lp_scheduler=lp_scheduler,
                )
                if stg_idx == 0:
                    dh0_tiled = res_s[0]
                    dw_s = res_s[1:]
                else:
                    dh_carry_pair = (res_s[0], res_s[1])
                    dw_s = res_s[2:]
                if is_last:
                    dgfin_t = dw_s[8]
                    dw_by_stage[stg_idx] = (*dw_s[:8], dw_s[9])
                else:
                    dw_by_stage[stg_idx] = dw_s
        else:
            n_stages = depth // 2
            d_enc_tiled = (
                d_enc_bf.reshape(n_tiles_fwd, 2, m_c, W)
                if dual
                else d_enc_bf.reshape(n_tiles_fwd, m_c, W)
            )
            dh_carry: jax.Array | None = None

            for stg_idx in range(n_stages - 1, -1, -1):
                is_last = stg_idx == n_stages - 1
                base_h = 4 * stg_idx
                act_idxs = (
                    (base_h, base_h + 1, base_h + 2, base_h + 3, base_h + 4)
                    if is_last
                    else (base_h, base_h + 1, base_h + 2, base_h + 3)
                )
                coh_acts = tuple(tuple(saved_acts[ci][k] for k in act_idxs) for ci in range(n_coh))
                coh_lses = tuple(saved_lses[ci][stg_idx] for ci in range(n_coh))
                res_s = _stage_bwd_2l_noar_pallas(
                    stg_idx,
                    coh_acts,
                    None if is_last else dh_carry,
                    coh_lses,
                    d_enc_tiled if is_last else None,
                    wq,
                    wq_t,
                    wo_t,
                    wg,
                    wg_t,
                    wd_t,
                    gpa_t,
                    gq_t,
                    gk_t,
                    gpf_t,
                    gfin_bf if is_last else None,
                    bht,
                    depth=depth,
                    is_last=is_last,
                    H=H,
                    F=F,
                    eps=eps,
                    sb_c=sb_c,
                    dual=dual,
                    interpret=interpret,
                    lp_scheduler=lp_scheduler,
                )
                if stg_idx == 0:
                    dh0_tiled = res_s[0]
                else:
                    dh_carry = res_s[0]
                dw_s = res_s[1:]
                if is_last:
                    # (dwqgkv_t, dwo, dwgu_t, dwdn, dgpa_t, dgqt, dgkt, dgpf_t, dgfin_t, dssum)
                    dgfin_t = dw_s[8]
                    dw_by_stage[stg_idx] = (*dw_s[:8], dw_s[9])
                else:
                    dw_by_stage[stg_idx] = dw_s

        assert dh0_tiled is not None and dgfin_t is not None
        dr0_sb = dh0_tiled.reshape(n_sb_pad, 128, W)
        if pad_sb > 0:
            dr0_sb = dr0_sb[:n_sb_orig]

        z_wq = jnp.zeros((depth, 4 * W, W), dtype=jnp.float32)
        z_wot = jnp.zeros((depth, W, W), dtype=jnp.float32)
        z_wg = jnp.zeros((depth, 2 * F, W), dtype=jnp.float32)
        z_wdt = jnp.zeros((depth, F, W), dtype=jnp.float32)

        def _cat_stages(idx: int) -> jax.Array:
            if n_stages == 1:
                return dw_by_stage[0][idx]
            return jnp.concatenate([dw_by_stage[s][idx] for s in range(n_stages)], axis=0)

        raw_grads = (
            dr0_sb,
            z_wq,
            _cat_stages(0),
            _cat_stages(1),
            z_wot,
            z_wg,
            _cat_stages(2),
            _cat_stages(3),
            z_wdt,
            _cat_stages(4),
            _cat_stages(5),
            _cat_stages(6),
            _cat_stages(7),
            dgfin_t,
            _cat_stages(8),
        )
        return tuple(g.astype(dt.dtype) for g, dt in zip(raw_grads, dt_carriers))

    _vert_noar_op.defvjp(_fwd, _bwd)

    def _run_prestacked_sb(
        stacked_w: StackedMiniNoArBackboneWeights,
        cfg: V72ModelConfig,
        r0_sb: jax.Array,  # [n_sb, 128, W] bf16 (n_sb EVEN)
    ) -> jax.Array:
        """Zero-copy `[n_sb, 128, W] -> [n_sb, 128, W]` zero-AttnRes training backbone."""
        assert (
            cfg.depth in (4, 6)
            and cfg.rec_loops == 1
            and (not cfg.enable_attn_res)
            and cfg.enable_graph_bias
        )
        n_sb, sb_len, W = r0_sb.shape
        assert sb_len == 128 and n_sb % 2 == 0 and W % 128 == 0
        H = cfg.heads
        F = cfg.ff_dim
        assert F % 128 == 0
        assert H % 2 == 0, f"Expected even heads H for dual-head pairing, got H={H}"
        assert W == H * 64, f"Expected head_dim == 64 (W == H * 64), got W={W}, H={H}"
        assert F >= W, f"Expected ff_dim F >= W (unified act_t/ag_t), got F={F}, W={W}"
        eps = cfg.rms_eps
        return _vert_noar_op(
            r0_sb,
            stacked_w.wqgkv_all,
            stacked_w.wqgkv_t_all,
            stacked_w.wo_all,
            stacked_w.wo_t_all,
            stacked_w.wgu_all,
            stacked_w.wgu_t_all,
            stacked_w.wdn_all,
            stacked_w.wdn_t_all,
            stacked_w.gpa_t_all,
            stacked_w.gqt_all,
            stacked_w.gkt_all,
            stacked_w.gpf_t_all,
            stacked_w.gfin_t,
            stacked_w.bht_all,
            cfg.depth,
            H,
            F,
            eps,
        )

    def _run_prestacked(
        stacked_w: StackedMiniNoArBackboneWeights,
        cfg: V72ModelConfig,
        res_0: jax.Array,  # [B, 39, W] bf16
    ) -> jax.Array:
        B, S, W = res_0.shape
        assert S == 39
        align_sb = (8 if B >= 24 else (4 if B >= 12 else 2)) if _allow_dual_512(W) else 2
        r0_sb, n_sb, _ = _pack_games_3_typed(res_0, align_sb=align_sb)
        enc_sb = _run_prestacked_sb(stacked_w, cfg, r0_sb)
        return unpack_games_3_3d(enc_sb, n_sb, B)

    def _stack_bound(
        params: dict[str, jax.Array], cfg: V72ModelConfig | None = None
    ) -> StackedMiniNoArBackboneWeights:
        return pack_mini_backbone_train_weights(params, edge_type_39=et_arr, cfg=cfg)

    def _unstack_bound(dw_stacked: StackedMiniNoArBackboneWeights) -> dict[str, jax.Array]:
        return unpack_mini_backbone_train_grads(dw_stacked, edge_type_39=et_arr)

    def _backbone_mini_fn(
        params: dict[str, jax.Array] | StackedMiniNoArBackboneWeights,
        cfg: V72ModelConfig,
        res_0: jax.Array,
    ) -> jax.Array:
        if isinstance(params, StackedMiniNoArBackboneWeights):
            return _run_prestacked(params, cfg, res_0)
        pre = params.get("_stacked_backbone_w") if isinstance(params, dict) else None
        if isinstance(pre, StackedMiniNoArBackboneWeights):
            return _run_prestacked(pre, cfg, res_0)
        return _run_prestacked(_stack_bound(params, cfg), cfg, res_0)

    _backbone_mini_fn.prestacked = _run_prestacked  # type: ignore[attr-defined]
    _backbone_mini_fn.prestacked_sb = _run_prestacked_sb  # type: ignore[attr-defined]
    _backbone_mini_fn.stack_weights = _stack_bound  # type: ignore[attr-defined]
    _backbone_mini_fn.unstack_dweights = _unstack_bound  # type: ignore[attr-defined]
    return _backbone_mini_fn
