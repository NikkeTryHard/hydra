from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ...config import CAND_FEAT_COLS_V73
from ...kernels.stem_pack_3g_packed_vmem import TOK_TILE_U32_COLS as _TOK_TILE_U32_COLS
from ...model import ParamsDict
from ...rl_loss import privq_fork_pair_loss, privq_tv_loss
from ...s3_symmetry import S3_NUM_PERMS, permute_privq_batch, permute_tok_pub_packed


@dataclass
class ForkGradsFns:
    fork_grad_fn: Any
    tv_separate_grad_fn: Any


def build_fork_grads(
    *,
    b_sub_sep: Any,
    kops: Any,
    max_tv_passes: Any,
    n_sub_sep: Any,
    privq_cfg: Any,
    rl_cfg: Any,
    tv_bs: Any,
    u4: Any,
    use_contig_tv_sep: Any,
    use_s3_privq_replay: Any,
) -> ForkGradsFns:
    use_fork_enc_sb = bool(rl_cfg.fork_delta_p or rl_cfg.fork_triangle_k3)

    @jax.jit
    def fork_grad_fn(
        privq_params: ParamsDict,
        fork_batch: tuple[
            Any, ...
        ],  # 9-tuple (v6), 17-tuple (Wave-9), 21-tuple (v7.3), or +1 u4_root
        fork_weight: jax.Array,
    ) -> tuple[ParamsDict, dict[str, jax.Array]]:
        extra_kw: dict[str, Any] = {}
        u4_fk: jax.Array = u4
        if len(fork_batch) == 10:
            u4_fk = fork_batch[9]
        elif len(fork_batch) > 9:
            extra_kw.update(
                {
                    "target_dp": fork_batch[9],
                    "pair_weights": fork_batch[10],
                    "desc_alt2": fork_batch[11],
                    "target_dp_02": fork_batch[12],
                    "target_dp_12": fork_batch[13],
                    "dg_target_02": fork_batch[14],
                    "dg_target_12": fork_batch[15],
                    "valid_alt2": fork_batch[16],
                }
            )
            if len(fork_batch) == 18:
                u4_fk = fork_batch[17]
            elif len(fork_batch) > 17:
                extra_kw.update(
                    {
                        "tokens_ext_bf16": fork_batch[17],
                        "cand_feat_ch_bf16": fork_batch[18],
                        "cand_feat_alt_bf16": fork_batch[19],
                        "cand_feat_alt2_bf16": fork_batch[20],
                    }
                )
                if len(fork_batch) >= 22 and fork_batch[21] is not None:
                    u4_fk = fork_batch[21]
        fk_kops = (
            {k: v for k, v in kops.items() if k != "edit_scorer_chosen"}
            if (
                u4_fk.ndim >= 2
                and (not rl_cfg.fix_qmse_jacobian)
                and ("edit_scorer_chosen" in kops)
            )
            else kops
        )

        def _fork_loss(p):
            return privq_fork_pair_loss(
                p,
                privq_cfg,
                rl_cfg,
                tokens_priv_bf16=fork_batch[0],
                tokens_priv_extra_bf16=fork_batch[1],
                events_u32=fork_batch[2],
                event_lens=fork_batch[3],
                desc_ch_i8=fork_batch[4],
                desc_alt_i8=fork_batch[5],
                dg_target=fork_batch[6],
                valid_pair=fork_batch[7],
                unif_mask=fork_batch[8],
                u4=u4_fk,
                use_tiled_enc_sb=use_fork_enc_sb,
                kernel_ops=fk_kops,
                **extra_kw,
            )

        (_, f_aux), f_grads = jax.value_and_grad(_fork_loss, has_aux=True)(privq_params)
        return jax.tree.map(lambda g: g * fork_weight, f_grads), f_aux

    # Fallback separate TV gradient JIT ONLY when tv_batch_size != B_micro
    @jax.jit
    def tv_separate_grad_fn(
        privq_params: ParamsDict,
        tv_ring: tuple[jax.Array, ...],
        tv_fill: jax.Array,
        tv_rng_key: jax.Array,
        tv_n_passes: jax.Array,
        tv_weight: jax.Array,
    ) -> tuple[ParamsDict, dict[str, jax.Array]]:
        z0 = jnp.float32(0.0)
        aux_init = {
            "tv_q_mse": z0,
            "tv_q_rk4_ce": z0,
            "tv_v_rk4_ce": z0,
            "tv_critic_ev": z0,
            "tv_critic_bias": z0,
        }
        tv_is_packed = bool(
            tv_ring[0].dtype == jnp.uint32
            and tv_ring[0].ndim == 2
            and int(tv_ring[0].shape[-1]) == _TOK_TILE_U32_COLS
        )
        tv_off = 1 if tv_is_packed else 0
        has_tv_ext = bool(
            privq_cfg.has_tok_ext and len(tv_ring) >= (8 + tv_off) and tv_ring[7 + tv_off].ndim == 3
        )
        has_tv_cf = bool(
            privq_cfg.has_cand_feat
            and len(tv_ring) >= (9 + tv_off)
            and tv_ring[8 + tv_off].ndim == 2
            and int(tv_ring[8 + tv_off].shape[-1]) == CAND_FEAT_COLS_V73
        )
        tv_u4_idx = 7 + tv_off + int(has_tv_ext) + int(has_tv_cf)
        has_tv_u4 = bool(len(tv_ring) > tv_u4_idx)

        def _tv_loop(i, carry):
            g_c, a_sum = carry
            k_p = tv_rng_key if max_tv_passes <= 1 else jax.random.fold_in(tv_rng_key, i)
            if use_contig_tv_sep:
                n_pages_s = jnp.maximum(tv_fill // jnp.int32(b_sub_sep), jnp.int32(1))
                starts_s = jax.random.randint(
                    k_p, shape=(n_sub_sep,), minval=0, maxval=n_pages_s, dtype=jnp.int32
                ) * jnp.int32(b_sub_sep)

                def _pick_s(arr: jax.Array) -> jax.Array:
                    if n_sub_sep == 1:
                        return lax.dynamic_slice_in_dim(arr, starts_s[0], b_sub_sep, axis=0)
                    return jnp.concatenate(
                        [
                            lax.dynamic_slice_in_dim(arr, starts_s[j], b_sub_sep, axis=0)
                            for j in range(n_sub_sep)
                        ],
                        axis=0,
                    )

                tv_tok: jax.Array | None = None if tv_is_packed else _pick_s(tv_ring[0])
                tv_packed: tuple[jax.Array, jax.Array] | None = (
                    (_pick_s(tv_ring[0]), _pick_s(tv_ring[1])) if tv_is_packed else None
                )
                tv_priv = _pick_s(tv_ring[1 + tv_off])
                tv_ext = _pick_s(tv_ring[7 + tv_off]) if has_tv_ext else None
                tv_ev = _pick_s(tv_ring[2 + tv_off])
                tv_el = _pick_s(tv_ring[3 + tv_off])
                tv_desc = _pick_s(tv_ring[4 + tv_off])
                tv_cf = _pick_s(tv_ring[8 + tv_off]) if has_tv_cf else None
                tv_ret = _pick_s(tv_ring[5 + tv_off])
                tv_rk4 = _pick_s(tv_ring[6 + tv_off])
                tv_u4 = _pick_s(tv_ring[tv_u4_idx]) if has_tv_u4 else None
            else:
                idx = jax.random.randint(
                    k_p,
                    shape=(tv_bs,),
                    minval=0,
                    maxval=jnp.maximum(tv_fill, 1),
                    dtype=jnp.int32,
                )
                tv_tok = None if tv_is_packed else tv_ring[0][idx]
                tv_packed = (tv_ring[0][idx], tv_ring[1][idx]) if tv_is_packed else None
                tv_priv = tv_ring[1 + tv_off][idx]
                tv_ext = tv_ring[7 + tv_off][idx] if has_tv_ext else None
                tv_ev = tv_ring[2 + tv_off][idx]
                tv_el = tv_ring[3 + tv_off][idx]
                tv_desc = tv_ring[4 + tv_off][idx]
                tv_cf = tv_ring[8 + tv_off][idx] if has_tv_cf else None
                tv_ret = tv_ring[5 + tv_off][idx]
                tv_rk4 = tv_ring[6 + tv_off][idx]
                tv_u4 = tv_ring[tv_u4_idx][idx] if has_tv_u4 else None
            if use_s3_privq_replay:
                s3_tv_key = jax.random.fold_in(k_p, jnp.int32(0x5333))
                s3_tv_perm = jax.random.randint(s3_tv_key, (), 0, S3_NUM_PERMS, dtype=jnp.int32)
                if tv_is_packed:
                    assert tv_packed is not None
                    tv_packed = permute_tok_pub_packed(tv_packed[0], tv_packed[1], s3_tv_perm)
                    tv_perm_d = permute_privq_batch(
                        {
                            "priv_extra_bf16": tv_priv,
                            "tok_ext_bf16": tv_ext,
                            "events_u32": tv_ev,
                            "chosen_desc_i8": tv_desc,
                        },
                        s3_tv_perm,
                    )
                else:
                    tv_perm_d = permute_privq_batch(
                        {
                            "tok_pub_bf16": tv_tok,
                            "priv_extra_bf16": tv_priv,
                            "tok_ext_bf16": tv_ext,
                            "events_u32": tv_ev,
                            "chosen_desc_i8": tv_desc,
                        },
                        s3_tv_perm,
                    )
                    tv_tok = tv_perm_d["tok_pub_bf16"]
                tv_priv = tv_perm_d["priv_extra_bf16"]
                tv_ext = tv_perm_d["tok_ext_bf16"]
                tv_ev = tv_perm_d["events_u32"]
                tv_desc = tv_perm_d["chosen_desc_i8"]

            def _tv_l(p):
                return privq_tv_loss(
                    p,
                    privq_cfg,
                    rl_cfg,
                    tokens_priv_bf16=tv_tok,
                    tokens_packed=tv_packed,
                    tokens_priv_extra_bf16=tv_priv,
                    tokens_ext_bf16=tv_ext,
                    events_u32=tv_ev,
                    event_lens=tv_el,
                    chosen_desc_i8=tv_desc,
                    chosen_cand_feat_bf16=tv_cf,
                    term_returns=tv_ret,
                    term_rank4_onehot=tv_rk4,
                    u4=u4,
                    u4_act_b4=tv_u4,
                    kernel_ops=kops,
                )

            (_, t_aux), t_grads = jax.value_and_grad(_tv_l, has_aux=True)(privq_params)
            g_n = jax.tree.map(lambda a, g: a + g * tv_weight, g_c, t_grads)
            return g_n, jax.tree.map(lambda s, x: s + x, a_sum, t_aux)

        g_init = jax.tree.map(jnp.zeros_like, privq_params)
        g_out, aux_tot = lax.fori_loop(0, tv_n_passes, _tv_loop, (g_init, aux_init))
        inv_p = jnp.float32(1.0) / jnp.maximum(tv_n_passes.astype(jnp.float32), jnp.float32(1.0))
        return g_out, jax.tree.map(lambda s: s * inv_p, aux_tot)

    return ForkGradsFns(
        fork_grad_fn=fork_grad_fn,
        tv_separate_grad_fn=tv_separate_grad_fn,
    )
