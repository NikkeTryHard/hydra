"""JIT getters for end-of-generation finalize kernels."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from ..model import ParamsDict
from ..optim import (
    update_ema,
)
from .raw_views import (
    _pack_scorer_shared_35,
)


class _JitFinalizeGettersMixin:
    def _get_end_of_gen_finalize_fn(
        self,
        *,
        actor_stepped: bool,
        update_eval_ema: bool,
        update_actor_ema: bool | None = None,
        pack_actor_ema: bool | None = None,
        update_edm2_ema: bool = False,
    ) -> Any:
        """Fused end-of-gen EMA update + weight canaries + rollout/infer pack + 1D scalar vector stack."""
        eff_update_actor_ema = bool(actor_stepped if update_actor_ema is None else update_actor_ema)
        eff_pack_actor_ema = (
            eff_update_actor_ema if pack_actor_ema is None else bool(pack_actor_ema)
        )
        eff_update_edm2 = bool(actor_stepped and update_edm2_ema)
        key = (
            bool(actor_stepped),
            bool(update_eval_ema),
            eff_update_actor_ema,
            eff_pack_actor_ema,
            eff_update_edm2,
        )
        fn = self._eog_finalize_cache.get(key)
        if fn is not None:
            return fn

        rl_cfg = self.rl_cfg
        actor_cfg = self.actor_cfg
        privq_cfg = self.privq_cfg
        mega = self._mega
        can_pack_a = self._can_pack_a and actor_stepped
        can_pack_a_ema = self._can_pack_a and eff_pack_actor_ema
        can_pack_q = self._can_pack_q
        ema_beta = float(rl_cfg.ema_beta)
        eval_ema_beta = float(rl_cfg.eval_ema_beta)
        donated_list: list[int] = []
        if eff_update_actor_ema:
            donated_list.append(0)
        if actor_stepped and update_eval_ema:
            donated_list.append(1)
        donated_list.append(3)
        if eff_update_edm2:
            donated_list.extend([19, 20])
        donated: tuple[int, ...] = tuple(donated_list)

        @jax.jit(donate_argnums=donated)
        def end_of_gen_finalize_fn(
            actor_ema: ParamsDict,
            actor_eval_ema: ParamsDict | None,
            actor_p: ParamsDict,
            privq_ema: ParamsDict,
            privq_p: ParamsDict,
            privq_ema_beta: jax.Array,
            actor_gns: tuple[jax.Array, ...],
            actor_gnas: tuple[jax.Array, ...],
            actor_gnbs: tuple[jax.Array, ...],
            actor_nfs: tuple[jax.Array, ...],
            privq_gns: tuple[jax.Array, ...],
            privq_gnas: tuple[jax.Array, ...],
            privq_gnbs: tuple[jax.Array, ...],
            privq_nfs: tuple[jax.Array, ...],
            cstar_nums: tuple[jax.Array, ...],
            cstar_dens: tuple[jax.Array, ...],
            extra_scalar_leaves: tuple[jax.Array, ...],
            init_dw1: jax.Array | None = None,
            init_dw2: jax.Array | None = None,
            edm2_ema_0: ParamsDict | None = None,
            edm2_ema_1: ParamsDict | None = None,
            edm2_b0: jax.Array | None = None,
            edm2_b1: jax.Array | None = None,
            actor_ema_beta: jax.Array | None = None,
            eval_ema_beta_in: jax.Array | None = None,
        ):
            eff_actor_ema_b: float | jax.Array = (
                ema_beta if actor_ema_beta is None else actor_ema_beta
            )
            eff_eval_ema_b: float | jax.Array = (
                eval_ema_beta if eval_ema_beta_in is None else eval_ema_beta_in
            )
            new_actor_ema = (
                update_ema(actor_ema, actor_p, eff_actor_ema_b)
                if eff_update_actor_ema
                else actor_ema
            )
            if actor_stepped and update_eval_ema:
                assert actor_eval_ema is not None
                new_actor_eval_ema = update_ema(actor_eval_ema, actor_p, eff_eval_ema_b)
            else:
                new_actor_eval_ema = actor_eval_ema
            if eff_update_edm2:
                assert (
                    edm2_ema_0 is not None
                    and edm2_ema_1 is not None
                    and edm2_b0 is not None
                    and edm2_b1 is not None
                )
                new_edm2_0: ParamsDict | None = update_ema(edm2_ema_0, actor_p, edm2_b0)
                new_edm2_1: ParamsDict | None = update_ema(edm2_ema_1, actor_p, edm2_b1)
            else:
                new_edm2_0 = edm2_ema_0
                new_edm2_1 = edm2_ema_1
            new_privq_ema = update_ema(privq_ema, privq_p, privq_ema_beta)

            diff_sq = jnp.float32(0.0)
            norm_sq = jnp.float32(0.0)
            for k, v in actor_p.items():
                if k.startswith("_"):
                    continue
                vf = v.astype(jnp.float32)
                ef = new_actor_ema[k].astype(jnp.float32)
                d = vf - ef
                diff_sq = diff_sq + jnp.sum(d * d)
                norm_sq = norm_sq + jnp.sum(vf * vf)
            rel_diff = jnp.sqrt(jnp.maximum(diff_sq, 0.0)) / jnp.maximum(
                jnp.sqrt(jnp.maximum(norm_sq, 0.0)), 1.0e-12
            )
            eg_sq = jnp.float32(0.0)
            for eg_k in (
                "event_gru.dw1_w",
                "event_gru.dw2_w",
                "event_gru.gru_wx",
                "event_gru.gru_wh",
            ):
                if eg_k in actor_p:
                    w = actor_p[eg_k].astype(jnp.float32)
                    eg_sq = eg_sq + jnp.sum(w * w)
            eg_norm = jnp.sqrt(jnp.maximum(eg_sq, 0.0))
            if ("event_gru.dw1_w" in actor_p) and (init_dw1 is not None):
                w1_f = actor_p["event_gru.dw1_w"].astype(jnp.float32)
                i1_f = init_dw1.astype(jnp.float32)
                dw1_cos = jnp.sum(w1_f * i1_f) / jnp.maximum(
                    jnp.sqrt(jnp.maximum(jnp.sum(w1_f * w1_f), 0.0))
                    * jnp.sqrt(jnp.maximum(jnp.sum(i1_f * i1_f), 0.0)),
                    1.0e-12,
                )
            else:
                dw1_cos = jnp.float32(1.0)
            if ("event_gru.dw2_w" in actor_p) and (init_dw2 is not None):
                w2_f = actor_p["event_gru.dw2_w"].astype(jnp.float32)
                i2_f = init_dw2.astype(jnp.float32)
                dw2_cos = jnp.sum(w2_f * i2_f) / jnp.maximum(
                    jnp.sqrt(jnp.maximum(jnp.sum(w2_f * w2_f), 0.0))
                    * jnp.sqrt(jnp.maximum(jnp.sum(i2_f * i2_f), 0.0)),
                    1.0e-12,
                )
            else:
                dw2_cos = jnp.float32(1.0)

            # Pre-pack ALL next-gen rollout & fork inference weights inside eog_fn (eliminates 3 jit__lambda launches!)
            actor_ro_w = (
                mega.pack_weights(actor_p, actor_cfg) if (can_pack_a and mega is not None) else None
            )
            actor_s35 = (
                _pack_scorer_shared_35(actor_p)
                if (actor_stepped and (not actor_cfg.uses_per_tile_readout))
                else None
            )
            actor_ema_ro_w = (
                mega.pack_weights(new_actor_ema, actor_cfg)
                if (can_pack_a_ema and mega is not None)
                else None
            )
            actor_ema_s35 = (
                _pack_scorer_shared_35(new_actor_ema)
                if (eff_pack_actor_ema and (not actor_cfg.uses_per_tile_readout))
                else None
            )
            privq_ro_w = (
                mega.pack_weights(new_privq_ema, privq_cfg)
                if (can_pack_q and mega is not None)
                else None
            )
            privq_s35 = (
                _pack_scorer_shared_35(new_privq_ema)
                if (not privq_cfg.uses_per_tile_readout)
                else None
            )

            z0 = jnp.float32(0.0)
            agn = jnp.max(jnp.stack(actor_gns, axis=0)) if actor_gns else z0
            agna = jnp.max(jnp.stack(actor_gnas, axis=0)) if actor_gnas else z0
            agnb = jnp.max(jnp.stack(actor_gnbs, axis=0)) if actor_gnbs else z0
            anf = jnp.any(jnp.stack(actor_nfs, axis=0)).astype(jnp.float32) if actor_nfs else z0
            cgn = jnp.max(jnp.stack(privq_gns, axis=0)) if privq_gns else z0
            cgna = jnp.max(jnp.stack(privq_gnas, axis=0)) if privq_gnas else z0
            cgnb = jnp.max(jnp.stack(privq_gnbs, axis=0)) if privq_gnbs else z0
            cnf = jnp.any(jnp.stack(privq_nfs, axis=0)).astype(jnp.float32) if privq_nfs else z0

            parts: list[jax.Array] = [
                jnp.stack(
                    [
                        agn,
                        agna,
                        agnb,
                        anf,
                        cgn,
                        cgna,
                        cgnb,
                        cnf,
                        rel_diff,
                        eg_norm,
                        dw1_cos,
                        dw2_cos,
                    ],
                    axis=0,
                ).astype(jnp.float32)
            ]
            if cstar_nums and cstar_dens:
                parts.append(
                    jnp.sum(jnp.stack(cstar_nums, axis=0), axis=0).astype(jnp.float32).reshape(-1)
                )
                parts.append(
                    jnp.sum(jnp.stack(cstar_dens, axis=0), axis=0).astype(jnp.float32).reshape(-1)
                )
            for lf in extra_scalar_leaves:
                parts.append(jnp.asarray(lf, dtype=jnp.float32).reshape(-1))
            packed_scalars = jnp.concatenate(parts, axis=0)
            return (
                new_actor_ema,
                new_actor_eval_ema,
                new_privq_ema,
                actor_ro_w,
                actor_s35,
                actor_ema_ro_w,
                actor_ema_s35,
                privq_ro_w,
                privq_s35,
                packed_scalars,
                new_edm2_0,
                new_edm2_1,
            )

        self._eog_finalize_cache[key] = end_of_gen_finalize_fn
        return end_of_gen_finalize_fn

    def _get_unpart_both_lp_chunk_fn(self, k_stage: int) -> Any:
        """Compact `k_stage` partitioned `[total_rows, 32]` behavior logp buffers -> `[k_stage*Bc, 32]`."""
        K_st = int(k_stage)
        Bc = self.rl_cfg.batch_per_cohort
        R = self._flat_league_total_rows
        key = ("unpart_both_lp", K_st, Bc, R)
        fn = self._flat_pack_jit_cache.get(key)
        if fn is not None:
            return fn

        @jax.jit
        def _unpart_both_lp_chunk_fn(
            lp_k: tuple[jax.Array, ...],  # K_st * [R, 32] f32
            cs_k: jax.Array,  # [K_st, Bc] i32
        ) -> jax.Array:
            return jnp.concatenate([lp_t[cs_k[i]] for i, lp_t in enumerate(lp_k)], axis=0)

        self._flat_pack_jit_cache[key] = _unpart_both_lp_chunk_fn
        return _unpart_both_lp_chunk_fn

    def _get_sweep_post_gae_pipelined_fn(
        self,
        run_actor_ema: bool,
        skip_crit_slab: bool = False,
        *,
        post_actor_ema_groups: int = 0,
    ) -> Any:
        post_g = int(post_actor_ema_groups) if run_actor_ema else 0
        key = (bool(run_actor_ema), bool(skip_crit_slab), post_g)
        fn = self._sweep_pipe_post_cache.get(key)
        if fn is None:
            fn = self._make_sweep_and_gae_fn(
                run_actor_ema=key[0],
                ema_compact_groups=0,
                skip_crit_slab=key[1],
                pipelined_inputs=True,
                post_actor_ema_groups=post_g,
            )
            self._sweep_pipe_post_cache[key] = fn
        return fn
