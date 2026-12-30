"""B-Net belief sampler and InfoNCE world-rescorer setup."""

from __future__ import annotations

import math
from typing import Any


def _setup_bnet_infonce(
    cfg: Any,
    *,
    wire_v: int,
    hero_cfg: Any,
    sh: Any,
    search_pool: Any,
) -> tuple[Any, ...]:
    import jax
    import jax.numpy as jnp
    from jax import lax

    from hydra3_v8.eval_search.constants import _DEFENSIVE_WAIT_TEMP, _DEFENSIVE_WORLD_TEMP
    from hydra3_v8.eval_search.planning import _resolve_defensive_count

    use_bnet = bool(cfg.bnet_ckpt.strip())
    bnet_params: Any = None
    bnet_sample_jit: Any = None
    if use_bnet:
        from hydra3_tpu.bnet_tpu import (
            bnet_v73_log_prob,
            bnet_v73_sample_worlds,
            load_bnet_v73_safetensors,
        )

        bnet_p_raw, bnet_cfg, bnet_meta = load_bnet_v73_safetensors(
            cfg.bnet_ckpt.strip(), strict=True
        )
        bnet_wire_v = int(bnet_meta.get("wire_version", 6))
        if bnet_wire_v != wire_v:
            raise ValueError(
                f"bnet_ckpt wire_version mismatch: {cfg.bnet_ckpt.strip()} has "
                f"wire_version={bnet_wire_v}, expected wire_version={wire_v}"
            )
        if bnet_cfg.enc_dim != hero_cfg.width:
            raise ValueError(f"B-Net enc_dim={bnet_cfg.enc_dim} != Actor width={hero_cfg.width}")
        bnet_params = jax.device_put(bnet_p_raw, sh)
        k_w_static = cfg.resolved_k1_worlds()
        # P1-12: align def_n_static to % 4 so both main & def batches stay % 32 for Pallas B-Net.
        def_n_static = _resolve_defensive_count(k_w_static, float(cfg.opd_defensive_anchor_frac))
        k_main_static = k_w_static - def_n_static

        @jax.jit
        def _bnet_sample_jit(
            bn_p: Any,
            seed_u32: jax.Array,
            enc_final: jax.Array,
            tok_u16: jax.Array,
            row_sums: jax.Array,
            col_sums: jax.Array,
            b2w_logits: jax.Array,
            rii_masks: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            rng_key = jax.random.PRNGKey(seed_u32) if seed_u32.ndim == 0 else seed_u32
            g_sz = enc_final.shape[0]
            tok_bf = (
                lax.bitcast_convert_type(tok_u16, jnp.bfloat16)
                if tok_u16.dtype == jnp.uint16
                else tok_u16.astype(jnp.bfloat16)
            )
            half_bf = jnp.bfloat16(0.5)
            # P0-03: OR C++ riichi_mask with public token bit so riichi_declared claim turns fire.
            opp_rii_tok = tok_bf[:, 35:38, 94] > half_bf
            opp_rii_cpp = (
                (rii_masks.astype(jnp.int32)[:, None] >> jnp.arange(3, dtype=jnp.int32)[None, :])
                & jnp.int32(1)
            ) != 0
            opp_rii = opp_rii_tok | opp_rii_cpp
            gb_base = (
                jnp.stack([tok_bf[:, 0:34, 28], tok_bf[:, 0:34, 34], tok_bf[:, 0:34, 40]], axis=1)
                > half_bf
            )
            gb_pass = jnp.swapaxes(tok_bf[:, 0:34, 96:99], 1, 2) > half_bf
            gb = gb_base | gb_pass
            ex = tok_bf[:, 0:34, 12] > half_bf
            if def_n_static <= 0:
                s_all = bnet_v73_sample_worlds(
                    bn_p,
                    bnet_cfg,
                    rng_key,
                    enc_final,
                    row_sums,
                    col_sums,
                    num_worlds_per_state=k_w_static,
                    b2_wait_logits=b2w_logits,
                    opp_riichi=opp_rii,
                    genbutsu_mask=gb,
                    exhausted_mask=ex,
                    temperature=1.0,
                    wait_temperature=1.0,
                )
                return (
                    s_all.worlds.reshape(g_sz, k_w_static, 4, 37),
                    jnp.zeros((g_sz, k_w_static), dtype=jnp.float32),
                )

            k1, k2 = jax.random.split(rng_key, 2)
            s_main = bnet_v73_sample_worlds(
                bn_p,
                bnet_cfg,
                k1,
                enc_final,
                row_sums,
                col_sums,
                num_worlds_per_state=k_main_static,
                b2_wait_logits=b2w_logits,
                opp_riichi=opp_rii,
                genbutsu_mask=gb,
                exhausted_mask=ex,
                temperature=1.0,
                wait_temperature=1.0,
            )
            s_def = bnet_v73_sample_worlds(
                bn_p,
                bnet_cfg,
                k2,
                enc_final,
                row_sums,
                col_sums,
                num_worlds_per_state=def_n_static,
                b2_wait_logits=b2w_logits,
                opp_riichi=opp_rii,
                genbutsu_mask=gb,
                exhausted_mask=ex,
                temperature=_DEFENSIVE_WORLD_TEMP,
                wait_temperature=_DEFENSIVE_WAIT_TEMP,
            )
            lp_m_def = bnet_v73_log_prob(
                bn_p,
                bnet_cfg,
                jnp.repeat(enc_final, k_main_static, axis=0),
                s_main.worlds,
                s_main.wait_u,
                jnp.repeat(row_sums, k_main_static, axis=0),
                jnp.repeat(col_sums, k_main_static, axis=0),
                b2_wait_logits=jnp.repeat(b2w_logits, k_main_static, axis=0),
                opp_riichi=jnp.repeat(opp_rii, k_main_static, axis=0),
                genbutsu_mask=jnp.repeat(gb, k_main_static, axis=0),
                exhausted_mask=jnp.repeat(ex, k_main_static, axis=0),
                temperature=_DEFENSIVE_WORLD_TEMP,
                wait_temperature=_DEFENSIVE_WAIT_TEMP,
            ).log_prob
            lp_d_tgt = bnet_v73_log_prob(
                bn_p,
                bnet_cfg,
                jnp.repeat(enc_final, def_n_static, axis=0),
                s_def.worlds,
                s_def.wait_u,
                jnp.repeat(row_sums, def_n_static, axis=0),
                jnp.repeat(col_sums, def_n_static, axis=0),
                b2_wait_logits=jnp.repeat(b2w_logits, def_n_static, axis=0),
                opp_riichi=jnp.repeat(opp_rii, def_n_static, axis=0),
                genbutsu_mask=jnp.repeat(gb, def_n_static, axis=0),
                exhausted_mask=jnp.repeat(ex, def_n_static, axis=0),
                temperature=1.0,
                wait_temperature=1.0,
            ).log_prob
            worlds = jnp.concatenate(
                [
                    s_main.worlds.reshape(g_sz, k_main_static, 4, 37),
                    s_def.worlds.reshape(g_sz, def_n_static, 4, 37),
                ],
                axis=1,
            )
            lp_tgt = jnp.concatenate(
                [
                    s_main.log_prob.reshape(g_sz, k_main_static),
                    lp_d_tgt.reshape(g_sz, def_n_static),
                ],
                axis=1,
            )
            lp_def = jnp.concatenate(
                [
                    lp_m_def.reshape(g_sz, k_main_static),
                    s_def.log_prob.reshape(g_sz, def_n_static),
                ],
                axis=1,
            )
            log_1mr = jnp.float32(math.log(float(k_main_static) / float(k_w_static)))
            log_r = jnp.float32(math.log(float(def_n_static) / float(k_w_static)))
            log_q_mix = jnp.logaddexp(log_1mr + lp_tgt, log_r + lp_def)
            ll_is = jnp.where(jnp.isfinite(lp_tgt - log_q_mix), lp_tgt - log_q_mix, 0.0)
            return worlds, ll_is

        bnet_sample_jit = _bnet_sample_jit

    # Path C1 InfoNCE World Rescorer (lazily imported ONLY when --infonce-rescorer-ckpt is set).
    infonce_ckpt_str = str(cfg.infonce_rescorer_ckpt or "").strip()
    k1_w_ic = cfg.resolved_k1_worlds()
    if infonce_ckpt_str and int(cfg.k_prop) <= k1_w_ic:
        raise ValueError(
            f"--infonce-rescorer-ckpt={infonce_ckpt_str!r} requires --k-prop > k1_worlds "
            f"(got k_prop={int(cfg.k_prop)}, k1_worlds={k1_w_ic}, k_worlds={int(cfg.k_worlds)})"
        )
    use_infonce = bool(infonce_ckpt_str) and (int(cfg.k_prop) > k1_w_ic)
    infonce_params: Any = None
    infonce_score_jit: Any = None
    ic_use_physics: bool = False
    ic_meta_loaded: dict[str, str] | None = None
    if infonce_ckpt_str:
        from hydra3_tpu.infonce_rescorer import load_infonce_rescorer, score_worlds

        ic_p_raw, ic_cfg, ic_meta = load_infonce_rescorer(infonce_ckpt_str)
        ic_meta_loaded = dict(ic_meta)
        if int(ic_cfg.actor_width) != int(hero_cfg.width):
            raise ValueError(
                f"infonce_rescorer_ckpt actor_width mismatch: {infonce_ckpt_str} has "
                f"actor_width={int(ic_cfg.actor_width)}, expected hero width={int(hero_cfg.width)}"
            )
        ic_wire_v = int(ic_meta.get("wire_version", 6))
        if ic_wire_v != wire_v:
            raise ValueError(
                f"infonce_rescorer_ckpt wire_version mismatch: {infonce_ckpt_str} has "
                f"wire_version={ic_wire_v}, expected wire_version={wire_v}"
            )
        if "defensive_frac" in ic_meta:
            ic_def_frac = float(ic_meta["defensive_frac"])
            if abs(ic_def_frac - float(cfg.opd_defensive_anchor_frac)) > 1.0e-3:
                print(
                    f"[eval-search-tpu] WARNING: InfoNCE checkpoint defensive_frac="
                    f"{ic_def_frac:.4f} differs from runtime --opd-defensive-anchor-frac="
                    f"{float(cfg.opd_defensive_anchor_frac):.4f}.",
                    flush=True,
                )
        if "defensive_temp" in ic_meta:
            ic_def_temp = float(ic_meta["defensive_temp"])
            if abs(ic_def_temp - float(_DEFENSIVE_WORLD_TEMP)) > 1.0e-3:
                print(
                    f"[eval-search-tpu] WARNING: InfoNCE checkpoint defensive_temp="
                    f"{ic_def_temp:.4f} differs from runtime defensive_temp="
                    f"{float(_DEFENSIVE_WORLD_TEMP):.4f}.",
                    flush=True,
                )
        ic_use_physics = bool(getattr(ic_cfg, "use_physics_feats", False))
        if ic_use_physics and search_pool is None:
            import _mahcu_tpu_ext as mext_ic_chk

            if not hasattr(mext_ic_chk, "compute_world_physics_batch"):
                raise RuntimeError(
                    f"infonce_rescorer_ckpt={infonce_ckpt_str!r} requires physics features "
                    "(use_physics_feats=True), but `_mahcu_tpu_ext.compute_world_physics_batch` "
                    "is missing in this build."
                )
        infonce_params = jax.device_put(ic_p_raw, sh)
        print(
            f"[eval-search-tpu] loaded Path C1 InfoNCE rescorer: {infonce_ckpt_str} "
            f"(k_prop={int(cfg.k_prop)} -> k1={k1_w_ic}, k2={int(cfg.k_worlds)}, "
            f"temp={float(cfg.infonce_temp):.3f}, physics={int(ic_use_physics)})",
            flush=True,
        )

        if ic_use_physics:

            @jax.jit
            def _infonce_score_phys_jit(
                ic_p: Any,
                enc_hero: jax.Array,
                worlds_4x37: jax.Array,
                world_phys_u32: jax.Array,
            ) -> jax.Array:
                return score_worlds(
                    ic_p,
                    ic_cfg,
                    enc_hero,
                    worlds_4x37,
                    world_phys_u32=world_phys_u32,
                    dropout_rate=0.0,
                    rng=None,
                ).astype(jnp.float32)

            infonce_score_jit = _infonce_score_phys_jit
        else:

            @jax.jit
            def _infonce_score_jit(
                ic_p: Any, enc_hero: jax.Array, worlds_4x37: jax.Array
            ) -> jax.Array:
                return score_worlds(
                    ic_p, ic_cfg, enc_hero, worlds_4x37, dropout_rate=0.0, rng=None
                ).astype(jnp.float32)

            infonce_score_jit = _infonce_score_jit
    return (
        use_bnet,
        bnet_params,
        bnet_sample_jit,
        use_infonce,
        infonce_params,
        infonce_score_jit,
        ic_use_physics,
        ic_meta_loaded,
    )
