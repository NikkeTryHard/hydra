"""0-ply search-mode evaluation path."""

from __future__ import annotations

from typing import Any

import numpy as np


def _run_0ply_mode(
    cfg: Any,
    *,
    wire_v: int,
    is_v73: bool,
    max_ev: int,
    hero_meta: dict[str, str],
    hero_ckpt_cfg: Any,
    hero_cfg: Any,
    rkops: dict[str, Any],
    sh: Any,
    dev: Any,
    ext_cfg: Any,
    eval_pool: Any,
    is_cpu: bool,
) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.config import CAND_FEAT_COLS_V73, TOK_EXT_COLS_V73
    from hydra3_tpu.eval_tpu import eval_infer_params_to_dict, pack_eval_infer_params
    from hydra3_tpu.ext.eval_ext_tpu import atomic_write_json, evaluate_ext_tpu
    from hydra3_tpu.model import forward_model
    from hydra3_tpu.safetensors_io import load_safetensors_params
    from jax import lax

    from hydra3_v8.eval_search.aivat_report import attach_search_telemetry
    from hydra3_v8.eval_search.coordinator import DesignCSearchCoordinator
    from hydra3_v8.eval_search.planning import _make_rollout_packer
    from hydra3_v8.eval_search.telemetry import SearchTelemetryAccumulator

    print(
        f"[eval-search-tpu] 0ply mode: apply_cert_bottom_0ply={bool(cfg.apply_cert_bottom_0ply)} "
        f"wire_version={wire_v}",
        flush=True,
    )
    if not cfg.apply_cert_bottom_0ply:
        summary = attach_search_telemetry(
            evaluate_ext_tpu(ext_cfg, pool=eval_pool, device=dev),
            cfg,
            SearchTelemetryAccumulator(),
            cand_rec_loops=int(hero_cfg.rec_loops),
            s2_rollout_rec_loops=int(hero_cfg.rec_loops),
        )
        if cfg.json_out:
            atomic_write_json(cfg.json_out, summary)
        return summary
    hero_p_0 = jax.device_put(
        load_safetensors_params(cfg.cand_ckpt, hero_ckpt_cfg, strict=True), sh
    )
    hero_packer_0 = _make_rollout_packer(hero_cfg, rkops)
    hero_sw_0 = jax.device_put(hero_packer_0(hero_p_0), sh) if hero_packer_0 is not None else None
    hero_inf_0 = jax.jit(lambda p, sw: pack_eval_infer_params(p, hero_cfg, sw))(hero_p_0, hero_sw_0)

    @jax.jit
    def _hero_0ply_jit(
        h_inf: Any,
        tok_u16: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        db: jax.Array,
        lc: jax.Array,
        tok_ext_u16: jax.Array | None = None,
        cand_feat_u16: jax.Array | None = None,
    ) -> dict[str, jax.Array]:
        out = forward_model(
            eval_infer_params_to_dict(h_inf),
            hero_cfg,
            lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
            tokens_ext_bf16=(
                lax.bitcast_convert_type(tok_ext_u16, jnp.bfloat16)
                if tok_ext_u16 is not None
                else None
            ),
            events_u32=ev,
            event_lens=el,
            desc_bk=db,
            cand_feat_bf16=(
                lax.bitcast_convert_type(cand_feat_u16, jnp.bfloat16)
                if cand_feat_u16 is not None
                else None
            ),
            legal_counts=lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops=rkops,
        )
        assert out.action_logits is not None
        return {"action_logits": out.action_logits.astype(jnp.float32)}

    def _actor_0ply_wrapper(
        tok: np.ndarray,
        ev: np.ndarray,
        el: np.ndarray,
        db: np.ndarray,
        lc: np.ndarray,
        tok_ext: np.ndarray | None = None,
        cand_feat: np.ndarray | None = None,
    ) -> dict[str, Any]:
        if tok_ext is not None and cand_feat is not None:
            args_d = jax.device_put((tok, ev, el, db, lc, tok_ext, cand_feat), sh)
            return _hero_0ply_jit(hero_inf_0, *args_d)
        tok_d, ev_d, el_d, db_d, lc_d = jax.device_put((tok, ev, el, db, lc), sh)
        return _hero_0ply_jit(hero_inf_0, tok_d, ev_d, el_d, db_d, lc_d)

    if not is_cpu:
        for bi in ext_cfg.resolve_buckets(cfg.cohort_batch):
            w_raw: tuple[np.ndarray, ...] = (
                np.zeros((bi, 39, 128), dtype=np.uint16),
                np.zeros((bi, max_ev), dtype=np.uint32),
                np.zeros((bi,), dtype=np.int32),
                np.full((bi, 32, 16), -1, dtype=np.int8),
                np.ones((bi,), dtype=np.int32),
            )
            if is_v73:
                w_raw = w_raw + (
                    np.zeros((bi, 39, TOK_EXT_COLS_V73), dtype=np.uint16),
                    np.zeros((bi, 32, CAND_FEAT_COLS_V73), dtype=np.uint16),
                )
            w_args = jax.device_put(w_raw, sh)
            jax.block_until_ready(_hero_0ply_jit(hero_inf_0, *w_args))

    coord_0 = DesignCSearchCoordinator(cfg, actor_forward_fn=_actor_0ply_wrapper, sharding=sh)
    replay_on = bool(str(cfg.dump_replays_out).strip()) and int(cfg.dump_replays_games) > 0
    coord_0.record_debug_meta = replay_on

    def _hero_0ply_selector(_cohort_idx: int, prep: dict[str, Any]) -> np.ndarray:
        n_hero = int(prep.get("n_hero", 0))
        lc_hero = np.array(prep["hero_legal_counts"], dtype=np.int32, copy=True)
        if n_hero < lc_hero.shape[0]:
            lc_hero[n_hero:] = 0
        chosen = coord_0.select_actions(
            np.asarray(prep["hero_tok_pad128_u16"]),
            np.asarray(prep["hero_events_u32"]),
            np.asarray(prep["hero_event_lens"], dtype=np.int32),
            np.asarray(prep["hero_desc_bk"]),
            lc_hero,
            game_indices=np.arange(int(lc_hero.shape[0]), dtype=np.int32),
            tok_ext_u16=(
                np.asarray(prep["hero_tok_ext_u16"]) if "hero_tok_ext_u16" in prep else None
            ),
            cand_feat_u16=(
                np.asarray(prep["hero_cand_feat_u16"]) if "hero_cand_feat_u16" in prep else None
            ),
        )
        return np.asarray(chosen[:n_hero], dtype=np.int32)

    summary = attach_search_telemetry(
        evaluate_ext_tpu(
            ext_cfg,
            pool=eval_pool,
            device=dev,
            hero_params_override=hero_p_0,
            hero_cfg_override=hero_ckpt_cfg,
            hero_action_selector=_hero_0ply_selector,
            replay_search_meta_fn=coord_0.pop_last_batch_debug if replay_on else None,
        ),
        cfg,
        coord_0.telemetry,
        cand_rec_loops=int(hero_cfg.rec_loops),
        s2_rollout_rec_loops=int(hero_cfg.rec_loops),
    )
    if cfg.json_out:
        atomic_write_json(cfg.json_out, summary)
    return summary
