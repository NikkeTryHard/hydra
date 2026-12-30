from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np

from ..config import EVENT_CONV_KERNEL, EVENT_DIM, V72ModelConfig
from ..s3_symmetry import project_s3_equiv_params
from .specs import (
    _OPTIONAL_DRAW_CV37_KEYS,
    _OPTIONAL_READING_HEAD_KEYS,
    _OPTIONAL_V73_WIRE_KEYS,
    CAND_DIRECT_KEY,
    ParamsDict,
    _initial_draw_cv37_array,
    _initial_reading_head_array,
    actor_q_pub_rank4_param_specs,
    cand_target_param_specs,
    draw_cv37_param_specs,
    expected_param_specs,
    reading_head_param_specs,
    v73_wire_param_specs,
)


def init_model_params(
    cfg: V72ModelConfig,
    seed: int = 42,
    *,
    include_reading_heads: bool = False,
    include_cand_target_head: bool = False,
    zero_init_v73: bool = True,
) -> ParamsDict:
    """Initialize FP32 master parameters matching allocate_and_init in v72_model_params.cu:481-527."""
    rng = np.random.default_rng(seed)
    specs = expected_param_specs(
        cfg,
        include_reading_heads=include_reading_heads,
        include_cand_target_head=include_cand_target_head,
    )
    eff_d = cfg.eff_depth
    W = cfg.width
    F = cfg.ff_dim
    res_scale = 1.0 / math.sqrt(2.0 * float(eff_d))

    out: dict[str, np.ndarray] = {}
    for key, shape in specs.items():
        if (
            key.endswith(".gamma")
            or ".gamma_" in key
            or key in ("stem.bm_g0", "stem.bm_g1", "stem.bm_g2", "stem.bm_g3")
        ):
            arr = np.ones(shape, dtype=np.float32)
        elif key in _OPTIONAL_READING_HEAD_KEYS:
            arr = _initial_reading_head_array(key, shape)
        elif key in _OPTIONAL_DRAW_CV37_KEYS:
            arr = _initial_draw_cv37_array(key, shape, rng)
        elif (
            key.endswith(
                (
                    ".b",
                    ".b_mid",
                    ".b_out",
                    ".b_in",
                    ".b_rank4",
                    ".b_perm24",
                    ".b_hlgauss",
                    ".b_q_rank4",
                    ".b_q_rank4_opp",
                    ".b_q_pub_rank4",
                    ".dw1_b",
                    ".dw2_b",
                    ".gru_bx",
                    ".gru_bh",
                    ".b_graph",
                    ".b1_bias",
                    ".b_b2_wait",
                    ".b_b2_danger",
                    ".b_tile",
                    ".b_glob",
                )
            )
            or key.startswith(("attnres.q.", "rec.loop_emb."))
            or key
            in (
                "scorer.w_q_rank4",
                "scorer.w_q_rank4_opp",
                "scorer.w_q_pub_rank4",
                "critic.w_perm24",
                "stem.bm_ext",
                "stem.bm_out",
                CAND_DIRECT_KEY,
                "cand_target.w",
                "cand_target.b",
                "event_gru.retro_alpha",
                "event_gru.w_censor",
            )
            or (zero_init_v73 and key in _OPTIONAL_V73_WIRE_KEYS)
            or (key == "scorer.w_out" and cfg.is_priv_qcritic)
        ):
            arr = np.zeros(shape, dtype=np.float32)
        elif key in ("stem.bm_dw0", "stem.bm_dw1", "stem.bm_dw2", "stem.bm_dw3"):
            arr = rng.normal(0.0, 0.1, size=shape).astype(np.float32)
            arr[1, :] += np.float32(1.0)
        elif key == "stem.w_ext":
            # Native Gen-0 scratch init matching concatenated stem.w variance (1 / sqrt(wire + ext)).
            std = 1.0 / math.sqrt(float(cfg.wire_width + cfg.tok_ext_cols))
            arr = rng.normal(0.0, std, size=shape).astype(np.float32)
        elif key == "scorer.chi_geom_emb":
            # Native Gen-0 scratch init matching scorer.kind_emb / edit_cnt_emb (std = 0.02).
            arr = rng.normal(0.0, 0.02, size=shape).astype(np.float32)
        elif key == "scorer.w_cand_feat":
            # Native Gen-0 scratch init balanced against O(1) 16-col cand_feat inputs (0.25 / sqrt(16)).
            std = 0.25 / math.sqrt(float(cfg.cand_feat_cols))
            arr = rng.normal(0.0, std, size=shape).astype(np.float32)
        elif key in ("critic.alpha_sb1", "critic.alpha_sb2"):
            arr = np.full(shape, 0.1, dtype=np.float32)
        elif key in ("event_gru.dw1_w", "event_gru.dw2_w"):
            # Causal-Dirac init (v7.2.1): N(0, 0.08) across k=0..4 plus +sqrt(2) on newest tap k=4.
            # Breaks Kaiming sqrt(2/5)'s 99.3% AdamW freeze while avoiding double-SiLU attenuation.
            arr = rng.normal(0.0, 0.08, size=shape).astype(np.float32)
            arr[EVENT_CONV_KERNEL - 1, :] += np.float32(math.sqrt(2.0))
        elif key in ("event_gru.gru_wx", "event_gru.gru_wh"):
            # True fan_in = EVENT_DIM (128), not fan_out (384)
            std = 1.0 / math.sqrt(float(EVENT_DIM))
            arr = rng.normal(0.0, std, size=shape).astype(np.float32)
        elif key == "event_gru.w_out_proj":
            std = res_scale / math.sqrt(2.0 * EVENT_DIM)
            arr = rng.normal(0.0, std, size=shape).astype(np.float32)
        elif key.endswith(".w_o"):
            std = res_scale / math.sqrt(W)
            arr = rng.normal(0.0, std, size=shape).astype(np.float32)
        elif key.endswith(".w_down"):
            std = res_scale / math.sqrt(F)
            arr = rng.normal(0.0, std, size=shape).astype(np.float32)
        elif key == "scorer.w_tile_edit":
            std = 0.25 / math.sqrt(W)
            arr = rng.normal(0.0, std, size=shape).astype(np.float32)
        elif key in ("scorer.w_out", "readout.w_tile", "readout.w_glob"):
            # Near-uniform PPO small output-head init (std = 0.02, matching CUDA v72_model_params.cu).
            arr = rng.normal(0.0, 0.02, size=shape).astype(np.float32)
        elif len(shape) == 2:
            fan_in = shape[1]
            std = 1.0 / math.sqrt(float(fan_in))
            arr = rng.normal(0.0, std, size=shape).astype(np.float32)
        else:
            # 1D embeddings (null_prim, null_seat, edit_red_emb)
            arr = rng.normal(0.0, 0.02, size=shape).astype(np.float32)
        out[key] = arr

    # SimBaV2 unit-sphere row L2 normalization at scratch init (before copying to EMA), matching CUDA.
    eps = float(cfg.rms_eps)
    for sb_key in ("critic.w_sb1", "critic.w_sb2"):
        if sb_key in out:
            w_sb = out[sb_key]
            row_inv = 1.0 / np.sqrt(np.sum(w_sb * w_sb, axis=-1, keepdims=True) + eps)
            out[sb_key] = (w_sb * row_inv).astype(np.float32)

    res = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in out.items()}
    if cfg.enable_s3_equiv:
        res = project_s3_equiv_params(res)
    return res


def ensure_cand_target_params(params: ParamsDict, cfg: V72ModelConfig) -> ParamsDict:
    """Return a shallow copy of Actor params with zero-init CandTarget aux head ensured.

    Existing `cand_target.*` tensors are shape-verified and preserved untouched; missing
    tensors are initialized to exact float32 zeros (`max|Delta policy_logit| == 0.0`).
    """
    if cfg.is_priv_qcritic:
        raise ValueError(
            "ensure_cand_target_params requires an Actor config (is_priv_qcritic=False)"
        )
    out: ParamsDict = dict(params)
    for key, expected_shape in cand_target_param_specs(cfg).items():
        if key in out:
            if tuple(out[key].shape) != expected_shape:
                raise ValueError(
                    f"Shape mismatch for {key}: got {out[key].shape}, expected {expected_shape}"
                )
        else:
            out[key] = jnp.zeros(expected_shape, dtype=jnp.float32)
    return out


def ensure_actor_q_pub_rank4_params(params: ParamsDict, cfg: V72ModelConfig) -> ParamsDict:
    """Return a shallow copy of Actor params with zero-init ABC-1b Q_pub_rank4 head ensured."""
    if cfg.is_priv_qcritic:
        raise ValueError(
            "ensure_actor_q_pub_rank4_params requires an Actor config (is_priv_qcritic=False)"
        )
    out: ParamsDict = dict(params)
    for key, expected_shape in actor_q_pub_rank4_param_specs(cfg).items():
        if key in out:
            if tuple(out[key].shape) != expected_shape:
                raise ValueError(
                    f"Shape mismatch for {key}: got {out[key].shape}, expected {expected_shape}"
                )
        else:
            out[key] = jnp.zeros(expected_shape, dtype=jnp.float32)
    return out


def ensure_draw_cv37_params(
    params: ParamsDict,
    cfg: V72ModelConfig,
    *,
    seed: int = 20260737,
) -> ParamsDict:
    """Return a shallow copy of PrivQ params with zero-output DrawCV-37 head ensured."""
    if not cfg.is_priv_qcritic:
        raise ValueError("ensure_draw_cv37_params requires a PrivQ config (is_priv_qcritic=True)")
    out: ParamsDict = dict(params)
    rng = np.random.default_rng(seed)
    for key, expected_shape in draw_cv37_param_specs(cfg).items():
        if key in out:
            if tuple(out[key].shape) != expected_shape:
                raise ValueError(
                    f"Shape mismatch for {key}: got {out[key].shape}, expected {expected_shape}"
                )
        else:
            out[key] = jnp.asarray(
                _initial_draw_cv37_array(key, expected_shape, rng), dtype=jnp.float32
            )
    return out


def ensure_reading_head_params(params: ParamsDict, cfg: V72ModelConfig) -> ParamsDict:
    """Return a shallow copy of Actor params with ReadingTarget heads ensured.

    Existing `reading.*` tensors (e.g. from a resumed 119-key checkpoint) are shape-verified and
    preserved untouched; missing `reading.w_*` tensors are initialized to exact float32 zeros
    (`max|Delta policy_logit| == 0.0` and zero initial trunk gradient at Gen 0) and missing
    `reading.b_*` tensors are initialized to empirical `logit(p_prior)` biases.
    """
    if cfg.is_priv_qcritic:
        raise ValueError(
            "ensure_reading_head_params requires an Actor config (is_priv_qcritic=False)"
        )
    out: ParamsDict = dict(params)
    for key, expected_shape in reading_head_param_specs(cfg).items():
        if key in out:
            if tuple(out[key].shape) != expected_shape:
                raise ValueError(
                    f"Shape mismatch for {key}: got {out[key].shape}, expected {expected_shape}"
                )
        else:
            out[key] = jnp.asarray(
                _initial_reading_head_array(key, expected_shape), dtype=jnp.float32
            )
    return out


def ensure_v73_wire_params(params: ParamsDict, cfg: V72ModelConfig) -> ParamsDict:
    """Return a shallow copy of Actor or PrivQ params with exact zero-init v7.3 wire tensors ensured.

    Existing v7.3 tensors (`stem.w_ext`, `scorer.w_hero_seat`, `scorer.chi_geom_emb`,
    `scorer.w_cand_feat`) are shape-verified and preserved untouched; missing tensors are
    initialized to exact float32 zeros so upgrading a `wire_v6` checkpoint gives exact
    `max|Delta logit| == 0.0` at Gen 0. No-op when `cfg.wire_version < 7`.
    """
    out: ParamsDict = dict(params)
    for key, expected_shape in v73_wire_param_specs(cfg).items():
        if key in out:
            if tuple(out[key].shape) != expected_shape:
                raise ValueError(
                    f"Shape mismatch for {key}: got {out[key].shape}, expected {expected_shape}"
                )
        else:
            out[key] = jnp.zeros(expected_shape, dtype=jnp.float32)
    return out


def ensure_retro_residual_params(params: ParamsDict, cfg: V72ModelConfig) -> ParamsDict:
    """Return a shallow copy of params with zero-init `retro_alpha` / `w_censor` ensured.

    Existing `event_gru.retro_alpha` / `event_gru.w_censor` tensors are shape-verified and
    preserved untouched; missing tensors are initialized to exact float32 zeros so upgrading a
    non-residual checkpoint gives exact `max|Delta logit| == 0.0` at step 0. No-op when
    `not (cfg.enable_event_gru and cfg.retro_event_residual)`.
    """
    out: ParamsDict = dict(params)
    if not (cfg.enable_event_gru and cfg.retro_event_residual):
        return out
    expected = {
        "event_gru.retro_alpha": (EVENT_DIM,),
        "event_gru.w_censor": (cfg.width,),
    }
    for key, expected_shape in expected.items():
        if key in out:
            if tuple(out[key].shape) != expected_shape:
                raise ValueError(
                    f"Shape mismatch for {key}: got {out[key].shape}, expected {expected_shape}"
                )
        else:
            out[key] = jnp.zeros(expected_shape, dtype=jnp.float32)
    return out


_PRIVQ_SKIP_FROM_ACTOR_KEYS: frozenset[str] = frozenset(
    (
        "scorer.w_out",
        "scorer.b_out",
        "scorer.w_q_rank4",
        "scorer.b_q_rank4",
        "scorer.w_q_rank4_opp",
        "scorer.b_q_rank4_opp",
    )
)


def init_privq_from_actor(
    actor_params: ParamsDict,
    privq_cfg: V72ModelConfig,
    *,
    actor_cfg: V72ModelConfig | None = None,
    seed: int = 42,
) -> ParamsDict:
    """Warm-start PrivQCritic from Actor params when architectures match; else return fresh init."""
    if not privq_cfg.is_priv_qcritic:
        raise ValueError("init_privq_from_actor requires privq_cfg.is_priv_qcritic=True")
    dst = init_model_params(privq_cfg, seed=seed)
    if actor_cfg is not None:
        if (
            actor_cfg.width != privq_cfg.width
            or actor_cfg.depth != privq_cfg.depth
            or actor_cfg.heads != privq_cfg.heads
            or actor_cfg.ff_dim != privq_cfg.ff_dim
            or actor_cfg.enable_event_gru != privq_cfg.enable_event_gru
            or actor_cfg.enable_graph_bias != privq_cfg.enable_graph_bias
            or actor_cfg.enable_attn_res != privq_cfg.enable_attn_res
            or actor_cfg.rec_core_start != privq_cfg.rec_core_start
            or actor_cfg.rec_core_len != privq_cfg.rec_core_len
            or actor_cfg.rec_loops != privq_cfg.rec_loops
            or actor_cfg.untie_loop_norms != privq_cfg.untie_loop_norms
            or actor_cfg.attnres_max_sources != privq_cfg.attnres_max_sources
            or actor_cfg.pin_prelude_attnres != privq_cfg.pin_prelude_attnres
        ):
            return dst
    else:
        # Infer architecture compatibility directly from actor parameter shapes/keys.
        stem_w = actor_params.get("stem.w")
        if stem_w is None or stem_w.ndim != 2 or int(stem_w.shape[0]) != privq_cfg.width:
            return dst
        w_down0 = actor_params.get("layers.0.w_down")
        if (
            w_down0 is None
            or w_down0.ndim != 2
            or int(w_down0.shape[0]) != privq_cfg.width
            or int(w_down0.shape[1]) != privq_cfg.ff_dim
        ):
            return dst
        bg0 = actor_params.get("layers.0.b_graph")
        if privq_cfg.enable_graph_bias != (bg0 is not None):
            return dst
        if bg0 is not None and (bg0.ndim < 2 or int(bg0.shape[0]) != privq_cfg.heads):
            return dst
        max_l = -1
        ar_q_cnt = 0
        for k in actor_params:
            if k.startswith("layers.") and k.endswith(".w_down"):
                mid = k[len("layers.") : -len(".w_down")]
                if mid.isdigit():
                    max_l = max(max_l, int(mid))
            elif k.startswith("attnres.q.") and k[len("attnres.q.") :].isdigit():
                ar_q_cnt += 1
        if (max_l + 1) != privq_cfg.depth:
            return dst
        if ("event_gru.emb_table" in actor_params) != privq_cfg.enable_event_gru:
            return dst
        if ("attnres.q.0" in actor_params) != privq_cfg.enable_attn_res:
            return dst
        if privq_cfg.enable_attn_res and ar_q_cnt != privq_cfg.num_attnres_queries:
            return dst
        privq_has_rec = privq_cfg.rec_core_len > 0 and privq_cfg.rec_loops > 1
        actor_has_rec = any(k.startswith("rec.loop_emb.") for k in actor_params)
        if actor_has_rec != privq_has_rec:
            return dst
        actor_has_untie = any(k.startswith("rec.exec.1.") for k in actor_params)
        if actor_has_untie != (privq_has_rec and privq_cfg.untie_loop_norms):
            return dst

    for key, dst_arr in list(dst.items()):
        if key in _PRIVQ_SKIP_FROM_ACTOR_KEYS or key not in actor_params:
            continue
        src_arr = actor_params[key]
        if key in ("stem.w", "stem.bm_in"):
            if (
                src_arr.ndim != 2
                or src_arr.shape[0] != dst_arr.shape[0]
                or src_arr.shape[1] > dst_arr.shape[1]
            ):
                raise ValueError(
                    f"init_privq_from_actor {key} shape mismatch: actor={src_arr.shape}, privq={dst_arr.shape}"
                )
            w_new = jnp.zeros(dst_arr.shape, dtype=jnp.float32)
            w_new = w_new.at[:, : src_arr.shape[1]].set(src_arr.astype(jnp.float32))
            dst[key] = w_new
        elif tuple(src_arr.shape) == tuple(dst_arr.shape):
            dst[key] = jnp.array(src_arr, dtype=jnp.float32, copy=True)
    return dst
