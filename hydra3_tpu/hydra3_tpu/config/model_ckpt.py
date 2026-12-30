from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from dataclasses import replace
from typing import Any

from .constants import GRAPH_EDGE_TYPES_DIRECTED, READOUT_MODE_PER_TILE
from .model_cfg import PRESETS, V72ModelConfig
from .wire_layout import WIRE_VERSION_V8, WIRE_VERSION_V72, WIRE_VERSION_V73


def infer_preset_from_ckpt(
    keys: Collection[str],
    shapes: Mapping[str, tuple[int, ...]],
) -> str | None:
    """Infer a canonical V72ModelConfig preset name from checkpoint tensor keys and shapes."""
    stem_shape = shapes.get("stem.w")
    w_down_shape = shapes.get("layers.0.w_down")
    if not stem_shape or w_down_shape is None or len(w_down_shape) < 2:
        return None
    width = int(stem_shape[0])
    ff_dim = int(w_down_shape[1])

    key_set = set(keys)
    max_layer_idx = -1
    for k in key_set:
        if k.startswith("layers.") and k.endswith(".w_down"):
            mid = k[len("layers.") : -len(".w_down")]
            if mid.isdigit():
                max_layer_idx = max(max_layer_idx, int(mid))
    if max_layer_idx < 0:
        return None
    depth = max_layer_idx + 1

    has_ar = "attnres.q.0" in key_set
    has_gru = "event_gru.emb_table" in key_set
    has_rec = any(k.startswith(("rec.loop_emb.", "rec_pass_emb")) for k in key_set)

    if has_rec:
        if (width, depth, ff_dim) == (384, 6, 1024) and has_ar:
            return "14m_rec"
        if (width, depth, ff_dim) == (256, 4, 512) and has_ar:
            return "5m_rec"
        if (width, depth, ff_dim) == (256, 6, 512) and has_ar:
            return "5m_loop222"
        if (width, depth, ff_dim) == (384, 4, 768) and has_ar:
            return "w384_loop220"
        return None

    if (width, depth, ff_dim) == (512, 6, 1024) and has_ar:
        return "21m"
    if (width, depth, ff_dim) == (512, 8, 1024) and has_ar:
        return "27m"
    if (width, depth, ff_dim) == (384, 6, 1024):
        return "14m" if has_ar else "fast12m"
    if (width, depth, ff_dim) == (384, 8, 1024) and has_ar:
        return "18m"
    if (width, depth, ff_dim) == (640, 10, 1280) and has_ar:
        return "54m"
    if (width, depth, ff_dim) == (256, 8, 512) and has_ar:
        return "5m_d8"
    if (width, depth, ff_dim) == (256, 6, 512):
        return "5m" if has_ar else "5m_clean"
    if (width, depth, ff_dim) == (256, 6, 768) and not has_ar:
        return "6m"
    if (width, depth, ff_dim) == (256, 4, 512) and not has_ar:
        return "4m" if has_gru else "4m_nogru"
    return None


def _ckpt_matches_preset(
    preset_name: str,
    key_set: set[str],
    shapes: Mapping[str, tuple[int, ...]],
    *,
    is_priv_qcritic: bool = False,
) -> bool:
    """Return True iff `preset_name` matches checkpoint `stem.w`, `layers.0.w_down`, depth, and AttnRes queries."""
    if preset_name not in PRESETS:
        return False
    stem_shape = shapes.get("stem.w")
    w_down_shape = shapes.get("layers.0.w_down")
    if not stem_shape or w_down_shape is None or len(w_down_shape) < 2:
        return False
    max_layer_idx = -1
    ar_q_count = 0
    for k in key_set:
        if k.startswith("layers.") and k.endswith(".w_down"):
            mid = k[len("layers.") : -len(".w_down")]
            if mid.isdigit():
                max_layer_idx = max(max_layer_idx, int(mid))
        elif k.startswith("attnres.q.") and k[len("attnres.q.") :].isdigit():
            ar_q_count += 1
    if max_layer_idx < 0:
        return False
    cand = V72ModelConfig.from_preset(preset_name, is_priv_qcritic=is_priv_qcritic)
    if int(stem_shape[0]) != cand.width or int(w_down_shape[1]) != cand.ff_dim:
        return False
    if (max_layer_idx + 1) != cand.depth:
        return False
    expected_ar_q = cand.num_attnres_queries if cand.enable_attn_res else 0
    return ar_q_count == expected_ar_q


def infer_model_cfg_from_ckpt(
    keys: Collection[str],
    shapes: Mapping[str, tuple[int, ...]],
    *,
    preset: str = "auto",
    is_priv_qcritic: bool = False,
    wire_version: int | None = None,
    enable_s3_equiv: bool | None = None,
    enable_qboost_4seat: bool | None = None,
    critic_perm24: bool | None = None,
    critic_assign4x4: bool | None = None,
    retro_event_pool: bool | None = None,
    retro_event_residual: bool | None = None,
    enable_scorer_pre_rmsnorm: bool | None = None,
    scorer_fp32_head: bool | None = None,
    enable_graph_bias: bool = True,
    metadata: Mapping[str, Any] | None = None,
) -> V72ModelConfig:
    """Reconstruct a complete `V72ModelConfig` from checkpoint keys, tensor shapes, and metadata."""
    key_set = set(keys)
    preset_norm = str(preset).strip()
    explicit_preset = preset_norm not in ("", "auto")
    if not explicit_preset:
        meta_arch = str(metadata.get("arch", "")).strip() if metadata is not None else ""
        if meta_arch and _ckpt_matches_preset(
            meta_arch, key_set, shapes, is_priv_qcritic=is_priv_qcritic
        ):
            preset_eff = meta_arch
        else:
            inferred = infer_preset_from_ckpt(key_set, shapes)
            if inferred is None:
                raise ValueError(
                    "Could not infer V72ModelConfig preset from checkpoint keys/shapes "
                    f"(stem.w={shapes.get('stem.w')!r}, layers.0.w_down={shapes.get('layers.0.w_down')!r}, "
                    f"has_ar={'attnres.q.0' in key_set}, has_gru={'event_gru.emb_table' in key_set}); "
                    "pass an explicit preset name."
                )
            preset_eff = inferred
    else:
        preset_eff = preset_norm

    has_gru = "event_gru.emb_table" in key_set
    has_ar = "attnres.q.0" in key_set
    if wire_version is not None:
        wire_v = int(wire_version)
    else:
        meta_wv_raw = (
            str(metadata.get("wire_version", "") or "").strip() if metadata is not None else ""
        )
        has_v73_scorer_keys = (
            ("scorer.w_cand_feat" in key_set)
            or ("scorer.w_hero_seat" in key_set)
            or ("scorer.chi_geom_emb" in key_set)
        )
        has_stem_ext = "stem.w_ext" in key_set
        if has_v73_scorer_keys:
            wire_v = WIRE_VERSION_V73
        elif has_stem_ext:
            wire_v = WIRE_VERSION_V73 if meta_wv_raw == str(WIRE_VERSION_V73) else WIRE_VERSION_V8
        elif meta_wv_raw.isdigit() and int(meta_wv_raw) in (
            WIRE_VERSION_V72,
            WIRE_VERSION_V73,
            WIRE_VERSION_V8,
        ):
            wire_v = int(meta_wv_raw)
        else:
            wire_v = WIRE_VERSION_V72
    bg_sh = shapes.get("layers.0.b_graph")
    directed_gb = bool(
        bg_sh is not None and len(bg_sh) >= 2 and int(bg_sh[-1]) == GRAPH_EDGE_TYPES_DIRECTED
    )
    has_bm = "stem.bm_in" in key_set
    has_cd = "scorer.w_cand_direct" in key_set
    qb4 = (
        bool(enable_qboost_4seat)
        if enable_qboost_4seat is not None
        else ("scorer.w_q_rank4_opp" in key_set)
    )
    has_perm24_key = "critic.w_perm24" in key_set
    meta_perm24 = metadata is not None and str(
        metadata.get("critic_perm24", "")
    ).strip().lower() in ("1", "true", "yes")
    perm24_eff = (
        bool(critic_perm24)
        if critic_perm24 is not None
        else bool(has_perm24_key or (is_priv_qcritic and meta_perm24))
    )
    meta_assign4x4 = metadata is not None and str(
        metadata.get("critic_assign4x4", "")
    ).strip().lower() in ("1", "true", "yes")
    assign4x4_eff = (
        bool(critic_assign4x4)
        if critic_assign4x4 is not None
        else bool(is_priv_qcritic and meta_assign4x4)
    )
    s3_eq_override: bool | None
    if enable_s3_equiv is not None:
        s3_eq_override = bool(enable_s3_equiv)
    elif metadata is not None and "enable_s3_equiv" in metadata:
        s3_eq_override = str(metadata.get("enable_s3_equiv", "")).strip().lower() in (
            "1",
            "true",
            "yes",
        )
    else:
        s3_eq_override = None

    retro_override: bool | None
    if retro_event_pool is not None:
        retro_override = bool(retro_event_pool)
    elif metadata is not None and "retro_event_pool" in metadata:
        retro_override = str(metadata.get("retro_event_pool", "")).strip().lower() in (
            "1",
            "true",
            "yes",
        )
    else:
        retro_override = None

    has_retro_res_keys = ("event_gru.retro_alpha" in key_set) or ("event_gru.w_censor" in key_set)
    retro_res_override: bool | None
    if retro_event_residual is not None:
        retro_res_override = bool(retro_event_residual)
    elif has_retro_res_keys:
        retro_res_override = True
    elif metadata is not None and "retro_event_residual" in metadata:
        retro_res_override = str(metadata.get("retro_event_residual", "")).strip().lower() in (
            "1",
            "true",
            "yes",
        )
    else:
        retro_res_override = None

    base = V72ModelConfig.from_preset(
        preset_eff,
        is_priv_qcritic=is_priv_qcritic,
        enable_qboost_4seat=qb4,
        enable_graph_bias=enable_graph_bias,
        wire_version=wire_v,
        critic_perm24=perm24_eff,
        critic_assign4x4=assign4x4_eff,
    )
    overrides: dict[str, Any] = {}
    if base.enable_event_gru != has_gru:
        overrides["enable_event_gru"] = has_gru
    if explicit_preset and (not has_ar) and base.enable_attn_res:
        overrides["enable_attn_res"] = False
    if s3_eq_override is not None and base.enable_s3_equiv != s3_eq_override:
        overrides["enable_s3_equiv"] = s3_eq_override
    if retro_override is not None and base.retro_event_pool != retro_override:
        overrides["retro_event_pool"] = retro_override
    if retro_res_override is not None and base.retro_event_residual != retro_res_override:
        overrides["retro_event_residual"] = retro_res_override
    if base.directed_graph_bias != directed_gb:
        overrides["directed_graph_bias"] = directed_gb
    if base.enable_boardmix != has_bm:
        overrides["enable_boardmix"] = has_bm
    if base.enable_cand_direct != has_cd:
        overrides["enable_cand_direct"] = has_cd
    meta_rm = str(metadata.get("readout_mode", "")).strip().lower() if metadata is not None else ""
    if (not is_priv_qcritic) and (
        ("readout.w_tile" in key_set) or (meta_rm == READOUT_MODE_PER_TILE)
    ):
        overrides["readout_mode"] = READOUT_MODE_PER_TILE
        wt_sh = shapes.get("readout.w_tile")
        if wt_sh is not None and len(wt_sh) >= 1:
            overrides["readout_tile_slots"] = int(wt_sh[0])
        elif metadata is not None:
            raw_rts = str(metadata.get("readout_tile_slots", "")).strip()
            if raw_rts.isdigit():
                overrides["readout_tile_slots"] = int(raw_rts)
    has_untie_norms = any(k.startswith("rec.exec.1.") for k in key_set)
    if base.rec_core_len > 0 and base.rec_loops > 1 and base.untie_loop_norms != has_untie_norms:
        overrides["untie_loop_norms"] = has_untie_norms
    if metadata is not None:
        raw_max_src = str(metadata.get("attnres_max_sources", "")).strip()
        if raw_max_src.isdigit():
            ms_i = int(raw_max_src)
            if ms_i >= 2 and base.attnres_max_sources != ms_i:
                overrides["attnres_max_sources"] = ms_i
        if "pin_prelude_attnres" in metadata:
            pin_b = str(metadata.get("pin_prelude_attnres", "")).strip().lower() in (
                "1",
                "true",
                "yes",
            )
            if base.pin_prelude_attnres != pin_b:
                overrides["pin_prelude_attnres"] = pin_b
        if "untie_loop_norms" in metadata and not has_untie_norms:
            un_b = str(metadata.get("untie_loop_norms", "")).strip().lower() in (
                "1",
                "true",
                "yes",
            )
            if not un_b and base.untie_loop_norms:
                overrides["untie_loop_norms"] = False
        if "logit_softcap" in metadata:
            raw_sc = str(metadata.get("logit_softcap", "")).strip()
            if raw_sc:
                try:
                    sc_f = float(raw_sc)
                except ValueError:
                    sc_f = None
                if (
                    sc_f is not None
                    and math.isfinite(sc_f)
                    and sc_f >= 0.0
                    and abs(float(base.logit_softcap) - sc_f) > 1.0e-9
                ):
                    overrides["logit_softcap"] = sc_f
    eff_per_tile = (not is_priv_qcritic) and (
        overrides.get("readout_mode", base.readout_mode) == READOUT_MODE_PER_TILE
    )
    if enable_scorer_pre_rmsnorm is not None:
        pre_rms_eff = bool(enable_scorer_pre_rmsnorm)
        if base.enable_scorer_pre_rmsnorm != pre_rms_eff:
            overrides["enable_scorer_pre_rmsnorm"] = pre_rms_eff
    elif metadata is not None and (
        "enable_scorer_pre_rmsnorm" in metadata or "scorer_pre_rmsnorm" in metadata
    ):
        raw_pre_rms = metadata.get(
            "enable_scorer_pre_rmsnorm", metadata.get("scorer_pre_rmsnorm", "")
        )
        pre_rms_b = str(raw_pre_rms).strip().lower() in (
            "1",
            "true",
            "yes",
        )
        if eff_per_tile:
            pre_rms_b = False
        if base.enable_scorer_pre_rmsnorm != pre_rms_b:
            overrides["enable_scorer_pre_rmsnorm"] = pre_rms_b
    elif eff_per_tile and base.enable_scorer_pre_rmsnorm:
        overrides["enable_scorer_pre_rmsnorm"] = False

    if scorer_fp32_head is not None:
        fp32_head_eff = False if is_priv_qcritic else bool(scorer_fp32_head)
        if base.scorer_fp32_head != fp32_head_eff:
            overrides["scorer_fp32_head"] = fp32_head_eff
    elif metadata is not None and "scorer_fp32_head" in metadata:
        fp32_head_b = str(metadata.get("scorer_fp32_head", "")).strip().lower() in (
            "1",
            "true",
            "yes",
        )
        if is_priv_qcritic or eff_per_tile:
            fp32_head_b = False
        if base.scorer_fp32_head != fp32_head_b:
            overrides["scorer_fp32_head"] = fp32_head_b
    elif (is_priv_qcritic or eff_per_tile) and base.scorer_fp32_head:
        overrides["scorer_fp32_head"] = False
    return replace(base, **overrides) if overrides else base
