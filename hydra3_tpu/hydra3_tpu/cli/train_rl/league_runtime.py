"""Dynamic PFSP league pool and immutable Gen-0 eval-reference setup for v7.2 RL."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from hydra3_tpu.cli.train_rl.ckpt_resume import (
    _infer_ckpt_model_cfg,
    _validate_league_anchor_cfg_compat,
)
from hydra3_tpu.cli.train_rl.config_resolve import _build_ckpt_metadata, _cfg_meta_flags
from hydra3_tpu.cli.train_rl.io_utils import (
    _link_or_copy_atomic,
    _sha256_file,
    parse_league_opp_weights,
)
from hydra3_tpu.cli.train_rl.league import (
    _evict_league_slot_stats,
    _extract_style4_from_metadata,
)
from hydra3_tpu.cli.train_rl.model_setup import ModelArtifacts
from hydra3_tpu.cli.train_rl.startup import StartupState
from hydra3_tpu.config import V72ModelConfig, V72RlConfig
from hydra3_tpu.safetensors_io import (
    CAND_TARGET_KEYS,
    READING_HEAD_KEYS,
    compute_canary_logit_hash,
    ensure_cand_target_params,
    ensure_reading_head_params,
    load_safetensors_metadata,
    load_safetensors_params,
    params_to_numpy_f32,
    save_safetensors_numpy,
)


@dataclass
class LeagueRuntime:
    """Mutable league pool, eval reference, and per-slot PFSP statistics."""

    best_s1_pl120: float
    static_league_opp_weights: np.ndarray | None
    has_external_anchor: bool
    eval_ref_root_path: Path
    eval_ref_is_gen0_random: bool
    eval_ref_cfg: V72ModelConfig
    eval_ref_label: str
    s1_ref: Any
    s1_ref_raw: dict[str, Any]
    league_enabled: bool
    pin_init_anchor: bool
    league_pool: list[dict[str, Any]]
    league_ckpt_paths: list[str]
    n_pinned_anchors: int
    eff_anchor_weight: float
    eff_league_max_pool: int
    league_slot_pl_sum: list[float]
    league_slot_eff_n: list[float]
    league_slot_games: list[float]
    league_slot_target_g: list[float]
    league_slot_style4: list[list[float]]


def setup_league_runtime(
    startup: StartupState,
    model: ModelArtifacts,
    rl_cfg: V72RlConfig,
    *,
    actor_b2_meta: dict[str, Any],
    resolved_opt: str,
) -> LeagueRuntime:
    """Load/build the frozen league pool and immutable eval-reference checkpoint."""
    args = startup.args
    actor_cfg = startup.actor_cfg
    ap = model.ap
    backend = startup.backend
    dev = startup.dev
    do_new_stage_reset = startup.do_new_stage_reset
    from_scratch = startup.from_scratch
    git_sha = startup.git_sha
    league_dir = startup.league_dir
    league_mix = startup.league_mix
    out_dir = startup.out_dir
    resumed_bundle_dir = startup.resumed_bundle_dir
    resumed_eval_ref_label = startup.resumed_eval_ref_label
    resumed_eval_ref_path = startup.resumed_eval_ref_path
    resumed_from_root = startup.resumed_from_root
    resumed_league_paths = startup.resumed_league_paths
    resumed_league_slot_eff_n = startup.resumed_league_slot_eff_n
    resumed_league_slot_games = startup.resumed_league_slot_games
    resumed_league_slot_pl_sum = startup.resumed_league_slot_pl_sum
    resumed_league_slot_style4 = startup.resumed_league_slot_style4
    resumed_league_slot_target_g = startup.resumed_league_slot_target_g
    resumed_verified_paths = startup.resumed_verified_paths
    use_muon = startup.use_muon
    wire_version = startup.wire_version
    best_s1_pl120 = startup.best_s1_pl120
    _actor_b2_meta = actor_b2_meta
    extra_anchor_paths = [tok.strip() for tok in str(args.league_ckpts).split(",") if tok.strip()]
    static_league_opp_weights_list = parse_league_opp_weights(
        args.league_opp_weights,
        args.league_ckpts,
        league_ckpt=args.league_ckpt,
    )
    static_league_opp_weights: np.ndarray | None = (
        np.asarray(static_league_opp_weights_list, dtype=np.float64)
        if static_league_opp_weights_list is not None
        else None
    )
    all_external_anchors: list[str] = []
    if args.league_ckpt:
        all_external_anchors.append(str(args.league_ckpt).strip())
    for p_anc in extra_anchor_paths:
        if p_anc not in all_external_anchors:
            all_external_anchors.append(p_anc)
    has_external_anchor = bool(all_external_anchors)
    eval_ref_root_path = out_dir / "eval_ref.safetensors"
    eval_ref_is_gen0_random = False
    eval_ref_cfg: V72ModelConfig = actor_cfg
    if args.eval_ref_ckpt:
        # Explicit --eval-ref-ckpt is strictly for evaluation and excluded from league_pool.
        eval_ref_src_p = Path(args.eval_ref_ckpt)
        if args.resume_dir:
            same_ref = (
                resumed_eval_ref_path is not None
                and resumed_eval_ref_path.is_file()
                and _sha256_file(eval_ref_src_p) == _sha256_file(resumed_eval_ref_path)
            )
            if not same_ref:
                best_s1_pl120 = -1.0e9
        eval_ref_cfg = _infer_ckpt_model_cfg(args.eval_ref_ckpt)
        s1_ref_raw = load_safetensors_params(args.eval_ref_ckpt, eval_ref_cfg, strict=True)
        if eval_ref_src_p.resolve() != eval_ref_root_path.resolve():
            _link_or_copy_atomic(eval_ref_src_p, eval_ref_root_path)
    elif resumed_eval_ref_path is not None:
        eval_ref_cfg = _infer_ckpt_model_cfg(resumed_eval_ref_path)
        s1_ref_raw = load_safetensors_params(resumed_eval_ref_path, eval_ref_cfg, strict=True)
        eval_ref_is_gen0_random = from_scratch and (
            str(load_safetensors_metadata(resumed_eval_ref_path).get("gen", "")) == "0"
        )
        if resumed_eval_ref_path.resolve() != eval_ref_root_path.resolve():
            _link_or_copy_atomic(resumed_eval_ref_path, eval_ref_root_path)
    elif all_external_anchors:
        eval_ref_cfg = _infer_ckpt_model_cfg(all_external_anchors[0])
        s1_ref_raw = load_safetensors_params(all_external_anchors[0], eval_ref_cfg, strict=True)
    elif args.resume_dir:
        raise FileNotFoundError(
            "[RESUME] Refusing to overwrite s1_ref with resumed trained actor.latest weights: "
            "resume_bundle/eval_ref.safetensors is missing and neither --eval-ref-ckpt nor "
            "--league-ckpt was provided."
        )
    else:
        eval_ref_is_gen0_random = from_scratch
        s1_ref_raw = jax.tree.map(jnp.copy, ap)
        eval_ref_meta = _build_ckpt_metadata(
            git_sha=git_sha,
            preset=args.preset,
            backend=backend,
            is_ema=False,
            ema_kind="eval_ref",
            gen=0,
            total_decisions=0,
            opt_mode=resolved_opt,
            use_muon=use_muon,
            privq_factorization_a=bool(args.privq_factorization_a),
            canary_hash=compute_canary_logit_hash(ap, actor_cfg),
            wire_version=wire_version,
            **_actor_b2_meta,
            **_cfg_meta_flags(actor_cfg),
        )
        save_safetensors_numpy(eval_ref_root_path, params_to_numpy_f32(ap), metadata=eval_ref_meta)
    eval_ref_label = args.eval_ref_label.strip()
    if not eval_ref_label:
        if (not args.eval_ref_ckpt) and resumed_eval_ref_label:
            eval_ref_label = resumed_eval_ref_label
        elif eval_ref_is_gen0_random:
            eval_ref_label = "gen0_ref_h2h"
        elif args.eval_ref_ckpt or (from_scratch and resumed_eval_ref_path is not None):
            eval_ref_label = "champ_h2h"
        else:
            eval_ref_label = "s1_h2h"
    s1_ref = jax.device_put(s1_ref_raw, dev)
    league_enabled = (args.frozen_league_frac > 0.0) or (
        league_mix is not None and (league_mix[1] + league_mix[2] + league_mix[3]) > 0.0
    )
    pin_init_anchor = league_enabled and (has_external_anchor or (not from_scratch))
    league_pool: list[dict[str, jax.Array]] = []
    league_ckpt_paths: list[str] = []
    league_init_style4: list[list[float]] = []
    league_inc_reading = all(k in ap for k in READING_HEAD_KEYS)
    league_inc_cand_target = all(k in ap for k in CAND_TARGET_KEYS)
    if pin_init_anchor:
        if all_external_anchors:
            for anc_p in all_external_anchors:
                _validate_league_anchor_cfg_compat(anc_p, actor_cfg)
                league_pool.append(
                    jax.device_put(
                        load_safetensors_params(
                            anc_p,
                            actor_cfg,
                            strict=True,
                            include_reading_heads=league_inc_reading,
                            include_cand_target_head=league_inc_cand_target,
                        ),
                        dev,
                    )
                )
                league_ckpt_paths.append(anc_p)
                league_init_style4.append(_extract_style4_from_metadata(anc_p))
        else:
            if eval_ref_cfg == actor_cfg:
                s1_league = s1_ref
                if league_inc_reading and not all(k in s1_league for k in READING_HEAD_KEYS):
                    s1_league = ensure_reading_head_params(s1_league, actor_cfg)
                elif (not league_inc_reading) and any(k in s1_league for k in READING_HEAD_KEYS):
                    s1_league = {k: v for k, v in s1_league.items() if k not in READING_HEAD_KEYS}
                if league_inc_cand_target and not all(k in s1_league for k in CAND_TARGET_KEYS):
                    s1_league = ensure_cand_target_params(s1_league, actor_cfg)
                elif (not league_inc_cand_target) and any(k in s1_league for k in CAND_TARGET_KEYS):
                    s1_league = {k: v for k, v in s1_league.items() if k not in CAND_TARGET_KEYS}
                if s1_league is not s1_ref:
                    s1_league = jax.device_put(s1_league, dev)
                league_pool.append(s1_league)
                league_ckpt_paths.append("")
                league_init_style4.append(_extract_style4_from_metadata(eval_ref_root_path))
            else:
                league_pool.append(jax.device_put(ap, dev))
                league_ckpt_paths.append("")
                league_init_style4.append([0.0, 0.0, 0.0, 0.0])
    n_pinned_anchors = len(league_pool)
    eff_anchor_weight = (
        float(args.league_anchor_weight)
        if float(args.league_anchor_weight) >= 0.0
        else (0.65 if n_pinned_anchors >= 2 else 0.35)
    )
    eff_league_max_pool = max(int(args.league_max_pool), n_pinned_anchors + 1)
    skipped_incompatible_snapshots = False
    if league_enabled and resumed_league_paths and static_league_opp_weights is None:
        resume_iter = (
            resumed_league_paths[n_pinned_anchors:] if pin_init_anchor else resumed_league_paths
        )
        for lp_str in resume_iter:
            if not lp_str or len(league_pool) >= eff_league_max_pool:
                continue
            lp_raw = Path(lp_str)
            lp_key = f"league/{lp_raw.name}"
            lp_cand: Path | None = None
            if lp_str in resumed_verified_paths:
                lp_cand = resumed_verified_paths[lp_str]
            elif lp_key in resumed_verified_paths:
                lp_cand = resumed_verified_paths[lp_key]
            elif not lp_raw.is_absolute():
                for base in (resumed_bundle_dir, resumed_from_root, out_dir):
                    if base is not None and (base / lp_raw).exists():
                        lp_cand = base / lp_raw
                        break
            elif lp_raw.exists():
                lp_cand = lp_raw
            if lp_cand is None or not lp_cand.exists():
                continue
            try:
                _validate_league_anchor_cfg_compat(
                    lp_cand, actor_cfg, label="resumed league snapshot"
                )
            except ValueError as exc:
                if do_new_stage_reset:
                    skipped_incompatible_snapshots = True
                    print(
                        f"[LEAGUE][NEW-STAGE] Skipping incompatible snapshot {lp_cand}: {exc}",
                        flush=True,
                    )
                    continue
                raise
            dst_lp = league_dir / lp_cand.name
            if lp_cand.resolve() != dst_lp.resolve():
                _link_or_copy_atomic(lp_cand, dst_lp)
            league_pool.append(
                jax.device_put(
                    load_safetensors_params(
                        dst_lp,
                        actor_cfg,
                        strict=True,
                        include_reading_heads=league_inc_reading,
                        include_cand_target_head=league_inc_cand_target,
                    ),
                    dev,
                )
            )
            try:
                rel_lp = str(dst_lp.resolve().relative_to(out_dir.resolve()))
            except ValueError:
                rel_lp = f"league/{dst_lp.name}"
            league_ckpt_paths.append(rel_lp)
            league_init_style4.append(_extract_style4_from_metadata(dst_lp))

    if static_league_opp_weights is not None:
        w_fmt = ", ".join(f"{float(w):.6f}" for w in static_league_opp_weights)
        print(
            f"[league] static --league-opp-weights active: [{w_fmt}] "
            f"(n={len(static_league_opp_weights)}, league_enabled={league_enabled})",
            flush=True,
        )

    n_lp_init = len(league_pool)
    if (
        (not skipped_incompatible_snapshots)
        and len(resumed_league_slot_pl_sum) == n_lp_init
        and len(resumed_league_slot_games) == n_lp_init
    ):
        league_slot_pl_sum: list[float] = [float(x) for x in resumed_league_slot_pl_sum]
        league_slot_games: list[float] = [float(x) for x in resumed_league_slot_games]
        league_slot_eff_n: list[float] = (
            [float(x) for x in resumed_league_slot_eff_n]
            if len(resumed_league_slot_eff_n) == n_lp_init
            else [float(g) for g in league_slot_games]
        )
    else:
        league_slot_pl_sum = [0.0] * n_lp_init
        league_slot_eff_n = [0.0] * n_lp_init
        league_slot_games = [0.0] * n_lp_init
    if (not skipped_incompatible_snapshots) and len(resumed_league_slot_target_g) == n_lp_init:
        league_slot_target_g: list[float] = [float(x) for x in resumed_league_slot_target_g]
    else:
        league_slot_target_g = [float(g) for g in league_slot_games]
    if (not skipped_incompatible_snapshots) and len(resumed_league_slot_style4) == n_lp_init:
        league_slot_style4: list[list[float]] = [
            [float(v) for v in row] for row in resumed_league_slot_style4
        ]
    else:
        league_slot_style4 = [list(row) for row in league_init_style4]
    return LeagueRuntime(
        best_s1_pl120=best_s1_pl120,
        static_league_opp_weights=static_league_opp_weights,
        has_external_anchor=has_external_anchor,
        eval_ref_root_path=eval_ref_root_path,
        eval_ref_is_gen0_random=eval_ref_is_gen0_random,
        eval_ref_cfg=eval_ref_cfg,
        eval_ref_label=eval_ref_label,
        s1_ref=s1_ref,
        s1_ref_raw=s1_ref_raw,
        league_enabled=league_enabled,
        pin_init_anchor=pin_init_anchor,
        league_pool=league_pool,
        league_ckpt_paths=league_ckpt_paths,
        n_pinned_anchors=n_pinned_anchors,
        eff_anchor_weight=eff_anchor_weight,
        eff_league_max_pool=eff_league_max_pool,
        league_slot_pl_sum=league_slot_pl_sum,
        league_slot_eff_n=league_slot_eff_n,
        league_slot_games=league_slot_games,
        league_slot_target_g=league_slot_target_g,
        league_slot_style4=league_slot_style4,
    )


def evict_league_slot(
    league_pool: list[dict[str, Any]],
    league_ckpt_paths: list[str],
    league_slot_pl_sum: list[float],
    league_slot_eff_n: list[float],
    league_slot_games: list[float],
    league_slot_target_g: list[float],
    league_slot_style4: list[list[float]],
    trainer: Any,
    out_dir: Path,
    league_dir: Path,
    *,
    wait_pending: Callable[[], None],
    evict_idx: int,
) -> None:
    """Evict one league slot, align stats, and unlink its now-unreferenced snapshot."""
    evicted_p = league_pool.pop(evict_idx)
    evicted_rel = league_ckpt_paths.pop(evict_idx)
    _evict_league_slot_stats(
        league_slot_pl_sum,
        league_slot_eff_n,
        league_slot_games,
        evict_idx,
        slot_target_g=league_slot_target_g,
        slot_style4=league_slot_style4,
    )
    trainer.on_league_evict(evict_idx, len(league_pool), evicted_params=evicted_p)
    if evicted_rel:
        wait_pending()
        ev_path = Path(evicted_rel)
        if not ev_path.is_absolute():
            ev_path = out_dir / ev_path
        try:
            ev_res = ev_path.resolve()
            if ev_res.parent == league_dir.resolve() and ev_res.exists():
                still_ref = any(
                    ((Path(p) if Path(p).is_absolute() else (out_dir / p)).resolve() == ev_res)
                    for p in league_ckpt_paths
                    if p
                )
                if not still_ref:
                    ev_res.unlink(missing_ok=True)
        except OSError:
            pass
