"""orchestration runtime helpers."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from hydra3_v8.joint_dfa_proposal import (
    VALID_JOINT_DFA_MODES,
    derive_joint_root_seed_u64,
    resolve_proposal_mode,
    resolve_resampler,
)
from hydra3_v8.runtime.b1_sinkhorn import (
    _DEFAULT_VGRP_PATHS,
    _H3GRP2_MAGIC,
    _H3GRP2_TOTAL_BYTES,
    ROLLOUT_BUCKETS,
    is_nwm_b2_meta,
    resolve_b2_danger_logit_bias,
)
from hydra3_v8.runtime.bucket_warmup import resolve_rollout_wave_cap
from hydra3_v8.runtime.common import LoadedTpuSearchModels, parse_dep_phys_gamma
from hydra3_v8.runtime.infonce_score import (
    _write_stage1_compressed_slice_np,
    make_infonce_score_indexed_jit,
    make_infonce_score_jit,
)
from hydra3_v8.runtime.model_loader import load_ckpt_cfg, pack_rollout_weights
from hydra3_v8.runtime.portfolio_jits import (
    _simplified_const_hoisting_enabled,
    build_bound_rollout_bucket_jits,
    build_fused_portfolio_rollout_jits,
    build_rollout_bucket_jits,
    build_root_actor_jit,
)
from hydra3_v8.runtime.rank_cube_wire import _phi_diff_from_ctrl_all_np


def load_tpu_search_models(
    *,
    mext: Any,
    cand_ckpt: str,
    portfolio_paths: tuple[str, ...],
    wire_v: int,
    k_worlds: int,
    shortlist_m: int,
    oracle_belief: bool,
    infonce_ckpt: str,
    packed_tok_pub: bool = False,
    sp: Any = None,
) -> LoadedTpuSearchModels:
    """Load deduplicated Hero + portfolio params, optional InfoNCE, and bucket rollout JITs."""
    import jax
    from hydra3_tpu.config import detect_tpu_kernel_config
    from hydra3_tpu.eval_tpu import pack_eval_infer_params
    from hydra3_tpu.kernels.dispatch import make_kernel_ops
    from hydra3_tpu.safetensors_io import load_safetensors_metadata, load_safetensors_params

    dev = jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)
    is_cpu = dev.platform == "cpu"
    eff_backend = "xla" if is_cpu else detect_tpu_kernel_config("tier2").backend
    rkops_cache: dict[bool, dict[str, Any]] = {}

    def _get_ops(directed: bool) -> dict[str, Any]:
        flag = bool(directed)
        if flag not in rkops_cache:
            rkops_cache[flag] = make_kernel_ops(eff_backend, directed_graph_bias=flag)[1]
        return rkops_cache[flag]

    hero_meta = dict(load_safetensors_metadata(cand_ckpt))
    hero_cfg = load_ckpt_cfg(cand_ckpt, wire_v)
    hero_ops = _get_ops(hero_cfg.directed_graph_bias)
    hero_raw = jax.device_put(load_safetensors_params(cand_ckpt, hero_cfg, strict=True), sh)
    hero_sw = pack_rollout_weights(hero_raw, hero_cfg, hero_ops, sh)
    keep_p = ("stem.", "event_gru.", "scorer.", "readout.", "belief.")
    hero_fwd_p = (
        {
            **{k: v for k, v in hero_raw.items() if k.startswith(keep_p)},
            "_stacked_rollout_w": hero_sw,
        }
        if hero_sw is not None
        else hero_raw
    )
    hero_inf = jax.jit(lambda p, sw: pack_eval_infer_params(p, hero_cfg, sw))(hero_raw, hero_sw)

    uniq: dict[str, tuple[Any, Any]] = {str(Path(cand_ckpt).resolve()): (hero_cfg, hero_inf)}
    p_cfgs: list[Any] = []
    p_infs: list[Any] = []
    for ps in portfolio_paths:
        key = str(Path(ps).resolve())
        if key not in uniq:
            pc = load_ckpt_cfg(ps, None)
            pr = jax.device_put(load_safetensors_params(ps, pc, strict=True), sh)
            psw = pack_rollout_weights(pr, pc, _get_ops(pc.directed_graph_bias), sh)
            pinf = jax.jit(lambda p, sw, _c=pc: pack_eval_infer_params(p, _c, sw))(pr, psw)
            uniq[key] = (pc, pinf)
        p_cfgs.append(uniq[key][0])
        p_infs.append(uniq[key][1])

    ic_ckpt = infonce_ckpt.strip()
    use_ic = bool(ic_ckpt) and (not oracle_belief)
    ic_params: Any = None
    ic_jit: Any = None
    ic_idx_jit: Any = None
    ic_phys = False
    ic_meta: dict[str, str] | None = None
    if use_ic:
        from hydra3_tpu.infonce_rescorer import load_infonce_rescorer

        ic_raw, ic_cfg, ic_meta = load_infonce_rescorer(ic_ckpt)
        if int(ic_cfg.actor_width) != int(hero_cfg.width):
            raise ValueError(
                f"InfoNCE actor_width ({ic_cfg.actor_width}) != Hero ({hero_cfg.width})"
            )
        ic_phys = bool(ic_cfg.use_physics_feats)
        ic_params = jax.device_put(ic_raw, sh)
        ic_jit = make_infonce_score_jit(ic_cfg, use_physics=ic_phys)
        ic_idx_jit = make_infonce_score_indexed_jit(ic_cfg, use_physics=ic_phys, score_jit=ic_jit)

    wave_cap = resolve_rollout_wave_cap(k_worlds, shortlist_m, is_cpu=is_cpu)
    buckets = tuple(sorted({b for b in ROLLOUT_BUCKETS if b <= wave_cap} | {wave_cap}))
    jits_by_cfg: dict[Any, dict[int, Callable[..., Any]]] = {}
    pub_splits: dict[int, tuple[int, int]] = {}
    for pc in p_cfgs:
        if pc not in jits_by_cfg:
            ops_p = _get_ops(pc.directed_graph_bias)
            jits_by_cfg[pc], pub_splits = build_rollout_bucket_jits(
                mext, pc, ops_p, buckets, wire_v, packed_tok_pub=packed_tok_pub, sp=sp
            )
    p_ops = tuple(_get_ops(pc.directed_graph_bias) for pc in p_cfgs)
    if _simplified_const_hoisting_enabled():
        portfolio_bound_jits: tuple[dict[int, Callable[[Any], Any]], ...] = tuple(
            build_bound_rollout_bucket_jits(
                mext, pc, ops_m, pinf, buckets, wire_v, packed_tok_pub=packed_tok_pub, sp=sp
            )[0]
            for pc, ops_m, pinf in zip(p_cfgs, p_ops, p_infs)
        )
    else:
        print(
            "[search-v8] NOTE: JAX simplified const hoisting is off; using explicit-param "
            "rollout JITs (0 HLO literal bloat). Set JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS=1 "
            "before `import jax` to unlock closure-bound const_args dispatch.",
            flush=True,
        )
        portfolio_bound_jits = ()
    fused_portfolio_jits = (
        build_fused_portfolio_rollout_jits(
            mext, p_cfgs, p_ops, p_infs, buckets, wire_v, packed_tok_pub=packed_tok_pub, sp=sp
        )
        if len(p_cfgs) >= 2
        else {}
    )

    b2_is_nwm = is_nwm_b2_meta(hero_meta)
    b2_danger_bias = resolve_b2_danger_logit_bias(hero_meta=hero_meta, infonce_meta=ic_meta)
    root_jit = build_root_actor_jit(
        hero_cfg,
        hero_ops,
        oracle_belief=bool(oracle_belief),
        want_encoded=use_ic,
        is_nwm=b2_is_nwm,
        b2_danger_bias=b2_danger_bias,
    )
    sb_actor_jit = (
        root_jit
        if bool(oracle_belief)
        else build_root_actor_jit(
            hero_cfg,
            hero_ops,
            oracle_belief=True,
            want_encoded=False,
        )
    )
    return LoadedTpuSearchModels(
        dev=dev,
        sharding=sh,
        is_cpu=is_cpu,
        hero_cfg=hero_cfg,
        hero_meta=hero_meta,
        hero_raw=hero_raw,
        hero_fwd_p=hero_fwd_p,
        hero_ops=hero_ops,
        portfolio_cfgs=tuple(p_cfgs),
        portfolio_infs=tuple(p_infs),
        jits_by_cfg=jits_by_cfg,
        pub_splits=pub_splits,
        rollout_buckets=buckets,
        wave_cap=wave_cap,
        root_jit=root_jit,
        infonce_jit=ic_jit,
        infonce_params=ic_params,
        infonce_use_physics=ic_phys,
        infonce_meta=ic_meta,
        b2_is_nwm=b2_is_nwm,
        sb_actor_jit=sb_actor_jit,
        infonce_indexed_jit=ic_idx_jit,
        portfolio_bound_jits=portfolio_bound_jits,
        fused_portfolio_jits=fused_portfolio_jits,
        packed_tok_pub=bool(packed_tok_pub),
    )


def validate_v8_config(
    cfg: Any, valid_opp_types: tuple[str, ...], *, allow_zero_k: bool = False
) -> None:
    """Validate `V8SearchConfig` invariants and fail fast on invalid CLI values."""
    if not cfg.cand_ckpt.strip() or not cfg.opp_ckpt.strip():
        raise ValueError("--cand-ckpt and --opp-ckpt are required")
    if cfg.opp_type.strip().lower() not in valid_opp_types:
        raise ValueError(f"Unsupported --opp-type={cfg.opp_type!r}; valid={valid_opp_types}")
    if int(cfg.wire_version) not in (6, 7, 8):
        raise ValueError(f"--wire-version must be 6, 7, or 8, got {cfg.wire_version}")
    if bool(getattr(cfg, "packed_tok_pub", False)) and int(cfg.wire_version) not in (6, 8):
        raise ValueError(
            f"--packed-tok-pub requires --wire-version in (6, 8), got {cfg.wire_version}"
        )
    k_ok = cfg.k_worlds >= 0 if allow_zero_k else cfg.k_worlds > 0
    if (not k_ok) or min(cfg.games, cfg.cohort_batch, cfg.max_rollout_ply) <= 0:
        raise ValueError("--games, --cohort-batch, --k-worlds, --max-rollout-ply must be > 0")
    if not (2 <= int(cfg.shortlist_m) <= 32):
        raise ValueError(f"--shortlist-m must be in [2, 32], got {cfg.shortlist_m}")
    if (not math.isfinite(cfg.tau)) or cfg.tau < 0.0:
        raise ValueError(f"--tau must be finite and >= 0.0, got {cfg.tau}")
    if not (0.0 <= float(cfg.min_prior) < 1.0):
        raise ValueError(f"--min-prior must lie in [0.0, 1.0), got {cfg.min_prior}")
    if not math.isfinite(float(cfg.threat_margin_thr)):
        raise ValueError(f"--threat-margin-thr must be finite, got {cfg.threat_margin_thr}")
    hg_b2_thr = float(getattr(cfg, "hard_gate_b2_danger_thr", 0.0))
    if (not math.isfinite(hg_b2_thr)) or hg_b2_thr < 0.0:
        raise ValueError(f"--hard-gate-b2-danger-thr must be finite and >= 0.0, got {hg_b2_thr}")
    if (not math.isfinite(float(cfg.prior_kl_floor))) or float(cfg.prior_kl_floor) > 0.0:
        raise ValueError(f"--prior-kl-floor must be finite and <= 0.0, got {cfg.prior_kl_floor}")
    if (not math.isfinite(cfg.infonce_temp)) or cfg.infonce_temp <= 0.0:
        raise ValueError(f"--infonce-temp must be finite and > 0.0, got {cfg.infonce_temp}")
    if (not math.isfinite(cfg.safebayes_eta)) or float(cfg.safebayes_eta) < 0.0:
        raise ValueError(f"--safebayes-eta must be finite and >= 0.0, got {cfg.safebayes_eta}")
    if (not math.isfinite(cfg.safebayes_eps)) or float(cfg.safebayes_eps) <= 0.0:
        raise ValueError(f"--safebayes-eps must be finite and > 0.0, got {cfg.safebayes_eps}")
    if (not math.isfinite(cfg.safebayes_ess_floor)) or not (
        0.0 < float(cfg.safebayes_ess_floor) <= 1.0
    ):
        raise ValueError(
            f"--safebayes-ess-floor must lie in (0.0, 1.0], got {cfg.safebayes_ess_floor}"
        )
    if cfg.adaptive_k and cfg.seq_halving:
        raise ValueError("--adaptive-k and --seq-halving are mutually exclusive")
    if (not math.isfinite(cfg.adaptive_alpha)) or not (0.0 < float(cfg.adaptive_alpha) < 1.0):
        raise ValueError(f"--adaptive-alpha must lie in (0.0, 1.0), got {cfg.adaptive_alpha}")
    if int(cfg.adaptive_k_min) < 2:
        raise ValueError(f"--adaptive-k-min must be >= 2, got {cfg.adaptive_k_min}")
    prop_mode = resolve_proposal_mode(
        getattr(cfg, "proposal_mode", ""), bool(getattr(cfg, "constructive_tenpai", False))
    )
    resamp_mode = resolve_resampler(
        getattr(cfg, "resampler", ""), bool(getattr(cfg, "cube_compress", False))
    )
    jdfa_mode = str(getattr(cfg, "joint_dfa_mode", "scarcity_imh")).strip().lower()
    if jdfa_mode not in VALID_JOINT_DFA_MODES:
        raise ValueError(
            f"Unsupported --joint-dfa-mode={getattr(cfg, 'joint_dfa_mode', '')!r}; "
            f"valid={VALID_JOINT_DFA_MODES}"
        )
    if prop_mode in ("joint_dfa_lpl", "defensive_mis") and float(cfg.safebayes_eta) > 0.0:
        raise ValueError(f"{prop_mode} requires --safebayes-eta 0.0 (ADR-V8-KILL-SAFEBAYES)")
    if resamp_mode in ("box_split_cube", "rank_cube") and int(cfg.k_worlds) > 0:
        if int(cfg.k_worlds) < 32 or (int(cfg.k_worlds) % 2) != 0:
            raise ValueError(
                f"--cube-compress / --resampler {resamp_mode} requires even --k-worlds >= 32, "
                f"got {cfg.k_worlds}"
            )
        if bool(cfg.seq_halving) and int(cfg.shortlist_m) >= 5:
            raise ValueError(
                f"--resampler {resamp_mode} packs 2 independent K//2 stages and requires "
                f"--shortlist-m <= 4 with --seq-halving (got {cfg.shortlist_m}; Thm #67)"
            )
        if bool(cfg.adaptive_k) and int(cfg.adaptive_k_min) < (int(cfg.k_worlds) // 2):
            raise ValueError(
                f"--resampler {resamp_mode} requires --adaptive-k-min >= k_worlds // 2 "
                f"(got adaptive_k_min={cfg.adaptive_k_min}, k_worlds={cfg.k_worlds}; Thm #67)"
            )
    if (
        int(cfg.k_worlds) > 0
        and (cfg.infonce_ckpt.strip() or cfg.sqmc_stage0)
        and (not cfg.oracle_belief)
        and cfg.k_prop <= cfg.k_worlds
    ):
        raise ValueError(
            f"--infonce-ckpt/--sqmc-stage0 requires --k-prop ({cfg.k_prop}) "
            f"> --k-worlds ({cfg.k_worlds})"
        )
    dep_g = parse_dep_phys_gamma(getattr(cfg, "dep_phys_gamma", ()))
    if len(dep_g) not in (0, 6) or any(not math.isfinite(x) for x in dep_g):
        raise ValueError(
            f"--dep-gamma must have 0 or 6 finite floats, got len={len(dep_g)} ({dep_g!r})"
        )
    bep_tau = float(getattr(cfg, "bernoulli_ep_tau", 0.0))
    if (not math.isfinite(bep_tau)) or bep_tau < 0.0:
        raise ValueError(f"--bernoulli-ep-tau must be finite and >= 0.0, got {bep_tau}")
    bep_eta = float(getattr(cfg, "bernoulli_ep_eta", 0.70))
    if math.isnan(bep_eta) or bep_eta < 0.0:
        raise ValueError(f"--bernoulli-ep-eta must be >= 0.0 or +inf, got {bep_eta}")
    if int(getattr(cfg, "hard_root_accum_min", 0)) < 0:
        raise ValueError(
            f"--hard-root-accum-min must be >= 0, got {getattr(cfg, 'hard_root_accum_min', 0)}"
        )
    if int(getattr(cfg, "hard_root_accum_max_ticks", 8)) < 1:
        raise ValueError(
            "--hard-root-accum-max-ticks must be >= 1, "
            f"got {getattr(cfg, 'hard_root_accum_max_ticks', 8)}"
        )
    cfg.portfolio_paths()


def create_belief_search_pool(
    mext: Any,
    tables_dir: str,
    *,
    batch_size: int,
    num_threads: int,
    wire_version: int,
    num_slots: int = 6,
    packed_tok_pub: bool = False,
) -> Any:
    """Construct `BeliefSearchPool` with `num_slots`, optional `packed_tok_pub`, and fallback."""
    kw_packed: dict[str, Any] = {"packed_tok_pub": True} if packed_tok_pub else {}
    try:
        return mext.BeliefSearchPool(
            tables_dir,
            batch_size=batch_size,
            num_threads=num_threads,
            wire_version=wire_version,
            num_slots=num_slots,
            **kw_packed,
        )
    except (ValueError, RuntimeError, IndexError):
        if int(num_slots) > 6:
            return mext.BeliefSearchPool(
                tables_dir,
                batch_size=batch_size,
                num_threads=num_threads,
                wire_version=wire_version,
                num_slots=6,
                **kw_packed,
            )
        raise
    except TypeError:
        return mext.BeliefSearchPool(
            tables_dir,
            batch_size=batch_size,
            num_threads=num_threads,
            wire_version=wire_version,
            **kw_packed,
        )


def resolve_vgrp_ckpt_path(
    vgrp_ckpt: str = "",
    *,
    search_paths: Sequence[Path] | None = None,
    validate_header: bool = True,
) -> Path:
    """Resolve and validate the `H3GRP2` `V_GRP` binary; fail fast if missing or corrupt."""
    explicit = str(vgrp_ckpt or "").strip()
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise FileNotFoundError(
                f"V_GRP checkpoint (--vgrp-ckpt) not found: {path}. "
                "Hydra v8 refuses to fall back to an untrained analytical formula."
            )
    else:
        root = Path(__file__).resolve().parents[2]
        p0, p1 = Path(_DEFAULT_VGRP_PATHS[0]), Path(_DEFAULT_VGRP_PATHS[1])
        cands = (
            tuple(Path(p).expanduser() for p in search_paths)
            if search_paths is not None
            else (p0, p1, root / p1)
        )
        found = next((c for c in cands if c.is_file()), None)
        if found is None:
            raise FileNotFoundError(
                f"V_GRP checkpoint not found in ({', '.join(map(str, cands))}); pass --vgrp-ckpt."
            )
        path = found

    if validate_header:
        size = path.stat().st_size
        with open(path, "rb") as fh:
            magic = fh.read(len(_H3GRP2_MAGIC))
        if size != _H3GRP2_TOTAL_BYTES or magic != _H3GRP2_MAGIC:
            raise ValueError(
                f"Unloadable V_GRP checkpoint {path}: expected {_H3GRP2_TOTAL_BYTES}B "
                f"with magic {_H3GRP2_MAGIC!r}, got {size}B with magic {magic!r}"
            )
    return path


def complete_deferred_rank_cube_stage1_np(
    stage2_ctx: Mapping[str, Any],
    worlds: np.ndarray,
    wv: np.ndarray,
    weights: np.ndarray,
    *,
    global_roots: Sequence[int] | None = None,
    local_roots: Sequence[int] | None = None,
    h_cands: Sequence[np.ndarray] | None = None,
    desc_hard: np.ndarray | None = None,
    ctrl_sel: np.ndarray | None = None,
    cv_sel_list: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compress Stage-1 worlds on demand for rare deferred roots not overwritten by `surv == 2`."""
    from hydra3_v8.balanced_compress import randomized_moment_compress_batch

    if (
        not stage2_ctx
        or not bool(stage2_ctx.get("stage1_deferred", False))
        or ("phi_stage1" not in stage2_ctx and "ctrl_all" not in stage2_ctx)
        or "p_norm" not in stage2_ctx
    ):
        z = np.zeros((0,), dtype=np.float64)
        return z, z.copy()
    w_raw: np.ndarray = stage2_ctx["w_raw"]
    wv_raw: np.ndarray = stage2_ctx["wv_raw"]
    p_norm: np.ndarray = stage2_ctx["p_norm"]
    has_mass: np.ndarray = stage2_ctx["has_mass"]
    valid_mask: np.ndarray = stage2_ctx["valid_mask"]
    ctrl_all: np.ndarray = stage2_ctx["ctrl_all"]
    sl_faces: np.ndarray = stage2_ctx["sl_faces"]
    k0, k1 = int(stage2_ctx["k0"]), int(stage2_ctx["k1"])
    seed_s1 = int(stage2_ctx["seed_stage1"])
    g_ctx = int(ctrl_all.shape[0])

    if global_roots is None and local_roots is None:
        g_idx = list(range(g_ctx))
        l_idx = list(range(g_ctx))
    else:
        assert global_roots is not None and local_roots is not None
        g_idx = [int(x) for x in global_roots]
        l_idx = [int(x) for x in local_roots]
        if len(g_idx) != len(l_idx):
            raise ValueError(f"global_roots ({len(g_idx)}) != local_roots ({len(l_idx)})")
    if not g_idx:
        z = np.zeros((0,), dtype=np.float64)
        return z, z.copy()

    # Derive per-root Stage-1 seed solely from `(seed_s1, root_uid_or_local_idx)` (never
    # `len(l_idx)` or chunk offset) for 0-ULP invariance across chunked per-root flushes.
    ruids_ctx = stage2_ctx.get("root_uids")
    seed_s1_base = (seed_s1 ^ 0x535441474531) & ((1 << 64) - 1)
    root_seeds_s1 = np.array(
        [
            derive_joint_root_seed_u64(
                seed_s1_base,
                int(ruids_ctx[li]) if ruids_ctx is not None else int(li),
            )
            for li in l_idx
        ],
        dtype=np.uint64,
    )
    l_arr = np.asarray(l_idx, dtype=np.intp)
    phi_s1_full = stage2_ctx.get("phi_stage1")
    if phi_s1_full is not None:
        phi_s1_sub = phi_s1_full[l_arr]
    else:
        hnd_ctx = stage2_ctx.get("has_non_discard")
        phi_s1_sub = _phi_diff_from_ctrl_all_np(
            ctrl_all[l_arr],
            sl_faces[l_arr],
            None if hnd_ctx is None else hnd_ctx[l_arr],
        )
    idx1, w1 = randomized_moment_compress_batch(
        p_norm[l_arr],
        phi_s1_sub,
        k1,
        seed=seed_s1_base,
        valid_mask=valid_mask[l_arr],
        box_split=True,
        rank_cap_mode=True,
        root_seeds_u64=root_seeds_s1,
    )
    return _write_stage1_compressed_slice_np(
        w_raw=w_raw,
        wv_raw=wv_raw,
        has_mass=has_mass,
        ctrl_all=ctrl_all,
        sl_faces=sl_faces,
        k0=k0,
        k1=k1,
        g_idx=g_idx,
        l_idx=l_idx,
        idx1=idx1,
        w1=w1,
        worlds=worlds,
        wv=wv,
        weights=weights,
        ctrl_sel=ctrl_sel,
        cv_sel_list=cv_sel_list,
        h_cands=h_cands,
        desc_hard=desc_hard,
    )


def detect_pool_num_slots(sp: Any, requested: int) -> int:
    """Clamp requested pipeline slot count to the search pool's supported slot capacity."""
    sp_slots = getattr(sp, "num_slots", None)
    if sp_slots is None:
        raw_slots = getattr(sp, "slots", None)
        if isinstance(raw_slots, (list, tuple)):
            sp_slots = len(raw_slots)
        else:
            sp_slots = 2
            while sp_slots < int(requested):
                try:
                    sp.get_slot_views(sp_slots)
                except (IndexError, ValueError, KeyError, AttributeError):
                    break
                sp_slots += 1
    return max(1, min(int(requested), int(sp_slots)))


def build_ext_eval_config(cfg: Any, hero_preset: str, opp_v72: Any, is_cpu: bool) -> Any:
    """Construct canonical `ExtEvalConfig` matching `V8SearchConfig` settings."""
    from hydra3_tpu.ext.eval_ext_tpu import ExtEvalConfig

    wire_v = int(cfg.wire_version)
    return ExtEvalConfig(
        cand_ckpt=cfg.cand_ckpt,
        opp_type=cfg.ext_opp_type(),
        opp_ckpt=cfg.opp_ckpt,
        cand_arch=hero_preset,
        opp_arch=opp_v72.preset if opp_v72 is not None else "auto",
        opp_fp32=bool(cfg.opp_fp32),
        tables_dir=cfg.tables_dir,
        games=cfg.games,
        cohort_batch=cfg.cohort_batch,
        seed=cfg.seed,
        num_threads=min(24, max(1, int(cfg.num_threads))),
        cand_wire_version=wire_v,
        opp_wire_version=int(opp_v72.wire_version) if opp_v72 is not None else wire_v,
        kernel_backend="xla" if is_cpu else "tier2",
        enable_agari_certified=bool(getattr(cfg, "agari_certified", True)),
    )
