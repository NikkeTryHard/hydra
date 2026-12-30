from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from safetensors import safe_open as st_safe_open
from safetensors.numpy import load_file as st_load_numpy
from safetensors.numpy import save_file as st_save_numpy

from ..config import (
    LEGACY_PRIV_WIRE_WIDTH,
    LEGACY_PUBLIC_WIRE_WIDTH,
    LEGACY_V5_PRIV_WIRE_WIDTH,
    LEGACY_V5_PUBLIC_WIRE_WIDTH,
    MAX_ATTNRES_SOURCES,
    PRIV_WIRE_WIDTH,
    PUBLIC_WIRE_WIDTH,
    READOUT_MODE_PER_TILE,
    SEQ_LEN,
    WIRE_VERSION_V8,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    V72ModelConfig,
    default_max_events_for_wire,
)
from .specs import (
    _OPTIONAL_ACTOR_Q_PUB_RANK4_KEYS,
    _OPTIONAL_BELIEF_B2_TIER_KEYS,
    _OPTIONAL_CAND_TARGET_KEYS,
    _OPTIONAL_DRAW_CV37_KEYS,
    _OPTIONAL_QBOOST_4SEAT_KEYS,
    _OPTIONAL_READING_HEAD_KEYS,
    _OPTIONAL_RETRO_RESIDUAL_KEYS,
    ParamsDict,
    _initial_draw_cv37_array,
    _initial_reading_head_array,
    _optional_wire_ext_keys,
    cand_target_param_specs,
    expected_param_specs,
    reading_head_param_specs,
)

_GIT_SHA_CACHE: str | None = None


def _expand_legacy_stem_w(
    arr: np.ndarray,
    expected_shape: tuple[int, ...],
    *,
    is_priv_qcritic: bool,
    ckpt_is_actor: bool = False,
) -> np.ndarray | None:
    """Zero-init expand legacy stem.w (v4 [W,96]/[W,104] & v5 [W,112]/[W,128] -> [W,128]/[W,144])."""
    if arr.ndim != 2 or len(expected_shape) != 2 or arr.shape[0] != expected_shape[0]:
        return None
    d_ckpt = int(arr.shape[1])
    d_tgt = int(expected_shape[1])
    if (not is_priv_qcritic) and d_tgt == PUBLIC_WIRE_WIDTH:
        if d_ckpt == LEGACY_V5_PUBLIC_WIRE_WIDTH:
            out = np.zeros(expected_shape, dtype=np.float32)
            out[:, :LEGACY_V5_PUBLIC_WIRE_WIDTH] = arr
            return out
        if d_ckpt == LEGACY_PUBLIC_WIRE_WIDTH:
            out = np.zeros(expected_shape, dtype=np.float32)
            out[:, :LEGACY_PUBLIC_WIRE_WIDTH] = arr
            return out
        return None
    if is_priv_qcritic and (not ckpt_is_actor) and d_tgt == PRIV_WIRE_WIDTH:
        if d_ckpt == LEGACY_V5_PRIV_WIRE_WIDTH:
            out = np.zeros(expected_shape, dtype=np.float32)
            out[:, :LEGACY_V5_PUBLIC_WIRE_WIDTH] = arr[:, :LEGACY_V5_PUBLIC_WIRE_WIDTH]
            out[
                :,
                PUBLIC_WIRE_WIDTH : PUBLIC_WIRE_WIDTH
                + (LEGACY_V5_PRIV_WIRE_WIDTH - LEGACY_V5_PUBLIC_WIRE_WIDTH),
            ] = arr[:, LEGACY_V5_PUBLIC_WIRE_WIDTH:LEGACY_V5_PRIV_WIRE_WIDTH]
            return out
        if d_ckpt == LEGACY_PRIV_WIRE_WIDTH:
            out = np.zeros(expected_shape, dtype=np.float32)
            out[:, :LEGACY_PUBLIC_WIRE_WIDTH] = arr[:, :LEGACY_PUBLIC_WIRE_WIDTH]
            out[
                :,
                PUBLIC_WIRE_WIDTH : PUBLIC_WIRE_WIDTH
                + (LEGACY_PRIV_WIRE_WIDTH - LEGACY_PUBLIC_WIRE_WIDTH),
            ] = arr[:, LEGACY_PUBLIC_WIRE_WIDTH:LEGACY_PRIV_WIRE_WIDTH]
            return out
        return None
    return None


def get_git_sha() -> str:
    """Return short git SHA of the current repository (cached once per process)."""
    global _GIT_SHA_CACHE
    if _GIT_SHA_CACHE is not None:
        return _GIT_SHA_CACHE
    env_sha = os.environ.get("HYDRA3_GIT_SHA", "").strip()
    if env_sha and env_sha.lower() != "unknown":
        _GIT_SHA_CACHE = env_sha
        return _GIT_SHA_CACHE
    pkg_dir = Path(__file__).resolve().parents[2]
    repo_root = Path(__file__).resolve().parents[3]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            timeout=3.0,
        )
        sha = out.decode("utf-8", errors="ignore").strip()
        if sha:
            _GIT_SHA_CACHE = sha
            return _GIT_SHA_CACHE
    except (OSError, subprocess.SubprocessError):
        pass
    for marker in (pkg_dir / ".git_sha", repo_root / ".git_sha"):
        try:
            if marker.exists():
                sha = marker.read_text(encoding="utf-8").strip()
                if sha and sha.lower() != "unknown":
                    _GIT_SHA_CACHE = sha
                    return _GIT_SHA_CACHE
        except OSError:
            pass
    _GIT_SHA_CACHE = "unknown"
    return _GIT_SHA_CACHE


def load_safetensors_metadata(path: str | Path) -> dict[str, str]:
    """Read embedded safetensors `__metadata__` dictionary without loading tensor payloads."""
    with st_safe_open(str(path), framework="numpy") as f:
        meta = f.metadata()
    return dict(meta) if meta else {}


def load_safetensors_params(
    path: str | Path,
    cfg: V72ModelConfig,
    *,
    strict: bool = True,
    include_reading_heads: bool | None = None,
    include_cand_target_head: bool | None = None,
) -> ParamsDict:
    """Load F32 CUDA safetensors checkpoint into a JAX FP32 master parameter dict.

    For Actor checkpoints (`cfg.is_priv_qcritic=False`), seamlessly supports optional
    `reading.*` and `cand_target.*` auxiliary heads:
    - `include_*=None` (default): loads optional head keys if present in file, omits if absent.
    - `include_*=True`: always includes them, initializing missing tensors to zero / prior biases.
    - `include_*=False`: always omits them, ignoring extra keys if present in file.
    """
    raw = st_load_numpy(str(path))
    ckpt_is_actor = "belief.w_b1_seat" in raw
    reading_specs = reading_head_param_specs(cfg)
    has_any_reading = (not cfg.is_priv_qcritic) and any(k in raw for k in reading_specs)
    if include_reading_heads is None:
        want_reading = has_any_reading
    else:
        want_reading = bool(include_reading_heads) and (not cfg.is_priv_qcritic)
    cand_target_specs = cand_target_param_specs(cfg)
    has_any_cand_target = (not cfg.is_priv_qcritic) and any(k in raw for k in cand_target_specs)
    if include_cand_target_head is None:
        want_cand_target = has_any_cand_target
    else:
        want_cand_target = bool(include_cand_target_head) and (not cfg.is_priv_qcritic)
    specs = expected_param_specs(
        cfg,
        include_reading_heads=want_reading,
        include_cand_target_head=want_cand_target,
    )
    missing = [k for k in specs if k not in raw]
    extra = [k for k in raw if k not in specs]
    # Symmetric CUDA parity (v72_model_params.cu:1368-1376):
    # - Loading 4-seat qboost ckpt with enable_qboost_4seat=False drops optional opp keys.
    # - Loading standard PrivQ ckpt with enable_qboost_4seat=True zero-inits optional opp keys.
    if cfg.is_priv_qcritic:
        if cfg.enable_qboost_4seat:
            missing = [k for k in missing if k not in _OPTIONAL_QBOOST_4SEAT_KEYS]
        else:
            extra = [k for k in extra if k not in _OPTIONAL_QBOOST_4SEAT_KEYS]
        if cfg.enable_draw_cv37_head:
            missing = [k for k in missing if k not in _OPTIONAL_DRAW_CV37_KEYS]
        else:
            extra = [k for k in extra if k not in _OPTIONAL_DRAW_CV37_KEYS]
    else:
        if cfg.enable_actor_q_pub_rank4:
            missing = [k for k in missing if k not in _OPTIONAL_ACTOR_Q_PUB_RANK4_KEYS]
        else:
            extra = [k for k in extra if k not in _OPTIONAL_ACTOR_Q_PUB_RANK4_KEYS]
        if include_reading_heads is True:
            missing = [k for k in missing if k not in _OPTIONAL_READING_HEAD_KEYS]
        elif include_reading_heads is False:
            extra = [k for k in extra if k not in _OPTIONAL_READING_HEAD_KEYS]
        if include_cand_target_head is True:
            missing = [k for k in missing if k not in _OPTIONAL_CAND_TARGET_KEYS]
        elif include_cand_target_head is False:
            extra = [k for k in extra if k not in _OPTIONAL_CAND_TARGET_KEYS]
        extra = [k for k in extra if k not in _OPTIONAL_BELIEF_B2_TIER_KEYS]
    opt_wire_keys = _optional_wire_ext_keys(cfg)
    if opt_wire_keys:
        missing = [k for k in missing if k not in opt_wire_keys]
    if cfg.enable_event_gru and cfg.retro_event_residual:
        missing = [k for k in missing if k not in _OPTIONAL_RETRO_RESIDUAL_KEYS]
    if strict and (missing or extra):
        raise KeyError(
            f"Safetensors key mismatch for {path}: missing={missing[:8]} ({len(missing)}), "
            f"extra={extra[:8]} ({len(extra)})"
        )
    params: ParamsDict = {}
    draw_cv37_rng = np.random.default_rng(20260737)
    for key, expected_shape in specs.items():
        if key not in raw:
            if (
                (not cfg.is_priv_qcritic)
                and (include_reading_heads is True)
                and key in _OPTIONAL_READING_HEAD_KEYS
            ):
                params[key] = jnp.asarray(
                    _initial_reading_head_array(key, expected_shape), dtype=jnp.float32
                )
            elif (
                cfg.is_priv_qcritic
                and cfg.enable_draw_cv37_head
                and key in _OPTIONAL_DRAW_CV37_KEYS
            ):
                params[key] = jnp.asarray(
                    _initial_draw_cv37_array(key, expected_shape, draw_cv37_rng),
                    dtype=jnp.float32,
                )
            elif (
                (
                    (not cfg.is_priv_qcritic)
                    and (include_cand_target_head is True)
                    and key in _OPTIONAL_CAND_TARGET_KEYS
                )
                or (
                    (not cfg.is_priv_qcritic)
                    and cfg.enable_actor_q_pub_rank4
                    and key in _OPTIONAL_ACTOR_Q_PUB_RANK4_KEYS
                )
                or (
                    cfg.is_priv_qcritic
                    and cfg.enable_qboost_4seat
                    and key in _OPTIONAL_QBOOST_4SEAT_KEYS
                )
                or (key in opt_wire_keys)
                or (
                    cfg.enable_event_gru
                    and cfg.retro_event_residual
                    and key in _OPTIONAL_RETRO_RESIDUAL_KEYS
                )
            ):
                params[key] = jnp.zeros(expected_shape, dtype=jnp.float32)
            continue
        arr = raw[key]
        if arr.dtype != np.float32:
            raise ValueError(f"Dtype mismatch for {key}: got {arr.dtype}, expected float32")
        if tuple(arr.shape) != expected_shape:
            expanded = (
                _expand_legacy_stem_w(
                    arr,
                    expected_shape,
                    is_priv_qcritic=cfg.is_priv_qcritic,
                    ckpt_is_actor=ckpt_is_actor,
                )
                if key == "stem.w"
                else None
            )
            if expanded is None:
                raise ValueError(
                    f"Shape mismatch for {key}: got {arr.shape}, expected {expected_shape}"
                )
            arr = expanded
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite weights detected in {path} tensor {key!r}")
        params[key] = jnp.asarray(np.ascontiguousarray(arr, dtype=np.float32), dtype=jnp.float32)
    return params


def params_to_numpy_f32(params: ParamsDict) -> dict[str, np.ndarray]:
    """Single batched device_get of a parameter dict into C-contiguous host float32 numpy arrays.

    CRITICAL: On TPU XLA, transposed weights like `stem.w` may return as Fortran-ordered
    (F_CONTIGUOUS, C_CONTIGUOUS=False) numpy arrays from `jax.device_get`. `safetensors.numpy.save_file`
    dumps raw buffer bytes without converting F-order to C-order, silently scrambling the tensor!
    Always force `np.ascontiguousarray(..., dtype=np.float32)` before serialization.
    """
    clean = {k: v for k, v in params.items() if not k.startswith("_")}
    host = jax.device_get(clean)
    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in host.items()}


def verify_numpy_params_for_save(np_dict: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Enforce C-contiguity, exact F32 dtype, and finite norms before writing any checkpoint."""
    c_dict: dict[str, np.ndarray] = {}
    for k, v in np_dict.items():
        arr = np.ascontiguousarray(v, dtype=np.float32)
        if not arr.flags.c_contiguous:
            raise ValueError(f"Save canary failed: tensor {k!r} is not C-contiguous")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Save canary failed: non-finite value in tensor {k!r}")
        c_dict[k] = arr
    return c_dict


def _atomic_save_safetensors(
    path: str | Path,
    tensors: dict[str, np.ndarray],
    metadata: dict[str, str] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean_meta = {str(k): str(v) for k, v in metadata.items()} if metadata else None
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        st_save_numpy(tensors, str(tmp_path), metadata=clean_meta)
        with open(tmp_path, "rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
        try:
            dir_fd = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def save_safetensors_numpy(
    path: str | Path,
    np_dict: dict[str, np.ndarray],
    *,
    metadata: dict[str, str] | None = None,
    privq_factorization_a: bool | None = None,
    cfg: V72ModelConfig | None = None,
) -> None:
    """Atomically write C-contiguous finite F32 arrays to safetensors (`*.tmp.<pid>` + `fsync` + `os.replace`)."""
    c_dict = verify_numpy_params_for_save(np_dict)
    meta_out: dict[str, str] = dict(metadata) if metadata is not None else {}
    if cfg is not None:
        meta_out["wire_version"] = str(int(cfg.wire_version))
        meta_out["max_events"] = str(int(cfg.max_events))
        meta_out["enable_s3_equiv"] = "true" if cfg.enable_s3_equiv else "false"
        if cfg.uses_per_tile_readout:
            meta_out["readout_mode"] = str(cfg.readout_mode)
            meta_out["readout_tile_slots"] = str(int(cfg.readout_tile_slots))
        if cfg.uses_critic_perm24:
            meta_out["critic_perm24"] = "true"
        if cfg.uses_critic_assign4x4:
            meta_out["critic_assign4x4"] = "true"
        if cfg.retro_event_pool:
            meta_out["retro_event_pool"] = "true"
        if cfg.retro_event_residual:
            meta_out["retro_event_residual"] = "true"
        if cfg.rec_core_len > 0 or cfg.rec_loops > 1 or cfg.rec_core_start != 0:
            meta_out["rec_core_start"] = str(int(cfg.rec_core_start))
            meta_out["rec_core_len"] = str(int(cfg.rec_core_len))
            meta_out["rec_loops"] = str(int(cfg.rec_loops))
        if cfg.untie_loop_norms:
            meta_out["untie_loop_norms"] = "true"
        if cfg.attnres_max_sources != MAX_ATTNRES_SOURCES:
            meta_out["attnres_max_sources"] = str(int(cfg.attnres_max_sources))
        if cfg.pin_prelude_attnres:
            meta_out["pin_prelude_attnres"] = "true"
        if cfg.enable_scorer_pre_rmsnorm:
            meta_out["enable_scorer_pre_rmsnorm"] = "true"
        if cfg.scorer_fp32_head:
            meta_out["scorer_fp32_head"] = "true"
    else:
        has_v73_scorer = any(
            k in c_dict for k in ("scorer.w_hero_seat", "scorer.chi_geom_emb", "scorer.w_cand_feat")
        )
        has_stem_ext = "stem.w_ext" in c_dict
        if has_v73_scorer:
            inferred_wv = WIRE_VERSION_V73
        elif has_stem_ext:
            inferred_wv = WIRE_VERSION_V8
        else:
            inferred_wv = WIRE_VERSION_V72
        meta_out.setdefault("wire_version", str(inferred_wv))
        meta_out.setdefault("max_events", str(default_max_events_for_wire(inferred_wv)))
        if "readout.w_tile" in c_dict:
            meta_out.setdefault("readout_mode", READOUT_MODE_PER_TILE)
            meta_out.setdefault("readout_tile_slots", str(int(c_dict["readout.w_tile"].shape[0])))
        if "critic.w_perm24" in c_dict:
            meta_out.setdefault("critic_perm24", "true")
        if ("event_gru.retro_alpha" in c_dict) or ("event_gru.w_censor" in c_dict):
            meta_out.setdefault("retro_event_residual", "true")
    if privq_factorization_a is not None:
        meta_out["privq_factorization_a"] = "true" if privq_factorization_a else "false"
    _atomic_save_safetensors(path, c_dict, metadata=meta_out)


def save_safetensors_params(
    path: str | Path,
    params: ParamsDict,
    *,
    metadata: dict[str, str] | None = None,
    privq_factorization_a: bool | None = None,
    cfg: V72ModelConfig | None = None,
) -> None:
    """Save JAX FP32 master parameters as an atomic CUDA-compatible F32 safetensors checkpoint."""
    save_safetensors_numpy(
        path,
        params_to_numpy_f32(params),
        metadata=metadata,
        privq_factorization_a=privq_factorization_a,
        cfg=cfg,
    )


def compute_canary_logit_hash(
    params: ParamsDict | dict[str, np.ndarray],
    cfg: V72ModelConfig,
) -> str:
    """Compute deterministic fixed-input forward logit hash for save-time TPU/CUDA parity canary.

    Uses a fixed synthetic B=1 state containing a kPubEvChi (kind=3) event and 4 legal actions,
    verifies finite outputs, and hashes rounded FP32 action logits + value logits into a 16-hex digest.
    For `wire_version >= 7`, generates fixed `tok_ext` and `cand_feat` inputs after `tok` so a
    zero-init upgraded `wire_v6` checkpoint produces the exact same canary hash as under `wire_v6`.
    """
    from ..model import forward_model

    rng = np.random.default_rng(20260720)
    tok = jnp.asarray(
        rng.normal(0.0, 0.25, (1, SEQ_LEN, cfg.wire_width)).astype(np.float32), dtype=jnp.bfloat16
    )
    tok_ext: jax.Array | None = None
    cand_feat: jax.Array | None = None
    if cfg.has_tok_ext:
        tok_ext = jnp.asarray(
            rng.normal(0.0, 0.25, (1, SEQ_LEN, cfg.tok_ext_cols)).astype(np.float32),
            dtype=jnp.bfloat16,
        )
    if cfg.has_cand_feat:
        cand_feat = jnp.asarray(
            rng.normal(0.0, 0.25, (1, 32, cfg.cand_feat_cols)).astype(np.float32),
            dtype=jnp.bfloat16,
        )
    ev = np.zeros((1, cfg.max_events), dtype=np.uint32)
    # Include a discard (kind=1) and a kPubEvChi (kind=3, tile=4, meld_lo=3) so Event-GRU Chi is exercised!
    ev[0, 0] = np.uint32((0 & 3) | (1 << 2) | (4 << 6) | (0 << 12) | (1 << 13) | (0 << 16))
    ev[0, 1] = np.uint32((1 & 3) | (3 << 2) | (4 << 6) | (0 << 12) | (2 << 13) | (3 << 16))
    el = jnp.asarray([2], dtype=jnp.int32)
    desc_bk = np.full((1, 32, 16), -1, dtype=np.int8)
    for k in range(4):
        desc_bk[0, k, 0] = k
        desc_bk[0, k, 1] = 1
        desc_bk[0, k, 3] = k * 4
        desc_bk[0, k, 7] = k * 4
    lcs = jnp.asarray([4], dtype=jnp.int32)
    p_jax = {
        k: (
            v
            if isinstance(v, jax.Array)
            else jnp.asarray(np.ascontiguousarray(v, dtype=np.float32))
        )
        for k, v in params.items()
        if not k.startswith("_")
    }
    out = forward_model(
        p_jax,
        cfg,
        tok,
        tokens_ext_bf16=tok_ext,
        events_u32=jnp.asarray(ev),
        event_lens=el,
        desc_bk=jnp.asarray(desc_bk),
        cand_feat_bf16=cand_feat,
        legal_counts=lcs,
        return_dense_bk=True,
        skip_value_head=False,
        skip_belief_heads=True,
        kernel_ops={},
    )
    assert out.action_logits is not None and out.rank4_logits is not None
    a_np = np.asarray(jax.device_get(out.action_logits[0, :4]), dtype=np.float32)
    r_np = np.asarray(jax.device_get(out.rank4_logits[0, 0, :]), dtype=np.float32)
    if not (bool(np.all(np.isfinite(a_np))) and bool(np.all(np.isfinite(r_np)))):
        raise ValueError("Canary forward check failed: non-finite logits!")
    # Quantize to 1e-3 to stay robust to benign BF16 rounding while catching any layout/transpose corruption
    q_vec = np.round(np.concatenate([a_np, r_np], axis=0), 3).astype(np.float32)
    return hashlib.sha256(np.ascontiguousarray(q_vec).tobytes()).hexdigest()[:16]
