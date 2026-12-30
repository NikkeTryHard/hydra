from __future__ import annotations

import contextlib
import math
import os
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from safetensors.numpy import load_file as st_load_numpy

from ..config import UtilityMode
from ..safetensors_io import (
    get_git_sha,
    load_safetensors_metadata,
    save_safetensors_numpy,
)
from ._core import (
    _H3GRP2_SPEC,
    H3GRP2_BIN_BYTES,
    H3GRP2_H1,
    H3GRP2_H2,
    H3GRP2_HEADER_BYTES,
    H3GRP2_HEADER_STRUCT,
    H3GRP2_IN_DIM,
    H3GRP2_MAGIC,
    H3GRP2_OUT_DIM,
    H3GRP2_SUDDEN_DEATH_ROUNDS,
    H3GRP2_TARGET_SCORE,
    H3GRP2_VERSION,
    H3Grp2Params,
    H3Grp2TrainState,
    agari_game_ends_jax,
    encode_h3grp2_features,
    h3grp2_logits,
    h3grp2_probs24,
    perms24_to_marginals4x4,
    ranks4_to_perm_index,
    reprice_marginals4x4,
    scores_to_ranks4,
)


def h3grp2_predict(
    params: H3Grp2Params,
    grand_kyoku: jax.Array | np.ndarray | float,
    honba: jax.Array | np.ndarray | float,
    kyotaku: jax.Array | np.ndarray | float,
    scores: jax.Array | np.ndarray,
    init_wind: jax.Array | np.ndarray | None = None,
    *,
    round_limit: int = 7,
    west_round_enabled: bool = True,
    agariyame_enabled: bool = True,
    tobi_enabled: bool = True,
    target_score: float = H3GRP2_TARGET_SCORE,
    terminated: jax.Array | np.ndarray | bool | None = None,
    post_kyoku: bool = False,
    dealer: jax.Array | np.ndarray | int | None = None,
    dealer_continues: jax.Array | np.ndarray | bool = False,
    apply_layer0: bool = True,
    mode: UtilityMode = "arena",
    lambda_4th: float = 8.5,
    u4: jax.Array | np.ndarray | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """End-to-end H3GRP2 inference returning `(probs24, marginals_4x4, utility_4)`.

    P2-15: applies exact Layer-0 deterministic terminal ranking matching C++ `H3Grp2Mlp`:
    - When `post_kyoku=True` (or `dealer is not None`), evaluates `agari_game_ends_jax`
      (tobi, South-4/West termination, agariyame, West-4 cap) and advances `grand_kyoku`
      when `!dealer_continues` before MLP evaluation, matching `H3Grp2Mlp::eval_post_kyoku`.
    - Otherwise, checks `terminated`, `tobi` (`any(scores < 0)`), and round overflow past
      the maximum round, matching `H3Grp2Mlp::eval_state`.
    """
    sc = jnp.asarray(scores, dtype=jnp.float32)
    lead = sc.shape[:-1]
    gk_i = jnp.broadcast_to(jnp.asarray(grand_kyoku, dtype=jnp.int32), lead)
    dc = jnp.broadcast_to(jnp.asarray(dealer_continues, dtype=jnp.bool_), lead)
    is_post = bool(post_kyoku or (dealer is not None))

    if is_post:
        is_ended = agari_game_ends_jax(
            sc,
            gk_i,
            init_wind=init_wind,
            dealer=dealer,
            dealer_continues=dc,
            round_limit=round_limit,
            west_round_enabled=west_round_enabled,
            agariyame_enabled=agariyame_enabled,
            tobi_enabled=tobi_enabled,
            target_score=target_score,
        )
        gk_eval = jnp.where(dc, gk_i, gk_i + jnp.int32(1))
    else:
        tobi_end = jnp.any(sc < 0.0, axis=-1) if tobi_enabled else jnp.zeros(lead, dtype=jnp.bool_)
        max_gk = int(round_limit) + (H3GRP2_SUDDEN_DEATH_ROUNDS if west_round_enabled else 0)
        is_ended = tobi_end | (gk_i > jnp.int32(max_gk))
        gk_eval = gk_i

    if terminated is not None:
        is_ended = is_ended | jnp.broadcast_to(jnp.asarray(terminated, dtype=jnp.bool_), lead)

    x25 = encode_h3grp2_features(
        gk_eval,
        honba,
        kyotaku,
        sc,
        init_wind=init_wind,
        round_limit=round_limit,
        west_round_enabled=west_round_enabled,
    )
    mlp_probs24 = h3grp2_probs24(params, x25)
    if apply_layer0:
        ranks4 = scores_to_ranks4(sc, init_wind=init_wind)
        term_perm = ranks4_to_perm_index(ranks4, init_wind=init_wind)
        term_p24 = jax.nn.one_hot(term_perm, H3GRP2_OUT_DIM, dtype=jnp.float32)
        probs24 = jnp.where(is_ended[..., None], term_p24, mlp_probs24)
    else:
        probs24 = mlp_probs24
    marg = perms24_to_marginals4x4(probs24, init_wind=init_wind)
    util = reprice_marginals4x4(marg, u4=u4, mode=mode, lambda_4th=lambda_4th)
    return probs24, marg, util


def h3grp2_predict_post_kyoku(
    params: H3Grp2Params,
    round_num: jax.Array | np.ndarray | int,
    next_honba: jax.Array | np.ndarray | int,
    next_kyotaku: jax.Array | np.ndarray | int,
    scores: jax.Array | np.ndarray,
    init_wind: jax.Array | np.ndarray | None = None,
    *,
    dealer: jax.Array | np.ndarray | int | None = None,
    dealer_continues: jax.Array | np.ndarray | bool = False,
    round_limit: int = 7,
    west_round_enabled: bool = True,
    agariyame_enabled: bool = True,
    tobi_enabled: bool = True,
    target_score: float = H3GRP2_TARGET_SCORE,
    mode: UtilityMode = "arena",
    lambda_4th: float = 8.5,
    u4: jax.Array | np.ndarray | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Post-kyoku H3GRP2 evaluation matching C++ `H3Grp2Mlp::eval_post_kyoku` bit-for-bit."""
    return h3grp2_predict(
        params,
        round_num,
        next_honba,
        next_kyotaku,
        scores,
        init_wind=init_wind,
        round_limit=round_limit,
        west_round_enabled=west_round_enabled,
        agariyame_enabled=agariyame_enabled,
        tobi_enabled=tobi_enabled,
        target_score=target_score,
        post_kyoku=True,
        dealer=dealer,
        dealer_continues=dealer_continues,
        apply_layer0=True,
        mode=mode,
        lambda_4th=lambda_4th,
        u4=u4,
    )


def h3grp2_train_step(
    state: H3Grp2TrainState,
    *,
    x_cur: jax.Array,
    x_next: jax.Array,
    is_terminal: jax.Array,
    term_perm_idx: jax.Array,
    valid_mask: jax.Array | None = None,
    lr: float = 1.0e-3,
    weight_decay: float = 1.0e-4,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1.0e-8,
    ema_decay: float = 0.99,
    td_weight: float = 1.0,
    term_weight: float = 1.0,
    grad_clip: float = 1.0,
) -> tuple[H3Grp2TrainState, dict[str, jax.Array]]:
    """Single AdamW + EMA recalibration step (1-step Markov Bellman TD(0) + terminal CE)."""
    x_c = jnp.asarray(x_cur, dtype=jnp.float32)
    x_n = jnp.asarray(x_next, dtype=jnp.float32)
    is_term = jnp.asarray(is_terminal, dtype=jnp.bool_)
    t_idx = jnp.clip(jnp.asarray(term_perm_idx, dtype=jnp.int32), 0, H3GRP2_OUT_DIM - 1)
    valid = (
        jnp.ones(x_c.shape[:-1], dtype=jnp.bool_)
        if valid_mask is None
        else jnp.asarray(valid_mask, dtype=jnp.bool_)
    )

    q_boot = jax.lax.stop_gradient(h3grp2_probs24(state.ema_params, x_n))
    q_tgt = jnp.where(
        is_term[..., None], jax.nn.one_hot(t_idx, H3GRP2_OUT_DIM, dtype=jnp.float32), q_boot
    )
    m_td = (valid & (~is_term)).astype(jnp.float32)
    m_term = (valid & is_term).astype(jnp.float32)
    w_row = m_td * jnp.float32(td_weight) + m_term * jnp.float32(term_weight)
    w_denom = jnp.maximum(jnp.sum(w_row), 1.0)

    def _loss_fn(p: H3Grp2Params) -> tuple[jax.Array, dict[str, jax.Array]]:
        logits = h3grp2_logits(p, x_c)
        ce = -jnp.sum(q_tgt * jax.nn.log_softmax(logits, axis=-1), axis=-1)
        loss = jnp.sum(ce * w_row) / w_denom
        loss_td = jnp.sum(ce * m_td) / jnp.maximum(jnp.sum(m_td), 1.0)
        loss_term = jnp.sum(ce * m_term) / jnp.maximum(jnp.sum(m_term), 1.0)
        p_marg = perms24_to_marginals4x4(jax.nn.softmax(logits, axis=-1))
        q_marg = perms24_to_marginals4x4(q_tgt)
        brier = jnp.sum(
            jnp.mean(jnp.square(p_marg - q_marg), axis=(-2, -1)) * valid.astype(jnp.float32)
        ) / jnp.maximum(jnp.sum(valid.astype(jnp.float32)), 1.0)
        return loss, {"loss": loss, "loss_td": loss_td, "loss_term": loss_term, "brier_marg": brier}

    (_, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(state.params)
    sq_norm = sum((jnp.sum(g * g) for g in jax.tree.leaves(grads)), jnp.float32(0.0))
    grad_norm = jnp.sqrt(jnp.maximum(sq_norm, 0.0))
    nonfinite = ~jnp.isfinite(grad_norm)
    clip = jnp.where(
        grad_norm > jnp.float32(grad_clip),
        jnp.float32(grad_clip) / jnp.maximum(grad_norm, 1.0e-12),
        jnp.float32(1.0),
    )

    step_next = state.step + jnp.int32(1)
    step_f = step_next.astype(jnp.float32)
    bc1 = 1.0 - jnp.power(jnp.float32(beta1), step_f)
    bc2 = 1.0 - jnp.power(jnp.float32(beta2), step_f)

    p_out, m_out, v_out = [], [], []
    for name, w, g, m, v in zip(
        H3Grp2Params._fields, state.params, grads, state.adam_m, state.adam_v
    ):
        g_c = g * clip
        m_n = jnp.float32(beta1) * m + jnp.float32(1.0 - beta1) * g_c
        v_n = jnp.float32(beta2) * v + jnp.float32(1.0 - beta2) * (g_c * g_c)
        wd = jnp.float32(weight_decay) if name.startswith("w") else jnp.float32(0.0)
        w_n = w - jnp.float32(lr) * (
            (m_n / bc1) / (jnp.sqrt(v_n / bc2) + jnp.float32(eps)) + wd * w
        )
        p_out.append(jnp.where(nonfinite, w, w_n))
        m_out.append(jnp.where(nonfinite, m, m_n))
        v_out.append(jnp.where(nonfinite, v, v_n))

    new_params = H3Grp2Params(*p_out)
    new_ema = jax.tree.map(
        lambda e, p: jnp.where(
            nonfinite, e, jnp.float32(ema_decay) * e + jnp.float32(1.0 - ema_decay) * p
        ),
        state.ema_params,
        new_params,
    )
    new_state = H3Grp2TrainState(
        params=new_params,
        ema_params=new_ema,
        adam_m=H3Grp2Params(*m_out),
        adam_v=H3Grp2Params(*v_out),
        step=jnp.where(nonfinite, state.step, step_next),
    )
    aux["grad_norm"] = grad_norm
    aux["nonfinite"] = nonfinite.astype(jnp.float32)
    return new_state, aux


def _validate_h3grp2_numpy(params: H3Grp2Params) -> list[np.ndarray]:
    host = jax.device_get(params)
    arrays: list[np.ndarray] = []
    for (name, expected_shape), arr_raw in zip(_H3GRP2_SPEC, host):
        arr = np.ascontiguousarray(arr_raw, dtype="<f4")
        if tuple(arr.shape) != expected_shape:
            raise ValueError(f"H3GRP2 {name!r} shape {arr.shape} != {expected_shape}")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"H3GRP2 {name!r} contains non-finite values")
        arrays.append(arr)
    return arrays


def save_h3grp2_bin(path: str | Path, params: H3Grp2Params) -> int:
    """Atomically write `H3GRP2` binary (`91,772` bytes exact) matching C++ `H3Grp2Mlp` ABI."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    arrays = _validate_h3grp2_numpy(params)
    header = H3GRP2_MAGIC + H3GRP2_HEADER_STRUCT.pack(
        H3GRP2_VERSION, H3GRP2_IN_DIM, H3GRP2_H1, H3GRP2_H2, H3GRP2_OUT_DIM
    )
    blob = header + b"".join(arr.tobytes(order="C") for arr in arrays)
    if len(blob) != H3GRP2_BIN_BYTES:
        raise RuntimeError(f"H3GRP2 binary size mismatch: {len(blob)} != {H3GRP2_BIN_BYTES}")
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("wb") as f:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dst)
        with contextlib.suppress(OSError):
            dir_fd = os.open(str(dst.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
    except BaseException:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()
        raise
    return len(blob)


def load_h3grp2_bin(path: str | Path) -> H3Grp2Params:
    """Load and validate an `H3GRP2` (`91,772`-byte) binary checkpoint into `H3Grp2Params`."""
    data = Path(path).read_bytes()
    if len(data) < H3GRP2_HEADER_BYTES:
        raise ValueError(f"H3GRP2 binary too small ({len(data)} bytes): {path}")
    if data[: len(H3GRP2_MAGIC)] != H3GRP2_MAGIC:
        raise ValueError(f"Invalid H3GRP2 magic header in {path}: {data[:8]!r}")
    hdr = H3GRP2_HEADER_STRUCT.unpack_from(data, len(H3GRP2_MAGIC))
    expected_hdr = (H3GRP2_VERSION, H3GRP2_IN_DIM, H3GRP2_H1, H3GRP2_H2, H3GRP2_OUT_DIM)
    if hdr != expected_hdr:
        raise ValueError(f"Unsupported H3GRP2 header in {path}: got {hdr}, expected {expected_hdr}")
    if len(data) != H3GRP2_BIN_BYTES:
        raise ValueError(f"H3GRP2 size mismatch in {path}: {len(data)} != {H3GRP2_BIN_BYTES}")
    off = H3GRP2_HEADER_BYTES
    loaded: list[jax.Array] = []
    for name, shape in _H3GRP2_SPEC:
        count = int(math.prod(shape))
        arr = np.frombuffer(data, dtype="<f4", count=count, offset=off).reshape(shape).copy()
        off += count * 4
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite weight in H3GRP2 binary {path} tensor {name!r}")
        loaded.append(jnp.asarray(arr, dtype=jnp.float32))
    return H3Grp2Params(*loaded)


def save_h3grp2_safetensors(
    path: str | Path,
    params: H3Grp2Params,
    *,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Atomically save `H3Grp2Params` as F32 safetensors with H3GRP2 ABI metadata."""
    arrays = _validate_h3grp2_numpy(params)
    tensors = {
        f"h3grp2.{name}": np.ascontiguousarray(arr, dtype=np.float32)
        for (name, _), arr in zip(_H3GRP2_SPEC, arrays)
    }
    meta: dict[str, str] = {
        "format": "H3GRP2",
        "version": str(H3GRP2_VERSION),
        "d_in": str(H3GRP2_IN_DIM),
        "h1": str(H3GRP2_H1),
        "h2": str(H3GRP2_H2),
        "d_out": str(H3GRP2_OUT_DIM),
        "git_sha": get_git_sha(),
    }
    if metadata:
        for k, v in metadata.items():
            meta[str(k)] = str(v)
    save_safetensors_numpy(path, tensors, metadata=meta)


def load_h3grp2_safetensors(path: str | Path) -> tuple[H3Grp2Params, dict[str, str]]:
    """Load `H3Grp2Params` and metadata from an F32 safetensors checkpoint."""
    meta = load_safetensors_metadata(path)
    raw = st_load_numpy(str(path))
    loaded: list[jax.Array] = []
    for name, shape in _H3GRP2_SPEC:
        key = f"h3grp2.{name}"
        if key not in raw:
            raise KeyError(f"Missing H3GRP2 safetensors key {key!r} in {path}")
        arr = raw[key]
        if arr.dtype != np.float32 or tuple(arr.shape) != shape:
            raise ValueError(
                f"H3GRP2 tensor {key!r} mismatch: got ({arr.shape}, {arr.dtype}), expected ({shape}, float32)"
            )
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite value in {key!r} ({path})")
        loaded.append(jnp.asarray(np.ascontiguousarray(arr, dtype=np.float32), dtype=jnp.float32))
    return H3Grp2Params(*loaded), meta
