"""Breakthrough #1: Frozen-Trunk 3-Arm Belief Probe (Control vs BCE vs 34-Logit NWM)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_CUR = os.environ.get("LIBTPU_INIT_ARGS", "")
if "xla_tpu_scoped_vmem_limit_kib" not in _CUR:
    os.environ["LIBTPU_INIT_ARGS"] = f"{_CUR} --xla_tpu_scoped_vmem_limit_kib=98304".strip()
_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "hydra3_tpu")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import argparse  # noqa: E402
import contextlib  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import struct  # noqa: E402
import time  # noqa: E402
from collections.abc import Mapping  # noqa: E402
from typing import Any, NamedTuple  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax import lax  # noqa: E402

from hydra3_v8 import _runtime as rt  # noqa: E402

ParamsDict = dict[str, jax.Array]
FORBIDDEN_EVAL_SEEDS: frozenset[int] = frozenset((81000, 91000))
B1_KEYS = ("belief.w_b1_seat", "belief.w_b1_tile", "belief.w_b1_red5", "belief.b1_bias")
B2_KEYS = ("belief.w_b2_wait", "belief.b_b2_wait", "belief.w_b2_danger", "belief.b_b2_danger")
TIER_KEYS = ("belief.w_b2_tier", "belief.b_b2_tier")
BELIEF_KEYS = B1_KEYS + B2_KEYS
TENPAI_STRATA = ("all", "m=0", "m=1", "m=2", "m>=3", "riichi")
_ARMS = ("arm1_control", "arm2_bce", "arm3_nwm")
_TIER_ARM = "arm4_tier"
_OOD_TYPES = ("", "mortal0308", "epsilon760", "hydra711", "v72")
_BELIEF_RANK = 128
TIER_INIT_BIAS = -5.5
DEFAULT_TIER_MEAN_PTS = (0.0, 2000.0, 5200.0, 10000.0)


def validate_probe_seeds(train_seed: int, val_seed: int, ood_seed: int | None = None) -> None:
    """Reject canonical eval seeds (81000/91000) and identical train/val seeds."""
    for nm, v in (("train_seed", train_seed), ("val_seed", val_seed), ("ood_seed", ood_seed)):
        if v is not None and int(v) in FORBIDDEN_EVAL_SEEDS:
            raise ValueError(f"{nm}={v} forbidden (81000/91000 reserved for canonical eval)")
    if int(train_seed) == int(val_seed):
        raise ValueError(f"train_seed and val_seed must differ (both {train_seed})")


def u64_to_u32_pair_np(bits_u64: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(bits_u64, dtype=np.uint64)
    return a.view(np.uint32).reshape(*a.shape, 2)


def _unpack_bits(bits: Any) -> jax.Array:
    if isinstance(bits, np.ndarray) and bits.dtype == np.uint64:
        bits = u64_to_u32_pair_np(bits)
    a = jnp.asarray(bits)
    if a.ndim >= 1 and a.shape[-1] == 34:
        return (a.astype(jnp.float32) > 0.5).astype(jnp.float32)
    b32 = jnp.arange(32, dtype=jnp.uint32)[None, None, :]
    if a.ndim == 3 and a.shape[-1] == 2:
        b2 = jnp.arange(2, dtype=jnp.uint32)[None, None, :]
        lo = (((a[..., 0].astype(jnp.uint32)[..., None] >> b32) & 1) != 0).astype(jnp.float32)
        hi = (((a[..., 1].astype(jnp.uint32)[..., None] >> b2) & 1) != 0).astype(jnp.float32)
        return jnp.concatenate([lo, hi], axis=-1)
    if a.dtype == jnp.uint64:
        b34 = jnp.arange(34, dtype=jnp.uint64)[None, None, :]
        return (((a[..., None] >> b34) & jnp.uint64(1)) != 0).astype(jnp.float32)
    lo = (((a.astype(jnp.uint32)[..., None] >> b32) & 1) != 0).astype(jnp.float32)
    return jnp.concatenate([lo, jnp.zeros((*a.shape, 2), jnp.float32)], axis=-1)


def nwm_target_from_wait_bits(wait_bits_u64_b3: Any) -> tuple[jax.Array, jax.Array]:
    """Return `(y_f [B,3,34], y_empty [B,3])` normalized wait mass targets."""
    wm = _unpack_bits(wait_bits_u64_b3)
    cnt = jnp.sum(wm, axis=-1)
    rdy = cnt > 0.0
    yf = jnp.where(rdy[..., None], wm / jnp.maximum(cnt[..., None], jnp.float32(1.0)), 0.0)
    return yf, jnp.float32(1.0) - rdy.astype(jnp.float32)


def nwm_probs_from_logits(z_b3x34: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return `(q_f, p_tenpai, q_cond)` over ALL 34 faces (`z_empty=0`, never genbutsu-masked)."""
    z = z_b3x34.astype(jnp.float32)
    lse = jax.nn.logsumexp(z, axis=-1)
    log_z = jnp.logaddexp(jnp.float32(0.0), lse)
    return jnp.exp(z - log_z[..., None]), jax.nn.sigmoid(lse), jax.nn.softmax(z, axis=-1)


def nwm_loss_from_logits(z: jax.Array, bits: Any, mask: jax.Array | None = None) -> jax.Array:
    """Exact 34-logit NWM proper-scoring cross-entropy (`z_empty=0`, 0 extra params)."""
    yf, _ = nwm_target_from_wait_bits(bits)
    zf = z.astype(jnp.float32)
    loss = jnp.logaddexp(jnp.float32(0.0), jax.nn.logsumexp(zf, axis=-1)) - jnp.sum(yf * zf, -1)
    if mask is None:
        return jnp.mean(loss)
    w = jnp.maximum(mask.astype(jnp.float32), jnp.float32(0.0))
    wt = jnp.sum(w)
    inv = jnp.where(wt > 0.0, 1.0 / jnp.maximum(wt * float(loss.shape[1]), 1.0e-30), 0.0)
    return jnp.sum(loss * w[:, None]) * inv


def bce_belief_loss(
    logits: jax.Array, bits: Any, mask: jax.Array | None = None, pos_weight: float = 4.0
) -> jax.Array:
    """Exact weighted elementwise BCE matching `hydra3_tpu.rl_loss.bce_with_logits_mean`."""
    x, y, pw = logits.astype(jnp.float32), _unpack_bits(bits), float(pos_weight)
    if abs(pw - 1.0) <= 1.0e-7:
        loss = jax.nn.softplus(x) - x * y
    else:
        loss = (jnp.float32(pw) * y) * jax.nn.softplus(-x) + (1.0 - y) * jax.nn.softplus(x)
    if mask is None:
        return jnp.mean(loss)
    w = jnp.maximum(mask.astype(jnp.float32), jnp.float32(0.0))
    wt = jnp.sum(w)
    scale = float(loss.shape[1] * loss.shape[2])
    return jnp.sum(loss * w[:, None, None]) * jnp.where(
        wt > 0.0, 1.0 / jnp.maximum(wt * scale, 1.0e-30), 0.0
    )


def b1_kl_loss(b1_logits: jax.Array, b1_u8: jax.Array, mask: jax.Array | None = None) -> jax.Array:
    """Exact B1_CD1 generalized KL matching `hydra3_tpu.model.b1_cd1_fused_kl_loss`."""
    t = b1_u8.astype(jnp.float32)
    if mask is not None:
        t = jnp.where((mask.astype(jnp.float32) > 0.0)[:, None, None], t, 0.0)
    rs, cs = jnp.sum(t, axis=-1), jnp.sum(t, axis=-2)
    try:
        from hydra3_tpu.model import b1_cd1_fused_kl_loss

        return b1_cd1_fused_kl_loss(b1_logits, t, rs, cs, valid_mask=mask)
    except ImportError:
        log_r = jnp.where(rs > 0.0, jnp.log(jnp.maximum(rs, 1.0e-30)), -30.0)
        log_c = jnp.where(cs > 0.0, jnp.log(jnp.maximum(cs, 1.0e-30)), -30.0)
        lg = b1_logits.astype(jnp.float32)
        u = jnp.zeros_like(rs)
        v = jnp.zeros_like(cs)
        for _ in range(20):
            u = jnp.where(rs > 0.0, log_r - jax.nn.logsumexp(lg + v[:, None, :], axis=-1), -30.0)
            v = jnp.where(cs > 0.0, log_c - jax.nn.logsumexp(lg + u[:, :, None], axis=-2), -30.0)
        p = jnp.where(
            (rs[:, :, None] > 0.0) & (cs[:, None, :] > 0.0),
            jnp.exp(jnp.clip(lg + u[:, :, None] + v[:, None, :], -60.0, 20.0)),
            0.0,
        )
        kl = jnp.sum(
            jnp.where(t > 0.0, t * jnp.log(jnp.maximum(t, 1.0e-30) / jnp.maximum(p, 1.0e-30)), 0.0)
            - t
            + p,
            axis=(-2, -1),
        )
        n_tot = jnp.sum(rs, axis=-1)
        m = (n_tot > 0.0).astype(jnp.float32)
        if mask is not None:
            m = m * (mask.astype(jnp.float32) > 0.0).astype(jnp.float32)
        return jnp.sum(m * kl / jnp.maximum(n_tot, 1.0)) / jnp.maximum(jnp.sum(m), 1.0)


def bce_tenpai_and_cond_from_logits(z: jax.Array, bias: float = 0.0) -> tuple[jax.Array, jax.Array]:
    """Calibrated BCE noisy-OR `1 - prod(1 - sigmoid(z + bias))` and normalized wait probs."""
    zc = z.astype(jnp.float32) + jnp.float32(bias)
    pf, pt = jax.nn.sigmoid(zc), -jnp.expm1(-jnp.sum(jax.nn.softplus(zc), axis=-1))
    ps = jnp.sum(pf, axis=-1, keepdims=True)
    return pt, jnp.where(ps > 1.0e-12, pf / jnp.maximum(ps, 1.0e-12), jnp.float32(1.0 / 34.0))


def init_tier_head_params(width: int, *, init_bias: float = TIER_INIT_BIAS) -> ParamsDict:
    """Initialize opt-in Arm-4 anchored 3x34x4 base-point tier head (`9*W + 9` params)."""
    w_i = int(width)
    return {
        "belief.w_b2_tier": jnp.zeros((9, w_i), dtype=jnp.float32),
        "belief.b_b2_tier": jnp.full((9,), float(init_bias), dtype=jnp.float32),
    }


def tier_head_forward(tp: ParamsDict, enc: jax.Array) -> jax.Array:
    """Project frozen tile tokens `enc[:, 0:34, :]` to `[B, 3, 34, 3]` non-zero tier logits."""
    tiles = enc[:, 0:34, :].astype(jnp.bfloat16)
    w_tier = tp["belief.w_b2_tier"].astype(jnp.bfloat16)
    t_out = lax.dot_general(
        tiles, w_tier, (((2,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )
    t_out = t_out + tp["belief.b_b2_tier"].astype(jnp.float32)[None, None, :]
    return jnp.swapaxes(t_out.reshape(int(enc.shape[0]), 34, 3, 3), 1, 2)


def tier_probs_from_logits(z_b334: jax.Array) -> jax.Array:
    """Exact 4-class anchored softmax `[..., 4]` with tier-0 logit anchored at `z_0 = 0`."""
    z = z_b334.astype(jnp.float32)
    z0 = jnp.zeros((*z.shape[:-1], 1), dtype=jnp.float32)
    return jax.nn.softmax(jnp.concatenate([z0, z], axis=-1), axis=-1)


def tier_anchored_ce_loss(
    z_b334: jax.Array, tgt_tier_b334: Any, mask: jax.Array | None = None
) -> jax.Array:
    """Exact 4-class anchored cross-entropy (`z_0 = 0`) for `z [B,3,34,3]` & `tgt in {0..3}`."""
    z = z_b334.astype(jnp.float32)
    tgt = jnp.clip(jnp.asarray(tgt_tier_b334, dtype=jnp.int32), 0, 3)
    z0 = jnp.zeros((*z.shape[:-1], 1), dtype=jnp.float32)
    log_p = jax.nn.log_softmax(jnp.concatenate([z0, z], axis=-1), axis=-1)
    per_cell = -jnp.take_along_axis(log_p, tgt[..., None], axis=-1)[..., 0]
    if mask is None:
        return jnp.mean(per_cell)
    w = jnp.maximum(mask.astype(jnp.float32), jnp.float32(0.0))
    wt = jnp.sum(w)
    scale = float(per_cell.shape[1] * per_cell.shape[2])
    return jnp.sum(per_cell * w[:, None, None]) * jnp.where(
        wt > 0.0, 1.0 / jnp.maximum(wt * scale, 1.0e-30), 0.0
    )


def expected_ron_pts_from_tier_probs(q_b3344: jax.Array, tier_mean_pts: Any) -> jax.Array:
    """Compute `E[pts | I] = sum_{m=1}^3 q_m * tier_mean_pts[o, m]` -> `[B, 3, 34]`."""
    q_nz = jnp.asarray(q_b3344, dtype=jnp.float32)[..., 1:4]
    pts = jnp.asarray(tier_mean_pts, dtype=jnp.float32)
    pts_nz = pts[..., 1:4] if pts.shape[-1] == 4 else pts
    if pts_nz.ndim == 1:
        pts_b = pts_nz[None, None, None, :]
    elif pts_nz.ndim == 2:
        pts_b = pts_nz[None, :, None, :]
    elif pts_nz.ndim == 3:
        pts_b = pts_nz[:, :, None, :]
    else:
        pts_b = pts_nz
    return jnp.sum(q_nz * pts_b, axis=-1)


def _belief_heads_fwd(
    bp: ParamsDict, enc: jax.Array
) -> tuple[jax.Array, jax.Array | None, jax.Array, jax.Array]:
    try:
        from hydra3_tpu.model import belief_heads_forward

        return belief_heads_forward(bp, enc)
    except ImportError:
        w = int(enc.shape[2])
        tiles, zones = enc[:, 0:34, :].astype(jnp.bfloat16), enc[:, 35:39, :].astype(jnp.bfloat16)
        red5 = jnp.stack([tiles[:, 4], tiles[:, 13], tiles[:, 22]], axis=1)
        w_all = jnp.concatenate(
            [bp["belief.w_b1_tile"], bp["belief.w_b2_wait"], bp["belief.w_b2_danger"]], axis=0
        ).astype(jnp.bfloat16)
        t_out = lax.dot_general(
            tiles, w_all, (((2,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        s_bf = lax.dot_general(
            zones,
            bp["belief.w_b1_seat"].astype(jnp.bfloat16),
            (((2,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)
        w_r5 = bp["belief.w_b1_red5"].astype(jnp.bfloat16).reshape(3, _BELIEF_RANK, w)
        t3_bf = jnp.swapaxes(
            lax.dot_general(
                jnp.swapaxes(red5, 0, 1),
                w_r5,
                (((2,), (2,)), ((0,), (0,))),
                preferred_element_type=jnp.float32,
            ),
            0,
            1,
        ).astype(jnp.bfloat16)
        t37 = jnp.concatenate([t_out[:, :, :_BELIEF_RANK].astype(jnp.bfloat16), t3_bf], axis=1)
        b1_l = (
            lax.dot_general(
                s_bf, t37, (((2,), (2,)), ((0,), (0,))), preferred_element_type=jnp.float32
            )
            / math.sqrt(float(_BELIEF_RANK))
            + bp["belief.b1_bias"].astype(jnp.float32)[None, :, :]
        )
        b2w = (
            jnp.swapaxes(t_out[:, :, _BELIEF_RANK : _BELIEF_RANK + 3], 1, 2)
            + bp["belief.b_b2_wait"].astype(jnp.float32)[None, :, None]
        )
        b2d = (
            jnp.swapaxes(t_out[:, :, _BELIEF_RANK + 3 : _BELIEF_RANK + 6], 1, 2)
            + bp["belief.b_b2_danger"].astype(jnp.float32)[None, :, None]
        )
        return b1_l, None, b2w, b2d


def _atomic_write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    """Atomically write sorted JSON with fsync + rename so readers never observe partial files."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}")
    try:
        text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    except BaseException:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()
        raise


def extract_opp_meld_and_riichi_np(tok_pub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract `[B, 3]` int32 `opp_meld_counts` (0..4) and `[B, 3]` bool `opp_riichi`."""
    tok, sl = np.asarray(tok_pub), rt.TOK_OPP_SEAT_SLICE
    w_tok = int(tok.shape[-1])
    mc = rt._bf16_u16_to_f32(tok[:, sl, rt.TOK_SEAT_COL_MELD_COUNT_V71])
    if w_tok > rt.TOK_SEAT_COL_OPEN_MELD_COUNT:
        mc = np.maximum(mc, rt._bf16_u16_to_f32(tok[:, sl, rt.TOK_SEAT_COL_OPEN_MELD_COUNT]))
    rii = rt._bf16_u16_to_f32(tok[:, sl, rt.TOK_SEAT_COL_RIICHI_V71]) > 0.5
    if w_tok > rt.TOK_SEAT_COL_RIICHI:
        mc = np.maximum(mc, rt._bf16_u16_to_f32(tok[:, sl, rt.TOK_SEAT_COL_MELD_COUNT]))
        rii = rii | (rt._bf16_u16_to_f32(tok[:, sl, rt.TOK_SEAT_COL_RIICHI]) > 0.5)
    return np.clip(np.rint(mc * 4.0), 0, 4).astype(np.int32), np.asarray(rii, np.bool_)


class BeliefProbeEvalAccum:
    """Streaming accumulator for stratified tenpai, wait-anchor, danger, and B1 KL metrics."""

    def __init__(self, n_bins: int = 15) -> None:
        self.nb = int(n_bins)
        self.bn, self.bs = np.zeros(7, np.int64), np.zeros((7, 4), np.float64)
        self.bp, self.by = np.zeros((7, self.nb)), np.zeros((7, self.nb))
        self.wn, self.ws = np.zeros(2, np.int64), np.zeros((2, 5), np.float64)
        self.b1_sum, self.b1_rows = 0.0, 0

    @staticmethod
    def _bits_np(bits: Any) -> np.ndarray:
        a = np.asarray(bits)
        if a.ndim >= 1 and a.shape[-1] == 34:
            return (a.astype(np.float32) > 0.5).astype(np.float32)
        u = (
            a[..., 0].astype(np.uint64) | (a[..., 1].astype(np.uint64) << np.uint64(32))
            if (a.ndim == 3 and a.shape[-1] == 2)
            else a.astype(np.uint64)
        )
        sh = np.arange(34, dtype=np.uint64)
        return (((u[..., None] >> sh) & np.uint64(1)) != 0).astype(np.float32)

    def _add_bin(self, s: int, probs: np.ndarray, targets: np.ndarray) -> None:
        p, y = np.asarray(probs, np.float64).ravel(), np.asarray(targets, np.float64).ravel()
        if p.size == 0:
            return
        pc = np.clip(p, 1.0e-7, 1.0 - 1.0e-7)
        nll = float(-np.sum(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))
        self.bn[s] += int(p.size)
        self.bs[s] += (nll, float(np.sum((p - y) ** 2)), float(np.sum(p)), float(np.sum(y)))
        bi = np.clip(np.floor(p * self.nb).astype(np.int64), 0, self.nb - 1)
        self.bp[s] += np.bincount(bi, weights=p, minlength=self.nb)
        self.by[s] += np.bincount(bi, weights=y, minlength=self.nb)

    def update_tenpai_wait(
        self, pt: Any, qc: Any, bits: Any, mc: Any, rii: Any, hm: Any = None
    ) -> None:
        p, q, wm = np.asarray(pt, np.float64), np.asarray(qc, np.float64), self._bits_np(bits)
        m_c, ri = np.asarray(mc, np.int32), np.asarray(rii, np.bool_)
        v = (
            np.ones(p.shape, np.bool_)
            if hm is None
            else np.broadcast_to(np.asarray(hm, np.bool_)[:, None], p.shape)
        )
        rdy = np.sum(wm, axis=-1) > 0.5
        yr = rdy.astype(np.float64)
        ms = (v, v & (m_c == 0), v & (m_c == 1), v & (m_c == 2), v & (m_c >= 3), v & ri)
        for s, m in enumerate(ms):
            if np.any(m):
                self._add_bin(s, p[m], yr[m])
        for s, m in enumerate((v & rdy, v & rdy & ri)):
            if np.any(m):
                qm, w_m = q[m], wm[m].astype(np.float64)
                yc = w_m / np.maximum(np.sum(w_m, axis=-1, keepdims=True), 1.0)
                ws = np.take_along_axis(w_m, np.argsort(-qm, axis=-1, kind="stable"), axis=-1) > 0.5
                nll = float(-np.sum(yc * np.log(np.clip(qm, 1.0e-12, 1.0))))
                hits = tuple(float(np.sum(np.any(ws[:, :k], -1))) for k in (1, 3, 5))
                self.wn[s] += int(qm.shape[0])
                self.ws[s] += (nll, *hits, float(np.sum(w_m * qm)))

    def update_danger_b1(self, pd: Any, bits: Any, b1_kl: float, hm: Any = None) -> None:
        p, d = np.asarray(pd, np.float64), self._bits_np(bits)
        m = None if hm is None else np.asarray(hm, np.bool_)
        nr = int(p.shape[0]) if m is None else int(np.sum(m))
        if nr > 0:
            self._add_bin(6, p if m is None else p[m], d if m is None else d[m])
            if math.isfinite(float(b1_kl)):
                self.b1_sum += float(b1_kl) * float(nr)
                self.b1_rows += nr

    def finalize(self) -> dict[str, Any]:
        bk = ("nll", "brier", "mean_pred", "true_rate")
        wk = ("cond_nll", "top1_hit", "top3_hit", "top5_hit", "mean_wait_mass")

        def _fb(s: int) -> dict[str, Any]:
            n = int(self.bn[s])
            iv = 1.0 / n if n > 0 else 0.0
            ece = float(np.sum(np.abs(self.bp[s] - self.by[s])) * iv)
            return {"count": n, "ece": ece, **{bk[i]: float(self.bs[s, i] * iv) for i in range(4)}}

        def _fw(s: int) -> dict[str, Any]:
            n = int(self.wn[s])
            iv = 1.0 / n if n > 0 else 0.0
            return {"count": n, **{wk[i]: float(self.ws[s, i] * iv) for i in range(5)}}

        return {
            "tenpai": {nm: _fb(i) for i, nm in enumerate(TENPAI_STRATA)},
            "wait_anchor": {"all": _fw(0), "riichi": _fw(1)},
            "b2_danger": _fb(6),
            "b1_kl": float(self.b1_sum / self.b1_rows) if self.b1_rows > 0 else 0.0,
        }


def compute_tenpai_wait_metrics(
    pt: Any, qc: Any, bits: Any, mc: Any, rii: Any, hm: Any = None, *, n_bins: int = 15
) -> dict[str, Any]:
    """Compute exact stratified tenpai calibration (`m=0..3+`, `riichi`) & wait-anchor metrics."""
    acc = BeliefProbeEvalAccum(n_bins=n_bins)
    acc.update_tenpai_wait(pt, qc, bits, mc, rii, hm)
    r = acc.finalize()
    return {"tenpai": r["tenpai"], "wait_anchor": r["wait_anchor"]}


class TierStatsAccum:
    """Streaming training-split accumulator for empirical per-opponent tier & global Ron means."""

    def __init__(self) -> None:
        self.t_cnt = np.zeros((3, 4), dtype=np.int64)
        self.t_sum = np.zeros((3, 4), dtype=np.float64)
        self.pos_cnt = 0
        self.pos_sum = 0.0

    def update(self, ron_tier: Any, ron_pts: Any, mask: Any = None) -> None:
        t = np.asarray(ron_tier, dtype=np.int32)
        p = np.asarray(ron_pts, dtype=np.float64)
        if mask is not None:
            m = np.asarray(mask, dtype=np.bool_)
            t, p = t[m], p[m]
        if t.size == 0:
            return
        for o in range(3):
            to, po = t[:, o, :], p[:, o, :]
            for c in range(4):
                mc = to == c
                n = int(np.sum(mc))
                if n > 0:
                    self.t_cnt[o, c] += n
                    self.t_sum[o, c] += float(np.sum(po[mc]))
        pm = t > 0
        np_pos = int(np.sum(pm))
        if np_pos > 0:
            self.pos_cnt += np_pos
            self.pos_sum += float(np.sum(p[pm]))

    def finalize(self) -> tuple[np.ndarray, float]:
        means = np.tile(np.asarray(DEFAULT_TIER_MEAN_PTS, dtype=np.float64)[None, :], (3, 1))
        means[:, 0] = 0.0
        for c in (1, 2, 3):
            tot_c = int(np.sum(self.t_cnt[:, c]))
            g_c = (
                float(np.sum(self.t_sum[:, c]) / tot_c)
                if tot_c > 0
                else float(DEFAULT_TIER_MEAN_PTS[c])
            )
            for o in range(3):
                means[o, c] = (
                    float(self.t_sum[o, c] / self.t_cnt[o, c]) if self.t_cnt[o, c] > 0 else g_c
                )
        g_pos = (
            float(self.pos_sum / self.pos_cnt)
            if self.pos_cnt > 0
            else float(DEFAULT_TIER_MEAN_PTS[2])
        )
        return means.astype(np.float32), g_pos


class TierHeadEvalAccum:
    """Streaming evaluator for Arm-4 tier NLL/Brier & settlement MSE vs value-blind factored."""

    def __init__(self, tier_mean_pts: Any, global_mean_pts: float) -> None:
        arr = np.asarray(tier_mean_pts, dtype=np.float64)
        if arr.ndim == 1:
            arr = np.tile(arr[None, :], (3, 1))
        if arr.shape[-1] == 3:
            arr = np.concatenate([np.zeros((arr.shape[0], 1), dtype=np.float64), arr], axis=-1)
        self.tier_mean_pts = np.ascontiguousarray(arr, dtype=np.float64)
        self.tier_mean_pts[:, 0] = 0.0
        self.global_mean_pts = float(global_mean_pts)
        self.n_cells = 0
        self.n_pos = 0
        self.tier_counts = np.zeros(4, dtype=np.int64)
        self.nll_sum = 0.0
        self.brier_sum = 0.0
        self.tier_sq_err = 0.0
        self.fact_sq_err = 0.0
        self.tier_pos_sq_err = 0.0
        self.fact_pos_sq_err = 0.0

    def update(
        self, q_tier: Any, p_danger: Any, ron_tier: Any, ron_pts: Any, mask: Any = None
    ) -> None:
        q = np.asarray(q_tier, dtype=np.float64)
        pd = np.asarray(p_danger, dtype=np.float64)
        t = np.clip(np.asarray(ron_tier, dtype=np.int32), 0, 3)
        y_pts = np.asarray(ron_pts, dtype=np.float64)
        if mask is not None:
            m = np.asarray(mask, dtype=np.bool_)
            q, pd, t, y_pts = q[m], pd[m], t[m], y_pts[m]
        if t.size == 0:
            return
        qc = np.clip(q, 1.0e-12, 1.0)
        p_true = np.take_along_axis(qc, t[..., None], axis=-1)[..., 0]
        self.nll_sum += float(-np.sum(np.log(p_true)))
        oh = np.eye(4, dtype=np.float64)[t]
        self.brier_sum += float(np.sum((q - oh) ** 2))
        pred_pts = np.sum(q[..., 1:4] * self.tier_mean_pts[None, :, None, 1:4], axis=-1)
        fact_pts = pd * self.global_mean_pts
        err_t = (pred_pts - y_pts) ** 2
        err_f = (fact_pts - y_pts) ** 2
        self.tier_sq_err += float(np.sum(err_t))
        self.fact_sq_err += float(np.sum(err_f))
        pos_m = t > 0
        if np.any(pos_m):
            self.n_pos += int(np.sum(pos_m))
            self.tier_pos_sq_err += float(np.sum(err_t[pos_m]))
            self.fact_pos_sq_err += float(np.sum(err_f[pos_m]))
        self.n_cells += int(t.size)
        self.tier_counts += np.bincount(t.ravel(), minlength=4)

    def finalize(self) -> dict[str, Any]:
        inv = 1.0 / self.n_cells if self.n_cells > 0 else 0.0
        inv_p = 1.0 / self.n_pos if self.n_pos > 0 else 0.0
        t_mse = float(self.tier_sq_err * inv)
        f_mse = float(self.fact_sq_err * inv)
        gain_pct = float(100.0 * (f_mse - t_mse) / f_mse) if f_mse > 1.0e-12 else 0.0
        return {
            "count": int(self.n_cells),
            "pos_count": int(self.n_pos),
            "tier_counts": [int(x) for x in self.tier_counts.tolist()],
            "tier_nll": float(self.nll_sum * inv),
            "tier_brier": float(self.brier_sum * inv),
            "settlement_pts_mse": t_mse,
            "factored_pts_mse": f_mse,
            "settlement_pts_mse_gain_pct": gain_pct,
            "settlement_pos_mse": float(self.tier_pos_sq_err * inv_p),
            "factored_pos_mse": float(self.fact_pos_sq_err * inv_p),
            "global_mean_pts": self.global_mean_pts,
            "tier_mean_pts": self.tier_mean_pts.tolist(),
        }


def compute_tier_head_metrics(
    q_tier: Any,
    p_danger: Any,
    ron_tier: Any,
    ron_pts: Any,
    tier_mean_pts: Any,
    global_mean_pts: float,
    mask: Any = None,
) -> dict[str, Any]:
    """Compute exact tier NLL, Brier, and settlement MSE vs value-blind factored baseline."""
    acc = TierHeadEvalAccum(tier_mean_pts, global_mean_pts)
    acc.update(q_tier, p_danger, ron_tier, ron_pts, mask)
    return acc.finalize()


def hash_non_belief_params(params: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 over all sorted non-`belief.*` parameter arrays."""
    h = hashlib.sha256()
    for k in sorted(params):
        if not k.startswith(("belief.", "_")):
            v = params[k]
            a = np.ascontiguousarray(
                jax.device_get(v) if isinstance(v, jax.Array) else v, np.float32
            )
            h.update(k.encode("utf-8") + str(a.shape).encode("ascii") + a.tobytes())
    return h.hexdigest()


def cosine_lr(
    step: int, total: int, peak: float = 3e-3, min_lr: float = 1e-4, warmup: int = 50
) -> float:
    if warmup > 0 and step <= warmup:
        return float(peak) * (float(max(1, step)) / float(warmup))
    p = min(1.0, max(0.0, float(step - warmup) / float(max(1, total - warmup))))
    return float(min_lr) + 0.5 * (float(peak) - float(min_lr)) * (1.0 + math.cos(math.pi * p))


class ProbeOptState(NamedTuple):
    step: jax.Array
    m: ParamsDict
    v: ParamsDict


def init_probe_opt_state(bp: ParamsDict) -> ProbeOptState:
    z = {k: jnp.zeros_like(v, dtype=jnp.float32) for k, v in bp.items()}
    return ProbeOptState(jnp.int32(0), z, {k: jnp.zeros_like(v) for k, v in z.items()})


def probe_train_step_on_enc(
    a2_p: ParamsDict,
    a2_o: ProbeOptState,
    a3_p: ParamsDict,
    a3_o: ProbeOptState,
    enc: jax.Array,
    b1: jax.Array,
    b2w: Any,
    b2d: Any,
    hm: jax.Array,
    lr: jax.Array,
    *,
    wd: float = 1e-3,
    grad_clip: float = 1.0,
    bce_wait_pos_weight: float = 4.0,
    refresh_b1: bool = False,
    b1_weight: float = 1.0,
) -> tuple[ParamsDict, ProbeOptState, ParamsDict, ProbeOptState, dict[str, jax.Array]]:
    """Simultaneously step Arm 2 (BCE) and Arm 3 (NWM) on the exact same frozen `enc`."""
    enc_sg, keys = lax.stop_gradient(enc), (BELIEF_KEYS if refresh_b1 else B2_KEYS)

    def _loss(bp: ParamsDict, nwm: bool) -> tuple[jax.Array, tuple[jax.Array, ...]]:
        b1_l, _, bw_l, bd_l = _belief_heads_fwd(bp, enc_sg)
        lw = (
            nwm_loss_from_logits(bw_l, b2w, hm)
            if nwm
            else bce_belief_loss(bw_l, b2w, hm, bce_wait_pos_weight)
        )
        ld = bce_belief_loss(bd_l, b2d, hm, 1.0)
        lb = b1_kl_loss(b1_l, b1, hm) if refresh_b1 else jnp.float32(0.0)
        return lw + ld + jnp.float32(b1_weight) * lb, (lw, ld, lb)

    def _step(p: ParamsDict, g: ParamsDict, o: ProbeOptState) -> tuple[Any, Any, jax.Array]:
        sn = o.step + jnp.int32(1)
        sf = sn.astype(jnp.float32)
        bc1, bc2 = 1.0 / (1.0 - jnp.power(0.9, sf)), 1.0 / (1.0 - jnp.power(0.999, sf))
        sq = sum((jnp.sum(g[k].astype(jnp.float32) ** 2) for k in keys), jnp.float32(0.0))
        gn = jnp.sqrt(sq + jnp.float32(1.0e-12))
        sc = jnp.where(gn > grad_clip, grad_clip / gn, jnp.float32(1.0))
        np_d, nm_d, nv_d = dict(p), dict(o.m), dict(o.v)
        for k in keys:
            gk = g[k].astype(jnp.float32) * sc
            mk, vk = 0.9 * o.m[k] + 0.1 * gk, 0.999 * o.v[k] + 0.001 * (gk * gk)
            wk = p[k].astype(jnp.float32)
            leaf = k.rsplit(".", 1)[-1]
            allow_wd = not (leaf.startswith("b_") or leaf == "b1_bias")
            wt = lr * jnp.float32(wd) * wk if (wd > 0.0 and allow_wd) else 0.0
            upd = wk - lr * ((mk * bc1) / (jnp.sqrt(vk * bc2) + 1.0e-8)) - wt
            np_d[k], nm_d[k], nv_d[k] = upd.astype(p[k].dtype), mk, vk
        return np_d, ProbeOptState(sn, nm_d, nv_d), gn

    (_, (w2, d2, b1_2)), g2 = jax.value_and_grad(_loss, has_aux=True)(a2_p, False)
    (_, (w3, d3, b1_3)), g3 = jax.value_and_grad(_loss, has_aux=True)(a3_p, True)
    p2, o2, gn2 = _step(a2_p, g2, a2_o)
    p3, o3, gn3 = _step(a3_p, g3, a3_o)
    m = {"arm2_wait_loss": w2, "arm2_danger_loss": d2, "arm2_b1_kl": b1_2, "arm2_gnorm": gn2}
    m.update(arm3_nwm_loss=w3, arm3_danger_loss=d3, arm3_b1_kl=b1_3, arm3_gnorm=gn3)
    return p2, o2, p3, o3, m


def tier_train_step_on_enc(
    tp: ParamsDict,
    to: ProbeOptState,
    enc: jax.Array,
    tgt_tier: Any,
    hm: jax.Array,
    lr: jax.Array,
    *,
    wd: float = 1e-3,
    grad_clip: float = 1.0,
) -> tuple[ParamsDict, ProbeOptState, dict[str, jax.Array]]:
    """Step opt-in Arm-4 anchored 3x34x4 tier head on frozen `enc` (zero trunk grad)."""
    enc_sg = lax.stop_gradient(enc)

    def _loss(p: ParamsDict) -> jax.Array:
        return tier_anchored_ce_loss(tier_head_forward(p, enc_sg), tgt_tier, hm)

    loss_val, g = jax.value_and_grad(_loss)(tp)
    sn = to.step + jnp.int32(1)
    sf = sn.astype(jnp.float32)
    bc1, bc2 = 1.0 / (1.0 - jnp.power(0.9, sf)), 1.0 / (1.0 - jnp.power(0.999, sf))
    sq = sum((jnp.sum(g[k].astype(jnp.float32) ** 2) for k in TIER_KEYS), jnp.float32(0.0))
    gn = jnp.sqrt(sq + jnp.float32(1.0e-12))
    sc = jnp.where(gn > grad_clip, grad_clip / gn, jnp.float32(1.0))
    np_d, nm_d, nv_d = dict(tp), dict(to.m), dict(to.v)
    for k in TIER_KEYS:
        gk = g[k].astype(jnp.float32) * sc
        mk, vk = 0.9 * to.m[k] + 0.1 * gk, 0.999 * to.v[k] + 0.001 * (gk * gk)
        wk = tp[k].astype(jnp.float32)
        leaf = k.rsplit(".", 1)[-1]
        allow_wd = not leaf.startswith("b_")
        wt = lr * jnp.float32(wd) * wk if (wd > 0.0 and allow_wd) else 0.0
        upd = wk - lr * ((mk * bc1) / (jnp.sqrt(vk * bc2) + 1.0e-8)) - wt
        np_d[k], nm_d[k], nv_d[k] = upd.astype(tp[k].dtype), mk, vk
    return np_d, ProbeOptState(sn, nm_d, nv_d), {"arm4_tier_loss": loss_val, "arm4_gnorm": gn}


def _write_safetensors_atomic(
    path: Path, tensors: Mapping[str, np.ndarray], meta: Mapping[str, str], cfg: Any
) -> None:
    try:
        from hydra3_tpu.safetensors_io import save_safetensors_params

        save_safetensors_params(
            path, {k: jnp.asarray(v) for k, v in tensors.items()}, metadata=dict(meta), cfg=cfg
        )
    except ImportError:
        hdr: dict[str, Any] = {"__metadata__": {str(k): str(v) for k, v in meta.items()}}
        chunks: list[bytes] = []
        off = 0
        for k in sorted(tensors):
            arr = np.ascontiguousarray(tensors[k], dtype=np.float32)
            raw = arr.tobytes()
            hdr[k] = {
                "dtype": "F32",
                "shape": list(arr.shape),
                "data_offsets": [off, off + len(raw)],
            }
            chunks.append(raw)
            off += len(raw)
        hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
        tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
        with open(tmp, "wb") as fh:
            fh.write(struct.pack("<Q", len(hb)) + hb)
            fh.writelines(chunks)
        os.replace(tmp, path)


def read_safetensors_meta_and_tensors(
    path: str | Path,
) -> tuple[dict[str, str], dict[str, np.ndarray]]:
    """Read safetensors `__metadata__` and F32 tensors (uses `safetensors` lib when present)."""
    try:
        from safetensors import safe_open as st_open

        with st_open(str(path), framework="numpy") as f:
            ks = list(f.keys())
            return dict(f.metadata() or {}), {k: np.ascontiguousarray(f.get_tensor(k)) for k in ks}
    except ImportError:
        raw = Path(path).read_bytes()
        n = int(struct.unpack("<Q", raw[:8])[0])
        hdr = json.loads(raw[8 : 8 + n].decode("utf-8"))
        meta = dict(hdr.pop("__metadata__", {}))
        pay = memoryview(raw)[8 + n :]
        out = {}
        for k, info in hdr.items():
            s, e = info["data_offsets"]
            out[k] = np.frombuffer(pay[s:e], dtype=np.float32).reshape(info["shape"]).copy()
        return meta, out


def save_probe_checkpoints(
    actor_params: Mapping[str, Any],
    cfg: Any,
    base_meta: Mapping[str, str],
    trunk_sha: str,
    arm2_b: ParamsDict,
    arm3_b: ParamsDict,
    out_dir: str | Path,
    *,
    bce_wait_pos_weight: float = 4.0,
) -> tuple[Path, Path]:
    """Assert 100% bit-exact frozen trunk SHA-256 and write Arm 2/3 safetensors checkpoints."""
    base_np = {
        k: np.ascontiguousarray(jax.device_get(v) if isinstance(v, jax.Array) else v, np.float32)
        for k, v in actor_params.items()
        if not k.startswith("_")
    }
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    res: list[Path] = []
    specs = (
        ("belief_bce.safetensors", arm2_b, "bce", f"{float(bce_wait_pos_weight):.1f}"),
        ("belief_nwm.safetensors", arm3_b, "norm_wait_mass", "1.0"),
    )
    for fn, bp, mode, pw_s in specs:
        bp_np = {k: np.ascontiguousarray(jax.device_get(v), np.float32) for k, v in bp.items()}
        merged = {**base_np, **bp_np}
        if (sha := hash_non_belief_params(merged)) != trunk_sha:
            raise RuntimeError(f"Trunk mutated for {fn}: {trunk_sha} != {sha}")
        meta = dict(base_meta)
        meta.update(b2_mode=mode, b2_pos_weight=pw_s, b2_danger_pos_weight="1.0", trunk_sha256=sha)
        dst = out_p / fn
        _write_safetensors_atomic(dst, merged, meta, cfg)
        res.append(dst)
    return res[0], res[1]


def save_tier_probe_checkpoint(
    actor_params: Mapping[str, Any],
    cfg: Any,
    base_meta: Mapping[str, str],
    trunk_sha: str,
    arm3_b: ParamsDict,
    arm4_tier: ParamsDict,
    out_dir: str | Path,
) -> Path:
    """Assert bit-exact frozen trunk SHA-256 and write `belief_nwm_tier.safetensors`."""
    base_np = {
        k: np.ascontiguousarray(jax.device_get(v) if isinstance(v, jax.Array) else v, np.float32)
        for k, v in actor_params.items()
        if not k.startswith("_")
    }
    arm3_np = {k: np.ascontiguousarray(jax.device_get(v), np.float32) for k, v in arm3_b.items()}
    tier_np = {k: np.ascontiguousarray(jax.device_get(v), np.float32) for k, v in arm4_tier.items()}
    merged = {**base_np, **arm3_np, **tier_np}
    if (sha := hash_non_belief_params(merged)) != trunk_sha:
        raise RuntimeError(f"Trunk mutated for belief_nwm_tier.safetensors: {trunk_sha} != {sha}")
    meta = dict(base_meta)
    meta.update(
        b2_mode="norm_wait_mass",
        b2_pos_weight="1.0",
        b2_danger_pos_weight="1.0",
        b2_tier_mode="anchored_3x34x4",
        trunk_sha256=sha,
    )
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    dst = out_p / "belief_nwm_tier.safetensors"
    _write_safetensors_atomic(dst, merged, meta, cfg)
    return dst


def build_persistent_lane_policy_table(batch_size: int, num_opps: int) -> np.ndarray:
    """Build fixed `[B, 4]` int32 seat->policy map (0=Hero, 1..M=opp); never rotates mid-kyoku."""
    b_i, m_i = int(batch_size), int(num_opps)
    tbl = np.zeros((b_i, 4), np.int32)
    if m_i <= 0:
        return tbl
    half = b_i // 2
    for g in range(b_i):
        hs, bo = g & 3, (g // 4) % m_i
        for o in range(3):
            tbl[g, (hs + 1 + o) & 3] = 1 + (bo if g < half else ((bo + o) % m_i))
    return tbl


def _fwd(p_in: Any, cfg: Any, inp: Mapping[str, Any], ops: Any, act: bool) -> Any:
    from hydra3_tpu import eval_tpu
    from hydra3_tpu import model as tmodel

    p_d = p_in if isinstance(p_in, dict) else eval_tpu.eval_infer_params_to_dict(p_in)
    te, cf = inp.get("te"), inp.get("cf")
    has_ext, has_cf = bool(cfg.has_tok_ext), bool(cfg.has_cand_feat)
    kw: dict[str, Any] = {"events_u32": inp["ev"], "event_lens": inp["el"]}
    kw.update(skip_value_head=True, skip_belief_heads=True, kernel_ops=ops)
    if te is not None and has_ext:
        kw["tokens_ext_bf16"] = lax.bitcast_convert_type(te, jnp.bfloat16)
    if act:
        lc = jnp.maximum(inp["lc"], jnp.int32(1))
        kw.update(desc_bk=inp["db"], legal_counts=lc, return_dense_bk=True)
        if cf is not None and has_cf:
            kw["cand_feat_bf16"] = lax.bitcast_convert_type(cf, jnp.bfloat16)
    return tmodel.forward_model(p_d, cfg, lax.bitcast_convert_type(inp["tok"], jnp.bfloat16), **kw)


def _act_jit(cfg: Any, ops: Any, temp: float = 0.0) -> Any:
    @jax.jit
    def _fn(p_in: Any, inp: dict[str, jax.Array], rng: jax.Array) -> tuple[jax.Array, jax.Array]:
        lg = _fwd(p_in, cfg, inp, ops, True).action_logits.astype(jnp.float32)
        lc = jnp.maximum(inp["lc"], jnp.int32(1))
        if temp > 0.0:
            from hydra3_tpu.rl_loss import sample_gumbel_actions_dense_bk

            rng, sub = jax.random.split(rng)
            return sample_gumbel_actions_dense_bk(sub, lg, None, lc, temperature=temp)[0], rng
        ok = jnp.arange(32, dtype=jnp.int32)[None, :] < lc[:, None]
        return jnp.argmax(jnp.where(ok, lg, jnp.float32(-1.0e30)), -1).astype(jnp.int32), rng

    return _fn


class _BatchBuf:
    def __init__(self, bs: int) -> None:
        self.bs, self.n, self.buf = int(bs), 0, {}

    def push(self, rec: Mapping[str, np.ndarray]) -> None:
        mc, rii = extract_opp_meld_and_riichi_np(rec["tok_pub"])
        for k, a in (*rec.items(), ("opp_meld_counts", mc), ("opp_riichi", rii)):
            self.buf.setdefault(k, []).append(a)
        self.n += int(rec["tok_pub"].shape[0])

    def pop(self, pad: bool = False) -> dict[str, np.ndarray] | None:
        if self.n < self.bs and not (pad and self.n > 0):
            return None
        tk, out, rem = min(self.n, self.bs), {}, {}
        for k, ps in self.buf.items():
            c = np.concatenate(ps, axis=0)
            pw = ((0, self.bs - tk),) + ((0, 0),) * (c.ndim - 1)
            out[k] = np.ascontiguousarray(c[:tk] if tk == self.bs else np.pad(c[:tk], pw))
            if c.shape[0] > tk:
                rem[k] = [c[tk:]]
        self.buf, self.n = rem, self.n - tk
        out["hero_mask"] = np.arange(self.bs) < tk
        return out


def format_calibration_summary(report: Mapping[str, Any]) -> str:
    """Print NLL, Brier, and ECE on EVERY bucket (`all`, `m=0..3+`, `riichi`), waits, danger, B1."""
    lines = ["[belief-probe-v8] Offline Calibration Summary"]
    for sp_nm in ("val", "ood"):
        sp = report.get(sp_nm)
        if not isinstance(sp, Mapping):
            continue
        lines.append(f"  Split: {sp_nm}")
        for arm in _ARMS:
            a = sp.get(arm)
            if not isinstance(a, Mapping):
                continue
            tp, wa, dg = a["tenpai"], a["wait_anchor"], a["b2_danger"]
            w0, wr = wa["all"], wa["riichi"]
            lines.append(
                f"    {arm:12s} | wait NLL={w0['cond_nll']:.4f} t1/3/5={w0['top1_hit']:.3f}/"
                f"{w0['top3_hit']:.3f}/{w0['top5_hit']:.3f} mass={w0['mean_wait_mass']:.3f} | "
                f"rii_w NLL={wr['cond_nll']:.4f} t1={wr['top1_hit']:.3f} | "
                f"danger NLL={dg['nll']:.4f} Brier={dg['brier']:.4f} ECE={dg['ece']:.4f} | "
                f"b1={a['b1_kl']:.4f}"
            )
            for st in TENPAI_STRATA:
                s = tp[st]
                lines.append(
                    f"      tenpai[{st:6s}] n={s['count']:6d} NLL={s['nll']:.4f} "
                    f"Brier={s['brier']:.4f} ECE={s['ece']:.4f} "
                    f"pred={s['mean_pred']:.3f} true={s['true_rate']:.3f}"
                )
        t_rep = sp.get(_TIER_ARM)
        if isinstance(t_rep, Mapping):
            lines.append(
                f"    {_TIER_ARM:12s} | tier NLL={t_rep['tier_nll']:.4f} "
                f"Brier={t_rep['tier_brier']:.4f} | "
                f"pts_mse={t_rep['settlement_pts_mse']:.1f} vs "
                f"factored={t_rep['factored_pts_mse']:.1f} "
                f"(gain={t_rep['settlement_pts_mse_gain_pct']:+.2f}%) "
                f"pos={t_rep['pos_count']}"
            )
    return "\n".join(lines)


def _stage(
    b: Mapping[str, np.ndarray], sh: Any, with_b2: bool = False, with_tier: bool = False
) -> dict[str, jax.Array]:
    d: dict[str, Any] = {"tok": b["tok_pub"], "ev": b["events_u32"], "el": b["event_lens"]}
    d.update(b1=b["b1_cd1_u8"], hm=b["hero_mask"])
    if "tok_ext" in b:
        d["te"] = b["tok_ext"]
    if with_b2:
        d["b2w"] = u64_to_u32_pair_np(b["b2_wait_u64"])
        d["b2d"] = u64_to_u32_pair_np(b["b2_danger_u64"])
    if with_tier and "ron_tier_u8" in b:
        d["rtier"] = b["ron_tier_u8"]
        d["rhm"] = np.asarray(b["hero_mask"], np.bool_) & (
            np.asarray(b["ron_valid_u8"], np.uint8) > 0
        )
    return jax.device_put(d, sh)


def _eval_batch(
    ejit: Any,
    hp: Any,
    arms: Any,
    b: Mapping[str, np.ndarray],
    acc: dict[str, Any],
    sh: Any,
    tier_acc: TierHeadEvalAccum | None = None,
) -> None:
    res = jax.device_get(ejit(hp, arms, _stage(b, sh)))
    for nm in _ARMS:
        pt, qc, pd, b1k = res[nm]
        acc[nm].update_tenpai_wait(
            pt, qc, b["b2_wait_u64"], b["opp_meld_counts"], b["opp_riichi"], b["hero_mask"]
        )
        acc[nm].update_danger_b1(pd, b["b2_danger_u64"], float(b1k), b["hero_mask"])
    if tier_acc is not None and _TIER_ARM in res and "ron_tier_u8" in b:
        q_tier = res[_TIER_ARM]
        pd_ref = res[_ARMS[2]][2]
        r_mask = np.asarray(b["hero_mask"], np.bool_) & (
            np.asarray(b["ron_valid_u8"], np.uint8) > 0
        )
        tier_acc.update(q_tier, pd_ref, b["ron_tier_u8"], b["ron_pts_f32"], r_mask)


class _MultiPolicyStream:
    def __init__(
        self,
        mext: Any,
        args: Any,
        seed: int,
        ctx: dict[str, Any],
        temp: float,
        burn_in_steps: int = 48,
    ) -> None:
        from hydra3_tpu.config import (
            CAND_FEAT_COLS_V73,
            TOK_EXT_COLS_V73,
            default_max_events_for_wire,
            wire_has_cand_feat,
            wire_has_tok_ext,
        )

        bs, wv, sh = int(args.batch_size), int(args.wire_version), ctx["sh"]
        self.bc, self.wv, self.sh, self.temp = bs, wv, sh, float(temp)
        self._mev = default_max_events_for_wire(wv)
        self._has_ext = wire_has_tok_ext(wv)
        self._has_cf = wire_has_cand_feat(wv)
        self._ext_cols = TOK_EXT_COLS_V73
        self._cf_cols = CAND_FEAT_COLS_V73
        self.mext, self.sp_tier = mext, ctx.get("sp_tier")
        self.infs, self.cfgs = ctx["p_infs"], ctx["p_cfgs"]
        self.lane_pol = build_persistent_lane_policy_table(bs, len(self.infs) - 1)
        self.buckets = tuple(sorted({b for b in (64, 128, 256, 384, bs) if b <= bs} | {bs}))
        self.rng = jax.device_put(jax.random.PRNGKey(int(seed) ^ 0x5B1EF001), sh)
        kw: dict[str, Any] = {"batch_per_cohort": bs, "num_cohorts": 1, "seed": int(seed)}
        kw.update(num_threads=int(args.num_threads), privq_factorization_a=False)
        if wv >= 7:
            kw["wire_version"] = wv
        self.pool = mext.MahCuTpuPool(str(args.tables_dir), **kw)
        self.pool.reset_cohort(0, encode_priv=True, skip_compact=True)
        od = ctx["ops_d"]
        pairs = {(self.cfgs[0], self.temp), *((c, 0.0) for c in self.cfgs[1:])}
        self._jits = {(c, t): _act_jit(c, od[bool(c.directed_graph_bias)], t) for c, t in pairs}
        self._buf = _BatchBuf(bs)
        for _ in range(max(0, int(burn_in_steps))):
            self._step_once(record=False)

    def _step_once(self, record: bool) -> None:
        has_ext, has_cf, mev = self._has_ext, self._has_cf, self._mev
        hm = (("tok_pub", "tok_pub_pad128_u16"), ("events_u32", "events_u32"))
        hm += (("event_lens", "event_lens"), ("b1_cd1_u8", "b1_cd1_u8"))
        hm += (("b2_wait_u64", "b2_wait_u64"), ("b2_danger_u64", "b2_danger_u64"))
        pm = (("tok", "tok_pub_pad128_u16"), ("ev", "events_u32"), ("el", "event_lens"))
        pm += (("db", "desc_bk"), ("lc", "legal_counts"))
        v = self.pool.views(0)
        pol = self.lane_pol[np.arange(self.bc), np.asarray(v["actor_seat"], np.int32)]
        if record:
            ok_h = (pol == 0) & (np.asarray(v["is_terminated"], np.uint8) == 0)
            hi = np.flatnonzero(ok_h & (np.asarray(v["legal_counts"], np.int32) >= 1))
            if hi.size > 0:
                rec = {dk: np.asarray(v[sk])[hi].copy() for dk, sk in hm}
                rec["event_lens"] = rec["event_lens"].astype(np.int32)
                if has_ext:
                    rec["tok_ext"] = np.asarray(v["tok_ext_u16"])[hi].copy()
                if self.sp_tier is not None:
                    sbl = [self.pool.get_state_bytes(0, int(gi)) for gi in hi]
                    ts = self.mext.compute_true_ron_settlement_batch(self.sp_tier, sbl, True)
                    rec["ron_tier_u8"] = np.asarray(ts["ron_tier_u8"], np.uint8).copy()
                    rec["ron_pts_f32"] = np.asarray(ts["ron_pts_f32"], np.float32).copy()
                    rec["ron_valid_u8"] = np.asarray(ts["valid_u8"], np.uint8).copy()
                self._buf.push(rec)
        aid_bk = np.asarray(v["cand_action_id_bk"], np.int32)
        ch = np.zeros(self.bc, np.int32)
        for pi, (inf, cfg) in enumerate(zip(self.infs, self.cfgs)):
            idx = np.flatnonzero(pol == pi)
            if idx.size == 0:
                continue
            bp, ni = rt.pick_bucket(int(idx.size), self.buckets), int(idx.size)
            inp = {
                "tok": np.zeros((bp, 39, 128), np.uint16),
                "ev": np.zeros((bp, mev), np.uint32),
            }
            inp["el"], inp["lc"] = np.zeros(bp, np.int32), np.ones(bp, np.int32)
            inp["db"] = np.full((bp, 32, 16), -1, np.int8)
            for k, sk in pm:
                inp[k][:ni] = np.asarray(v[sk])[idx]
            if has_ext:
                inp["te"] = np.zeros((bp, 39, self._ext_cols), np.uint16)
                inp["te"][:ni] = np.asarray(v["tok_ext_u16"])[idx]
            if has_cf:
                inp["cf"] = np.zeros((bp, 32, self._cf_cols), np.uint16)
                inp["cf"][:ni] = np.asarray(v["cand_feat_u16"])[idx]
            fn = self._jits[(cfg, self.temp if pi == 0 else 0.0)]
            cd, self.rng = fn(inf, jax.device_put(inp, self.sh), self.rng)
            c_idx = np.asarray(jax.device_get(cd), np.int32)[:ni]
            ch[idx] = aid_bk[idx, c_idx]
        self.pool.step_and_encode(0, ch, True, True, True, False, False)

    def next_batch(self) -> dict[str, np.ndarray]:
        while (out := self._buf.pop()) is None:
            self._step_once(record=True)
        return out


def _eval_ood_ext(args: argparse.Namespace, ctx: dict[str, Any]) -> dict[str, Any]:
    from hydra3_tpu.ext.eval_ext_tpu import ExtEvalConfig, create_ext_eval_pool, evaluate_ext_tpu

    ot_r, wv = str(args.ood_opp_type).strip().lower(), int(args.wire_version)
    ot, bs, nt = (
        ("v71" if ot_r == "hydra711" else ot_r),
        int(args.batch_size),
        int(args.num_threads),
    )
    oc = rt.load_ckpt_cfg(args.ood_opp_ckpt, None) if ot == "v72" else None
    ckw: dict[str, Any] = {
        "cand_ckpt": args.actor_ckpt,
        "opp_type": ot,
        "opp_ckpt": args.ood_opp_ckpt,
    }
    ckw.update(cand_arch=ctx["cfg"].preset, opp_arch=oc.preset if oc else "auto")
    ckw.update(
        opp_fp32=bool(args.ood_opp_fp32), tables_dir=args.tables_dir, games=int(args.ood_games)
    )
    ckw.update(cohort_batch=bs, seed=int(args.ood_seed), num_threads=nt, cand_wire_version=wv)
    ckw.update(opp_wire_version=int(oc.wire_version) if oc else wv)
    ckw["kernel_backend"] = "xla" if ctx["is_cpu"] else "tier2"
    cfg_e = ExtEvalConfig(**ckw)
    ep = create_ext_eval_pool(cfg_e, is_cpu=ctx["is_cpu"])
    sp = rt.create_belief_search_pool(
        ctx["mext"], args.tables_dir, batch_size=bs, num_threads=nt, wire_version=wv, num_slots=1
    )
    act_fn = _act_jit(ctx["cfg"], ctx["ops"], 0.0)
    rng0 = jax.device_put(jax.random.PRNGKey(0), ctx["sh"])
    acc = {k: BeliefProbeEvalAccum() for k in _ARMS}
    t_acc = (
        TierHeadEvalAccum(ctx["tier_mean_pts"], float(ctx["tier_global_mean_pts"]))
        if ctx.get("train_tier_head", False)
        else None
    )
    buf, done_b, max_b = _BatchBuf(bs), [0], int(args.ood_max_batches)

    def _flush(pad: bool = False) -> None:
        while (max_b <= 0 or done_b[0] < max_b) and (b := buf.pop(pad)) is not None:
            _eval_batch(ctx["eval_jit"], ctx["hp"], ctx["arms"], b, acc, ctx["sh"], t_acc)
            done_b[0] += 1

    def _sel(ci: int, prep: dict[str, Any]) -> np.ndarray:
        nh = int(prep.get("n_hero", 0))
        if nh <= 0:
            return np.zeros(0, np.int32)
        lc = np.array(prep["hero_legal_counts"], np.int32, copy=True)
        lc[nh:] = 1
        inp = {
            "tok": np.asarray(prep["hero_tok_pad128_u16"]),
            "ev": np.asarray(prep["hero_events_u32"]),
        }
        inp["el"] = np.asarray(prep["hero_event_lens"], np.int32)
        inp["db"], inp["lc"] = np.asarray(prep["hero_desc_bk"]), lc
        if "hero_tok_ext_u16" in prep:
            inp["te"] = np.asarray(prep["hero_tok_ext_u16"])
        if "hero_cand_feat_u16" in prep:
            inp["cf"] = np.asarray(prep["hero_cand_feat_u16"])
        ch = np.asarray(
            jax.device_get(act_fn(ctx["hp"], jax.device_put(inp, ctx["sh"]), rng0)[0]), np.int32
        )[:nh]
        if max_b <= 0 or done_b[0] < max_b:
            sbl = [
                bytes(b)
                for b in ep.get_hero_state_bytes_and_actions(ci, np.arange(nh, dtype=np.int32))[0]
            ]
            tw = ctx["mext"].extract_true_worlds_batch(sbl)
            w4, wva = (
                np.asarray(tw["worlds_4x37"], np.uint8),
                np.asarray(tw["world_valid"], np.uint8),
            )
            ph = np.asarray(
                ctx["mext"].compute_world_physics_batch(sp, sbl, w4, wva, True), np.uint32
            )
            w0, w1, w2, ok = ph[:, 0, :, 0], ph[:, 0, :, 1], ph[:, 0, :, 2], wva[:, 0] > 0
            if np.any(ok):
                bw = w0.astype(np.uint64) | ((w2 & np.uint32(3)).astype(np.uint64) << np.uint64(32))
                bd = w1.astype(np.uint64) | (
                    ((w2 >> np.uint32(2)) & np.uint32(3)).astype(np.uint64) << np.uint64(32)
                )
                rec = {
                    "tok_pub": inp["tok"][:nh][ok].copy(),
                    "events_u32": inp["ev"][:nh][ok].copy(),
                }
                rec["event_lens"], rec["b1_cd1_u8"] = inp["el"][:nh][ok].copy(), w4[:, 0][ok].copy()
                rec["b2_wait_u64"], rec["b2_danger_u64"] = bw[ok].copy(), bd[ok].copy()
                if "te" in inp:
                    rec["tok_ext"] = inp["te"][:nh][ok].copy()
                if t_acc is not None:
                    ts = ctx["mext"].compute_true_ron_settlement_batch(sp, sbl, True)
                    rec["ron_tier_u8"] = np.asarray(ts["ron_tier_u8"], np.uint8)[ok].copy()
                    rec["ron_pts_f32"] = np.asarray(ts["ron_pts_f32"], np.float32)[ok].copy()
                    rec["ron_valid_u8"] = np.asarray(ts["valid_u8"], np.uint8)[ok].copy()
                buf.push(rec)
                _flush(False)
        return ch

    evaluate_ext_tpu(
        cfg_e,
        pool=ep,
        device=ctx["dev"],
        hero_params_override=ctx["actor_raw"],
        hero_cfg_override=ctx["cfg"],
        hero_action_selector=_sel,
    )
    _flush(True)
    out_ood = {k: v.finalize() for k, v in acc.items()}
    if t_acc is not None:
        out_ood[_TIER_ARM] = t_acc.finalize()
    return out_ood


def run_belief_probe(args: argparse.Namespace) -> dict[str, Any]:
    """Run Frozen-Trunk 3-Arm Belief Probe training, offline calibration, and checkpoint save."""
    validate_probe_seeds(
        args.train_seed, args.val_seed, args.ood_seed if args.ood_opp_type else None
    )
    import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]
    from hydra3_tpu.kernels.dispatch import make_kernel_ops

    from hydra3_tpu import config as tcfg
    from hydra3_tpu import eval_tpu
    from hydra3_tpu import safetensors_io as st_io

    wv, dev = int(args.wire_version), jax.devices()[0]
    sh, is_cpu = jax.sharding.SingleDeviceSharding(dev), dev.platform == "cpu"
    be = "xla" if is_cpu else tcfg.detect_tpu_kernel_config("tier2").backend
    ops_d: dict[bool, dict[str, Any]] = {}

    def _ops(d: bool) -> dict[str, Any]:
        return ops_d.setdefault(bool(d), make_kernel_ops(be, directed_graph_bias=bool(d))[1])

    base_meta = dict(st_io.load_safetensors_metadata(args.actor_ckpt))
    opp_paths = [s.strip() for s in str(args.opp_ckpts or "").split(",") if s.strip()]
    p_infs, p_cfgs, actor_raw, actor_sw = [], [], {}, None
    for idx, path in enumerate([args.actor_ckpt, *opp_paths]):
        pc = rt.load_ckpt_cfg(path, wv if idx == 0 else None)
        if idx == 0 and int(pc.wire_version) != wv:
            raise ValueError(
                f"Actor checkpoint {path!r} has wire_version={int(pc.wire_version)}, "
                f"but --wire-version={wv} was passed; pass --wire-version {int(pc.wire_version)}."
            )
        if idx > 0 and pc.has_tok_ext and int(pc.wire_version) != wv:
            raise ValueError(
                f"Opponent checkpoint {path!r} wire_version={int(pc.wire_version)} requires "
                f"matching tok_ext encoding, incompatible with stream --wire-version={wv}."
            )
        pr = jax.device_put(st_io.load_safetensors_params(path, pc, strict=True), sh)
        psw = rt.pack_rollout_weights(pr, pc, _ops(pc.directed_graph_bias), sh)
        if idx == 0:
            actor_raw, actor_sw = pr, psw
        p_infs.append(
            jax.jit(lambda p, sw, _c=pc: eval_tpu.pack_eval_infer_params(p, _c, sw))(pr, psw)
        )
        p_cfgs.append(pc)
    actor_cfg, actor_ops = p_cfgs[0], _ops(p_cfgs[0].directed_graph_bias)
    trunk_sha = hash_non_belief_params(actor_raw)
    kp = ("stem.", "event_gru.", "scorer.", "readout.")
    hp = (
        {**{k: v for k, v in actor_raw.items() if k.startswith(kp)}, "_stacked_rollout_w": actor_sw}
        if actor_sw is not None
        else actor_raw
    )
    a1_p = {k: actor_raw[k] for k in BELIEF_KEYS}
    a2_p, a3_p = ({k: jnp.array(actor_raw[k], copy=True) for k in BELIEF_KEYS} for _ in range(2))
    train_tier = bool(getattr(args, "train_tier_head", False))
    a4_p = jax.device_put(init_tier_head_params(int(actor_cfg.width)), sh) if train_tier else None
    a4_o = init_probe_opt_state(a4_p) if a4_p is not None else None
    st: tuple[Any, ...] = (a2_p, init_probe_opt_state(a2_p), a3_p, init_probe_opt_state(a3_p))
    a1_wb = rt.resolve_b2_logit_bias(hero_meta=base_meta)
    a1_db = rt.resolve_b2_danger_logit_bias(hero_meta=base_meta)
    a1_nwm = rt.is_nwm_b2_meta(base_meta)
    a2_wb = -math.log(float(args.bce_wait_pos_weight))
    tr_kw = {
        "wd": float(args.wd),
        "grad_clip": float(args.grad_clip),
        "refresh_b1": bool(args.refresh_b1),
    }
    tr_kw.update(
        bce_wait_pos_weight=float(args.bce_wait_pos_weight), b1_weight=float(args.b1_weight)
    )

    def _enc(pf: Any, bd: dict[str, jax.Array]) -> jax.Array:
        raw_e = _fwd(pf, actor_cfg, bd, actor_ops, False).encoded
        return lax.stop_gradient(rt.unpack_encoded_b39(raw_e, int(bd["tok"].shape[0])))

    @jax.jit
    def _step(
        pf: Any,
        s4: tuple[Any, ...],
        a4_st: tuple[ParamsDict, ProbeOptState] | None,
        bd: dict[str, jax.Array],
        lr: jax.Array,
    ):
        enc = _enc(pf, bd)
        p2, o2, p3, o3, m = probe_train_step_on_enc(
            *s4, enc, bd["b1"], bd["b2w"], bd["b2d"], bd["hm"], lr, **tr_kw
        )
        if a4_st is not None:
            p4, o4, m4 = tier_train_step_on_enc(
                a4_st[0],
                a4_st[1],
                enc,
                bd["rtier"],
                bd["rhm"],
                lr,
                wd=float(args.wd),
                grad_clip=float(args.grad_clip),
            )
            return (p2, o2, p3, o3), (p4, o4), {**m, **m4}
        return (p2, o2, p3, o3), None, m

    @jax.jit
    def _eval(pf: Any, arms: tuple[Any, ...], bd: dict[str, jax.Array]):
        enc, out = _enc(pf, bd), {}
        specs = (
            (_ARMS[0], arms[0], a1_nwm, a1_wb, a1_db),
            (_ARMS[1], arms[1], False, a2_wb, 0.0),
            (_ARMS[2], arms[2], True, 0.0, 0.0),
        )
        for nm, bp, nwm, wb, db in specs:
            b1_l, _, b2w_l, b2d_l = _belief_heads_fwd(bp, enc)
            pt, qc = (
                nwm_probs_from_logits(b2w_l)[1:]
                if nwm
                else bce_tenpai_and_cond_from_logits(b2w_l, wb)
            )
            pd = jax.nn.sigmoid(b2d_l.astype(jnp.float32) + jnp.float32(db))
            out[nm] = (pt, qc, pd, b1_kl_loss(b1_l, bd["b1"], bd["hm"]))
        if len(arms) >= 4 and arms[3] is not None:
            out[_TIER_ARM] = tier_probs_from_logits(tier_head_forward(arms[3], enc))
        return out

    burn_in = int(getattr(args, "burn_in_steps", 48))
    sp_tier = (
        rt.create_belief_search_pool(
            mext,
            args.tables_dir,
            batch_size=int(args.batch_size),
            num_threads=int(args.num_threads),
            wire_version=wv,
            num_slots=1,
        )
        if train_tier
        else None
    )
    s_ctx = {"sh": sh, "p_infs": p_infs, "p_cfgs": p_cfgs, "ops_d": ops_d, "sp_tier": sp_tier}
    tr_s = _MultiPolicyStream(mext, args, args.train_seed, s_ctx, args.rollout_temp, burn_in)
    tier_stats = TierStatsAccum() if train_tier else None
    a4_st: tuple[ParamsDict, ProbeOptState] | None = (
        (a4_p, a4_o) if (a4_p is not None and a4_o is not None) else None
    )
    t0, last_m, n_steps = time.monotonic(), {}, int(args.train_steps)
    for i in range(1, n_steps + 1):
        lr_v = cosine_lr(
            i, n_steps, float(args.peak_lr), float(args.min_lr), int(args.warmup_steps)
        )
        b_tr = tr_s.next_batch()
        if tier_stats is not None:
            r_m = np.asarray(b_tr["hero_mask"], np.bool_) & (
                np.asarray(b_tr["ron_valid_u8"], np.uint8) > 0
            )
            tier_stats.update(b_tr["ron_tier_u8"], b_tr["ron_pts_f32"], r_m)
        st, a4_st, md = _step(
            hp,
            st,
            a4_st,
            _stage(b_tr, sh, True, with_tier=train_tier),
            jax.device_put(jnp.float32(lr_v), sh),
        )
        if i == 1 or i % max(1, int(args.log_every)) == 0 or i == n_steps:
            last_m = {k: float(v) for k, v in jax.device_get(md).items()}
            t_msg = f" tier_ce={last_m['arm4_tier_loss']:.4f}" if "arm4_tier_loss" in last_m else ""
            print(
                f"[belief-probe-v8] step={i}/{n_steps} lr={lr_v:.2e} "
                f"bce_w={last_m['arm2_wait_loss']:.4f} nwm_w={last_m['arm3_nwm_loss']:.4f}"
                f"{t_msg} t={time.monotonic() - t0:.1f}s",
                flush=True,
            )

    tier_mean_pts: np.ndarray | None = None
    tier_global_mean_pts = float(DEFAULT_TIER_MEAN_PTS[2])
    if tier_stats is not None:
        tier_mean_pts, tier_global_mean_pts = tier_stats.finalize()

    va_s = _MultiPolicyStream(mext, args, args.val_seed, s_ctx, 0.0, burn_in)
    va_acc = {k: BeliefProbeEvalAccum() for k in _ARMS}
    va_t_acc = (
        TierHeadEvalAccum(tier_mean_pts, tier_global_mean_pts)
        if (train_tier and tier_mean_pts is not None)
        else None
    )
    arms_t: tuple[Any, ...] = (
        (a1_p, st[0], st[2], a4_st[0])
        if (train_tier and a4_st is not None)
        else (a1_p, st[0], st[2])
    )
    for _ in range(int(args.val_batches)):
        _eval_batch(_eval, hp, arms_t, va_s.next_batch(), va_acc, sh, va_t_acc)
    val_report = {k: v.finalize() for k, v in va_acc.items()}
    if va_t_acc is not None:
        val_report[_TIER_ARM] = va_t_acc.finalize()
    if int(args.val_batches) >= 8 and val_report["arm1_control"]["tenpai"]["riichi"]["count"] == 0:
        raise RuntimeError(
            "Validation produced 0 opponent-Riichi seats across "
            f"{int(args.val_batches)} batches; check cand_action_id_bk mapping or burn-in."
        )
    bce_p, nwm_p = save_probe_checkpoints(
        actor_raw,
        actor_cfg,
        base_meta,
        trunk_sha,
        st[0],
        st[2],
        args.out_dir,
        bce_wait_pos_weight=float(args.bce_wait_pos_weight),
    )
    tier_p: Path | None = None
    if train_tier and a4_st is not None:
        tier_p = save_tier_probe_checkpoint(
            actor_raw, actor_cfg, base_meta, trunk_sha, st[2], a4_st[0], args.out_dir
        )
    report: dict[str, Any] = {
        "actor_ckpt": str(args.actor_ckpt),
        "opp_ckpts": opp_paths,
        "train_seed": int(args.train_seed),
        "val_seed": int(args.val_seed),
        "train_steps": n_steps,
        "batch_size": int(args.batch_size),
        "burn_in_steps": burn_in,
        "refresh_b1": bool(args.refresh_b1),
        "train_tier_head": train_tier,
        "trunk_sha256": trunk_sha,
        "belief_bce_ckpt": str(bce_p),
        "belief_nwm_ckpt": str(nwm_p),
        "train_final": last_m,
        "val": val_report,
    }
    if tier_p is not None:
        report["belief_nwm_tier_ckpt"] = str(tier_p)
    if str(args.ood_opp_type).strip() and str(args.ood_opp_ckpt).strip():
        ood_ctx: dict[str, Any] = {
            "mext": mext,
            "cfg": actor_cfg,
            "actor_raw": actor_raw,
            "hp": hp,
            "arms": arms_t,
            "train_tier_head": train_tier,
            "tier_mean_pts": tier_mean_pts,
            "tier_global_mean_pts": tier_global_mean_pts,
        }
        ood_ctx.update(eval_jit=_eval, ops=actor_ops, dev=dev, sh=sh, is_cpu=is_cpu)
        report["ood"] = _eval_ood_ext(args, ood_ctx)
    _atomic_write_json(Path(args.out_dir) / "calibration_report.json", report)
    print(format_calibration_summary(report), flush=True)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Hydra3 v8 Frozen-Trunk 3-Arm Belief Probe (NWM vs BCE)."
    )
    ap.add_argument("--actor-ckpt", required=True)
    ap.add_argument("--opp-ckpts", default="")
    ap.add_argument("--tables-dir", "--tables", dest="tables_dir", default="mahcu/assets")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--wire-version", type=int, default=6, choices=(6, 7, 8))
    for fl, df in (("--batch-size", 512), ("--num-threads", 16), ("--train-steps", 1000)):
        ap.add_argument(fl, type=int, default=df)
    for fl, df in (("--val-batches", 32), ("--log-every", 50), ("--warmup-steps", 50)):
        ap.add_argument(fl, type=int, default=df)
    ap.add_argument("--burn-in-steps", type=int, default=48)
    for fl, df in (("--train-seed", 704101), ("--val-seed", 704201), ("--ood-seed", 704301)):
        ap.add_argument(fl, type=int, default=df)
    for fl, df in (("--ood-games", 512), ("--ood-max-batches", 32)):
        ap.add_argument(fl, type=int, default=df)
    for fl, df in (("--peak-lr", 3e-3), ("--min-lr", 1e-4), ("--wd", 1e-3), ("--grad-clip", 1.0)):
        ap.add_argument(fl, type=float, default=df)
    for fl, df in (("--bce-wait-pos-weight", 4.0), ("--b1-weight", 1.0), ("--rollout-temp", 0.0)):
        ap.add_argument(fl, type=float, default=df)
    ap.add_argument("--refresh-b1", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--train-tier-head", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--ood-opp-type", default="", choices=_OOD_TYPES)
    ap.add_argument("--ood-opp-ckpt", default="")
    ap.add_argument("--ood-opp-fp32", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    run_belief_probe(build_arg_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
