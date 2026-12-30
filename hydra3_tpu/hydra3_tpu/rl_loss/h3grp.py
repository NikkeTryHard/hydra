"""Bit-exact Hydra3 v7.2 RL losses, Semi-MDP GAE/Q-Boosting, and static-shape segment ops.

Matches all_actions_qpriv.cu, v72_rl_ops.cu, v72_model_bwd.cu, v72_heads.cu,
and v8_simbav2_hlgauss.cu.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, Literal, overload

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from .common import _GRP2_MAGIC, _GRP_MAGIC, _GRP_PERM_MARG, _GRP_PERMS24


class H3GrpOracle:
    """Stationary kyoku-end V_GRP 24-perm GRU oracle (exact H3GRP1 binary parity with v71_grp_markov.cpp).

    Evaluates strictly on public post-kyoku scoreboard `(scores[4], round, honba, kyotaku, init_dealer)`
    with ZERO private-hand inputs, enabling stationary inter-kyoku GAE truncation and leak-free
    post-kyoku fork valuation.
    """

    def __init__(self, ckpt_path: str | Path | None = None) -> None:
        self.ckpt_path = str(ckpt_path) if ckpt_path else ""
        self.hidden: int = 0
        self.layers: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self.head_w: np.ndarray | None = None
        self.head_b: np.ndarray | None = None
        self._h3grp2_params: dict[str, Any] | None = None
        if ckpt_path:
            self._load_vgrp(Path(ckpt_path))

    @property
    def has_neural_model(self) -> bool:
        return self._h3grp2_params is not None or (
            self.head_w is not None and self.head_b is not None and len(self.layers) > 0
        )

    def _load_vgrp(self, path: Path) -> None:
        raw = path.read_bytes()
        if len(raw) >= 8 and raw[:8] == _GRP2_MAGIC:
            from ..vgrp_h3grp2 import load_h3grp2_bin

            p = load_h3grp2_bin(path)
            # Store pure-NumPy FP32 copies so variable-N kyoku batches execute on CPU in <0.3ms
            # with zero per-gen TPU XLA recompilation!
            self._h3grp2_params = {
                "w1_t": np.asarray(p.w1, dtype=np.float32).T.copy(),
                "b1": np.asarray(p.b1, dtype=np.float32).copy(),
                "w2_t": np.asarray(p.w2, dtype=np.float32).T.copy(),
                "b2": np.asarray(p.b2, dtype=np.float32).copy(),
                "w3_t": np.asarray(p.w3, dtype=np.float32).T.copy(),
                "b3": np.asarray(p.b3, dtype=np.float32).copy(),
            }
            return
        self._load_h3grp1(path)

    def _load_h3grp1(self, path: Path) -> None:
        raw = path.read_bytes()
        if len(raw) < 24 or raw[:8] != _GRP_MAGIC:
            raise ValueError(f"Invalid H3GRP1 binary header in {path}")
        in_dim, hidden, num_layers, out_dim = struct.unpack_from("<4I", raw, 8)
        if (
            in_dim != 7
            or out_dim != 24
            or num_layers < 1
            or num_layers > 8
            or hidden < 1
            or hidden > 512
        ):
            raise ValueError(
                f"Unsupported H3GRP1 dims in {path}: {(in_dim, hidden, num_layers, out_dim)}"
            )
        off = 24
        layers: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        gates = 3 * hidden
        for l_idx in range(num_layers):
            in_sz = in_dim if l_idx == 0 else hidden

            def _take(n: int) -> np.ndarray:
                nonlocal off
                end = off + n * 4
                if end > len(raw):
                    raise ValueError(f"Truncated H3GRP1 payload in {path}")
                arr = np.frombuffer(raw, dtype="<f4", count=n, offset=off).astype(
                    np.float32, copy=True
                )
                off = end
                return arr

            w_ih = _take(gates * in_sz).reshape(gates, in_sz)
            w_hh = _take(gates * hidden).reshape(gates, hidden)
            b_ih = _take(gates)
            b_hh = _take(gates)
            layers.append((w_ih, w_hh, b_ih, b_hh))

        n_hw = out_dim * hidden
        head_w = (
            np.frombuffer(raw, dtype="<f4", count=n_hw, offset=off)
            .astype(np.float32, copy=True)
            .reshape(out_dim, hidden)
        )
        off += n_hw * 4
        head_b = np.frombuffer(raw, dtype="<f4", count=out_dim, offset=off).astype(
            np.float32, copy=True
        )
        off += out_dim * 4
        if off != len(raw):
            raise ValueError(f"Trailing bytes in H3GRP1 binary {path}: {len(raw) - off}")
        self.hidden = int(hidden)
        self.layers = layers
        self.head_w = head_w
        self.head_b = head_b

    def predict_marginals_batch(
        self,
        scores4_pts: np.ndarray,  # [N, 4] f32/i32 raw points (e.g. 25000)
        round_ids: np.ndarray,  # [N] i32 grand_kyoku (0..15)
        honbas: np.ndarray,  # [N] i32
        kyotakus: np.ndarray,  # [N] i32
        init_dealers: np.ndarray,  # [N] i32 (0..3, seat with initial East-1 wind)
        *,
        round_limit: int = 7,
        west_round_enabled: bool = True,
        tobi_enabled: bool = True,
    ) -> np.ndarray:
        """Return doubly-stochastic `[N, 4, 4]` float32 placement matrix `P[n, phys_seat, rank]`."""
        sc = np.asarray(scores4_pts, dtype=np.float32)
        N = int(sc.shape[0])
        if N == 0:
            return np.zeros((0, 4, 4), dtype=np.float32)
        rnd = np.asarray(round_ids, dtype=np.float32).reshape(N)
        hnb = np.asarray(honbas, dtype=np.float32).reshape(N)
        kyo = np.asarray(kyotakus, dtype=np.float32).reshape(N)
        idlr = np.asarray(init_dealers, dtype=np.int32).reshape(N) & 3
        rl_i = int(round_limit)
        max_gk = rl_i + (4 if west_round_enabled else 0)

        # Map physical seats -> initial East-1 wind slots: iw[phys] = (phys - init_dealer) & 3
        n_ar = np.arange(N, dtype=np.int32)[:, None]
        phys_for_iw = (idlr[:, None] + np.arange(4, dtype=np.int32)[None, :]) & 3  # [N, 4]
        iw_scores = sc[n_ar, phys_for_iw]  # [N, 4]

        if self._h3grp2_params is not None:
            # Pure-NumPy FP32 H3GRP2 MLP forward (<0.3ms for N=1000, zero TPU XLA recompiles!)
            gp = self._h3grp2_params
            gk_i = np.rint(rnd).astype(np.int32)
            x25 = np.zeros((N, 25), dtype=np.float32)
            x25[:, 0] = rnd * (1.0 / 12.0)
            x25[:, 1] = hnb * (1.0 / 8.0)
            x25[:, 2] = kyo * (1.0 / 4.0)
            x25[:, 3:7] = (iw_scores - 25000.0) * (1.0 / 10000.0)
            x25[:, 7:11] = (iw_scores - np.mean(iw_scores, axis=-1, keepdims=True)) * (
                1.0 / 10000.0
            )
            gk_clip = np.clip(gk_i, 0, 11)
            x25[np.arange(N), 11 + gk_clip] = 1.0
            if west_round_enabled:
                x25[:, 23] = (gk_i >= (rl_i + 1)).astype(np.float32)
                x25[:, 24] = ((gk_i == rl_i) | (gk_i >= (rl_i + 4))).astype(np.float32)
            else:
                x25[:, 23] = 0.0
                x25[:, 24] = (gk_i == rl_i).astype(np.float32)

            def _silu_np(z: np.ndarray) -> np.ndarray:
                zc = np.clip(z, -60.0, 60.0)
                return z / (1.0 + np.exp(-zc))

            h1 = _silu_np(x25 @ gp["w1_t"] + gp["b1"])
            h2 = _silu_np(h1 @ gp["w2_t"] + gp["b2"])
            lg = h2 @ gp["w3_t"] + gp["b3"]
            lg -= np.max(lg, axis=-1, keepdims=True)
            probs24 = np.exp(lg)
            probs24 /= np.maximum(np.sum(probs24, axis=-1, keepdims=True), 1.0e-12)
            marg_iw = np.einsum("np,psr->nsr", probs24, _GRP_PERM_MARG)
            iw_for_phys_g2 = (np.arange(4, dtype=np.int32)[None, :] - idlr[:, None]) & 3
            marg_phys = np.take_along_axis(marg_iw, iw_for_phys_g2[:, :, None], axis=1)

            # Layer-0 exact terminal override for tobi (any score < 0) or overflow past max_gk
            tobi_term = (
                np.any(sc < 0.0, axis=-1) if tobi_enabled else np.zeros((N,), dtype=np.bool_)
            )
            is_term = tobi_term | (gk_i > max_gk)
            if bool(np.any(is_term)):
                t_idx = np.flatnonzero(is_term)
                for ti in t_idx:
                    order = sorted(
                        range(4), key=lambda s: (-float(sc[ti, s]), int(iw_for_phys_g2[ti, s]))
                    )
                    marg_phys[ti] = 0.0
                    for rk, s_id in enumerate(order):
                        marg_phys[ti, s_id, rk] = 1.0
            return marg_phys.astype(np.float32, copy=False)

        if not self.has_neural_model:
            # Smooth analytical Plackett-Luce fallback scaled by remaining kyokus (West-aware)
            reg_end = float(rl_i + 1)
            max_end = float(max_gk + 1)
            rem_k = np.where(
                rnd <= float(rl_i),
                np.maximum(1.0, reg_end - rnd),
                np.maximum(1.0, max_end - rnd),
            )[:, None]
            temp = 4500.0 * np.sqrt(rem_k)
            s_scaled = (iw_scores - 25000.0) / temp
            # Pairwise Bradley-Terry / Plackett-Luce permutation probabilities over 24 perms
            p_scores = s_scaled[:, _GRP_PERMS24]  # [N, 24, 4]
            # Exact log P(perm) = sum_{r=0..2} (s_{perm[r]} - logsumexp(s_{perm[r..3]}))
            log_p = np.zeros((N, 24), dtype=np.float32)
            for r in range(3):
                rem_s = p_scores[:, :, r:]
                mx = np.max(rem_s, axis=-1, keepdims=True)
                lse = mx[..., 0] + np.log(np.sum(np.exp(rem_s - mx), axis=-1))
                log_p += p_scores[:, :, r] - lse
            log_p -= np.max(log_p, axis=-1, keepdims=True)
            probs24 = np.exp(log_p)
            probs24 /= np.maximum(np.sum(probs24, axis=-1, keepdims=True), 1.0e-12)
        else:
            assert self.head_w is not None and self.head_b is not None
            x = np.empty((N, 7), dtype=np.float32)
            x[:, 0] = rnd / 12.0
            x[:, 1] = hnb / 8.0
            x[:, 2] = kyo / 4.0
            x[:, 3:7] = (iw_scores - 25000.0) / 10000.0
            h_dim = self.hidden
            layer_in = x
            for w_ih, _w_hh, b_ih, b_hh in self.layers:
                # 1-step from h0 = 0: gh = b_hh (exact parity with v71_grp_markov.cpp:184-196!)
                gi = layer_in @ w_ih.T + b_ih[None, :]
                r_g = 1.0 / (
                    1.0 + np.exp(-np.clip(gi[:, :h_dim] + b_hh[None, :h_dim], -30.0, 30.0))
                )
                z_g = 1.0 / (
                    1.0
                    + np.exp(
                        -np.clip(
                            gi[:, h_dim : 2 * h_dim] + b_hh[None, h_dim : 2 * h_dim], -30.0, 30.0
                        )
                    )
                )
                n_g = np.tanh(gi[:, 2 * h_dim :] + r_g * b_hh[None, 2 * h_dim :])
                layer_in = (1.0 - z_g) * n_g
            logits = layer_in @ self.head_w.T + self.head_b[None, :]
            logits -= np.max(logits, axis=-1, keepdims=True)
            probs24 = np.exp(logits)
            probs24 /= np.maximum(np.sum(probs24, axis=-1, keepdims=True), 1.0e-12)

        marg_iw = np.tensordot(probs24, _GRP_PERM_MARG, axes=([1], [0])).astype(
            np.float32
        )  # [N, 4_iw, 4_rk]
        iw_for_phys = (np.arange(4, dtype=np.int32)[None, :] - idlr[:, None]) & 3  # [N, 4]
        return marg_iw[n_ar, iw_for_phys]  # [N, 4_phys, 4_rk]


@overload
def apply_crn_group_loo(
    adv_td: jax.Array,
    crn_key: jax.Array,
    active_mask: jax.Array,
    *,
    crn_group: int = 4,
    shrink: bool = True,
    beta_lag: jax.Array | float | None = None,
    beta_min: float = -3.0,
    beta_max: float = 1.0,
    return_cov_stats: Literal[False] = False,
) -> tuple[jax.Array, jax.Array, jax.Array]: ...


@overload
def apply_crn_group_loo(
    adv_td: jax.Array,
    crn_key: jax.Array,
    active_mask: jax.Array,
    *,
    crn_group: int = 4,
    shrink: bool = True,
    beta_lag: jax.Array | float | None = None,
    beta_min: float = -3.0,
    beta_max: float = 1.0,
    return_cov_stats: Literal[True],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]: ...


def apply_crn_group_loo(
    adv_td: jax.Array,  # [T, B] f32
    crn_key: jax.Array,  # [T, B] i32 (packed quad_gen | round_key | actor_seat)
    active_mask: jax.Array,  # [T, B] bool (e.g. hero_mask & (lc >= 2))
    *,
    crn_group: int = 4,
    shrink: bool = True,
    beta_lag: jax.Array | float | None = None,
    beta_min: float = -3.0,
    beta_max: float = 1.0,
    return_cov_stats: bool = False,
) -> (
    tuple[jax.Array, jax.Array, jax.Array]
    | tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
):
    """Zero-bias leave-one-out CRN wall-luck control variate across 4-lane duplicate-wall quads.

    For each decision `(t, 4q+k)`, averages the advantages of the 3 peer lanes `j != k` in quad `q`
    that visited the exact same non-negative `(quad_gen, round, honba, actor_seat)` key (`crn_key < 0`
    explicitly disables LOO, e.g. on `1v3` league quads with disjoint hero seats). Uses strictly
    out-of-sample lagged `beta_lag` whenever provided (zero in-sample bias!).
    """
    T, B = adv_td.shape
    if crn_group != 4 or (B % 4) != 0 or B < 4:
        z0 = jnp.float32(0.0)
        if return_cov_stats:
            return adv_td, z0, z0, z0, z0
        return adv_td, z0, z0
    Q = B // 4
    adv_q = jnp.swapaxes(adv_td.astype(jnp.float32), 0, 1).reshape(Q, 4, T)
    key_q = jnp.swapaxes(crn_key.astype(jnp.int32), 0, 1).reshape(Q, 4, T)
    act_q = jnp.swapaxes(active_mask.astype(jnp.bool_), 0, 1).reshape(Q, 4, T)

    z_loo_lanes: list[jax.Array] = []
    has_peer_lanes: list[jax.Array] = []
    for k in range(4):
        peers = tuple(j for j in range(4) if j != k)
        key_k = key_q[:, k, :, None, None]  # [Q, T, 1, 1]
        key_p = jnp.stack([key_q[:, j, :] for j in peers], axis=1)[:, None, :, :]  # [Q, 1, 3, T']
        act_p = jnp.stack([act_q[:, j, :] for j in peers], axis=1)[:, None, :, :]  # [Q, 1, 3, T']
        adv_p = jnp.stack([adv_q[:, j, :] for j in peers], axis=1)[:, None, :, :]  # [Q, 1, 3, T']

        eq = act_p & (key_k >= 0) & (key_k == key_p)  # [Q, T, 3, T']
        eq_f = eq.astype(jnp.float32)
        cnt_p = jnp.sum(eq_f, axis=-1)  # [Q, T, 3]
        matched_p = cnt_p > 0.0
        mean_p = jnp.sum(adv_p * eq_f, axis=-1) / jnp.maximum(cnt_p, 1.0)  # [Q, T, 3]
        n_peers = jnp.sum(matched_p.astype(jnp.float32), axis=-1)  # [Q, T]
        z_k = jnp.sum(jnp.where(matched_p, mean_p, 0.0), axis=-1) / jnp.maximum(n_peers, 1.0)
        z_loo_lanes.append(z_k)
        has_peer_lanes.append(n_peers > 0.0)

    z_loo_q = jnp.stack(z_loo_lanes, axis=1)  # [Q, 4, T]
    has_p_q = jnp.stack(has_peer_lanes, axis=1)  # [Q, 4, T]
    z_loo = jnp.swapaxes(z_loo_q.reshape(B, T), 0, 1)  # [T, B]
    has_p = jnp.swapaxes(has_p_q.reshape(B, T), 0, 1)  # [T, B]

    use_m = active_mask.astype(jnp.bool_) & has_p
    w = use_m.astype(jnp.float32)
    num = lax.stop_gradient(jnp.sum(w * adv_td * z_loo))
    den = lax.stop_gradient(jnp.sum(w * z_loo * z_loo))
    b_lo = float(beta_min)
    b_hi = float(beta_max)
    if beta_lag is not None:
        # Strictly out-of-sample lagged F_{g-1} beta in [-3.0, 1.0] (never in-sample!)
        beta = lax.stop_gradient(jnp.clip(jnp.asarray(beta_lag, dtype=jnp.float32), b_lo, b_hi))
    elif shrink:
        beta = lax.stop_gradient(
            jnp.where(den > 1.0e-8, jnp.clip(num / jnp.maximum(den, 1.0e-8), b_lo, b_hi), 0.0)
        )
    else:
        beta = jnp.float32(1.0)
    adv_out = jnp.where(use_m, adv_td - beta * lax.stop_gradient(z_loo), adv_td)
    n_act = jnp.maximum(jnp.sum(active_mask.astype(jnp.float32)), 1.0)
    matched_frac = jnp.sum(w) / n_act
    if return_cov_stats:
        return adv_out, beta, matched_frac, num, den
    return adv_out, beta, matched_frac
