"""Belief probe evaluation accumulators, rollout stream, metrics, and calibration summary."""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from hydra3_v8 import _runtime as rt
from hydra3_v8.belief.probe_data import (
    _BatchBuf,
    build_persistent_lane_policy_table,
)
from hydra3_v8.belief.probe_model import (
    _ARMS,
    _TIER_ARM,
    TENPAI_STRATA,
    u64_to_u32_pair_np,
)


def _facade_lookup(name: str) -> Any:
    mod = sys.modules.get("hydra3_v8.train_belief_probe_v8")
    if mod is None:
        import hydra3_v8.train_belief_probe_v8 as mod
    return getattr(mod, name)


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
        _act = _facade_lookup("_act_jit")
        self._jits = {(c, t): _act(c, od[bool(c.directed_graph_bias)], t) for c, t in pairs}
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
    act_fn = _facade_lookup("_act_jit")(ctx["cfg"], ctx["ops"], 0.0)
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
