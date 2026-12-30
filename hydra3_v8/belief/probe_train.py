"""Belief probe training steps, optimizers, tier stats, and CLI runner."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from hydra3_v8 import _runtime as rt
from hydra3_v8.belief.probe_data import (
    _atomic_write_json,
    hash_non_belief_params,
    save_probe_checkpoints,
    save_tier_probe_checkpoint,
    validate_probe_seeds,
)
from hydra3_v8.belief.probe_eval import (
    BeliefProbeEvalAccum,
    TierHeadEvalAccum,
    _eval_batch,
    _eval_ood_ext,
    _fwd,
    _MultiPolicyStream,
    _stage,
    format_calibration_summary,
)
from hydra3_v8.belief.probe_model import (
    _ARMS,
    _OOD_TYPES,
    _TIER_ARM,
    B2_KEYS,
    BELIEF_KEYS,
    DEFAULT_TIER_MEAN_PTS,
    TIER_KEYS,
    ParamsDict,
    _belief_heads_fwd,
    b1_kl_loss,
    bce_belief_loss,
    bce_tenpai_and_cond_from_logits,
    init_tier_head_params,
    nwm_loss_from_logits,
    nwm_probs_from_logits,
    tier_anchored_ce_loss,
    tier_head_forward,
    tier_probs_from_logits,
)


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
