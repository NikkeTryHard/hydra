"""Report #12 panel forward probes, backbone plasticity probes, and 3-way GAE credit audit."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from hydra3_tpu.config import HEAD_DIM, SEQ_LEN, V72ModelConfig, attnres_source_slots
from hydra3_tpu.model import ParamsDict, forward_model
from hydra3_tpu.model import stem as _st
from hydra3_tpu.model.event_gru import event_gru_forward
from hydra3_tpu.rl_loss import compute_semimdp_gae
from hydra3_tpu.s3_symmetry import sanitize_tok_pub_s3
from hydra3_tpu.trainer.compile.sweep_post_prep import build_sweep_post_prep
from hydra3_tpu.trainer.misc_helpers import _project_v4_constant_sum

_JIT_CACHE: dict[tuple[Any, ...], Any] = {}


def _get_cached(key: tuple[Any, ...], build: Any) -> Any:
    fn = _JIT_CACHE.get(key)
    if fn is None:
        if len(_JIT_CACHE) >= 32:
            _JIT_CACHE.pop(next(iter(_JIT_CACHE)))
        fn = _JIT_CACHE[key] = build()
    return fn


def _u16_bf16(x: jax.Array | None) -> jax.Array | None:
    return (
        lax.bitcast_convert_type(x, jnp.bfloat16) if x is not None and x.dtype == jnp.uint16 else x
    )


def _pad_put(arr: np.ndarray | None, off: int, end: int, b: int, sh: Any) -> jax.Array | None:
    if arr is None:
        return None
    sl = np.ascontiguousarray(arr[off:end])
    if sl.shape[0] < b:
        buf = np.zeros((b, *sl.shape[1:]), dtype=sl.dtype)
        buf[: sl.shape[0]] = sl
        sl = buf
    return jax.device_put(jnp.asarray(sl), sh) if sh is not None else jnp.asarray(sl)


def _sharding_of(params: ParamsDict) -> Any:
    return next(
        (
            v.sharding
            for k, v in params.items()
            if not str(k).startswith("_") and hasattr(v, "sharding")
        ),
        None,
    )


def _run_chunked(
    params: ParamsDict, n: int, chunk: int, arrs: tuple[np.ndarray | None, ...], fn: Any, vm: bool
) -> list[Any]:
    sh, eb, outs = _sharding_of(params), min(max(1, int(chunk)), n), []
    for off in range(0, n, eb):
        end = min(n, off + eb)
        take = end - off
        in_a = [_pad_put(a, off, end, eb, sh) for a in arrs]
        if vm:
            m = np.zeros((eb,), dtype=np.float32)
            m[:take] = 1.0
            in_a.append(jax.device_put(jnp.asarray(m), sh) if sh is not None else jnp.asarray(m))
        outs.append((take, fn(params, *in_a)))
    return outs


def run_panel_logits_batched(
    params: ParamsDict,
    cfg: V72ModelConfig,
    panel: dict[str, Any],
    kernel_ops: dict[str, Any] | None = None,
    chunk_size: int = 512,
) -> np.ndarray:
    """Evaluate dense `[N, 32]` actor logits on `panel` using static-shape padded chunks."""
    lcs = np.asarray(panel["legal_counts"], dtype=np.int32)
    n = int(lcs.shape[0])
    if n == 0:
        return np.empty((0, 32), dtype=np.float32)
    ev = np.asarray(panel["events_u32"], dtype=np.uint32)
    re = panel.get("tok_ext_u16") if cfg.has_tok_ext else None
    rc = panel.get("cand_feat_u16") if cfg.has_cand_feat else None
    ext = np.asarray(re, np.uint16) if re is not None else None
    cf = np.asarray(rc, np.uint16) if rc is not None else None
    tp, el, db = (
        np.asarray(panel["tok_pub_u16"], np.uint16),
        np.asarray(panel["event_lens"], np.int32),
        np.asarray(panel["desc_bk"], np.int8),
    )
    arrs = (tp, ev, el, db, lcs, ext, cf)
    eb = min(max(1, int(chunk_size)), n)
    key = ("logits", cfg, eb, ext is not None, cf is not None, ev.shape[1], id(kernel_ops))

    def _build() -> Any:
        kw: dict[str, Any] = {"return_dense_bk": True, "skip_value_head": True}
        kw.update({"skip_belief_heads": True, "skip_q_pub_head": True})
        kw.update({"skip_encoded_output": True, "kernel_ops": kernel_ops})

        @jax.jit
        def _fn(p, t, ev_a, el_a, dbk, lc, ex, c_f) -> jax.Array:
            a = {"tokens_ext_bf16": _u16_bf16(ex), "events_u32": ev_a, "event_lens": el_a}
            s = {"desc_bk": dbk, "cand_feat_bf16": _u16_bf16(c_f), "legal_counts": lc}
            out = forward_model(p, cfg, _u16_bf16(t), **a, **s, **kw)
            assert out.action_logits is not None
            return out.action_logits.astype(jnp.float32)

        return _fn

    res = _run_chunked(params, n, eb, arrs, _get_cached(key, _build), False)
    z = np.concatenate([np.asarray(jax.device_get(zc), np.float32)[:tk] for tk, zc in res], axis=0)
    v = np.arange(32, dtype=np.int32)[None, :] < lcs[:, None]
    return np.where(v, z, np.float32(-np.inf)).astype(np.float32, copy=False)


def backbone_post_block_probes(
    params: ParamsDict,
    cfg: V72ModelConfig,
    tokens_bf16: jax.Array,
    events_u32: jax.Array | None = None,
    event_lens: jax.Array | None = None,
    *,
    tokens_ext_bf16: jax.Array | None = None,
    valid_mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Pure-JAX backbone mirror returning global `[B, eff_d+1, W]` and FFN abs sums `[eff_d, F]`."""
    t_bf = _u16_bf16(tokens_bf16)
    assert t_bf is not None
    if cfg.enable_s3_equiv:
        t_bf = sanitize_tok_pub_s3(t_bf)
    e_bf = _u16_bf16(tokens_ext_bf16)
    B, S, _ = t_bf.shape
    assert S == SEQ_LEN
    W, H, F, eps, eff_d = cfg.width, cfg.heads, cfg.ff_dim, cfg.rms_eps, cfg.eff_depth
    edge_np = _st._EDGE_TYPE_39X39_DIRECTED if cfg.directed_graph_bias else _st._EDGE_TYPE_39X39
    edge_idx = jnp.asarray(edge_np, jnp.int32)
    vm = jnp.ones((B,), jnp.float32) if valid_mask is None else valid_mask.astype(jnp.float32)
    eg = None
    if cfg.enable_event_gru and events_u32 is not None and event_lens is not None:
        r_p, r_r = cfg.retro_event_pool, cfg.retro_event_residual
        eg = event_gru_forward(
            params, events_u32, event_lens, retro_event_pool=r_p, retro_event_residual=r_r
        )
    hist: list[jax.Array] = [_st._compute_stem_r0(params, cfg, t_bf, eg, tokens_ext_bf16=e_bf)]
    post_glob: list[jax.Array] = []
    ffn_sums: list[jax.Array] = []
    nk, f32, bf16 = cfg.norm_key_for_exec, _st._f32, _st._bf16
    rn, gemm = _st._rmsnorm_bf16, _st._gemm_bf16

    def _pull(sub: int) -> jax.Array:
        if not cfg.enable_attn_res:
            return hist[sub]
        ms, pp = cfg.attnres_max_sources, cfg.pin_prelude_attnres
        slots = attnres_source_slots(sub, eff_d, max_sources=ms, pin_prelude=pp)
        q_k = cfg.attnres_q_key_for_exec(sub, params)
        return _st._block_attnres([hist[s] for s in slots], params[q_k], eps)

    for el in range(eff_d):
        pl, sa, sf = cfg.phys_layer_for_exec(el), 2 * el, 2 * el + 1
        a_in, lk = _pull(sa), cfg.loop_emb_key_for_exec(el, params)
        if lk is not None:
            a_in = bf16(f32(a_in) + f32(bf16(params[lk])[None, None, :]))
        ln_a = rn(a_in, params[nk(el, "gamma_pre_attn")], eps)
        q4 = gemm(ln_a, params[f"layers.{pl}.w_qgkv"]).reshape(B, SEQ_LEN, 4, H, HEAD_DIM)
        q_n = rn(q4[:, :, 0], params[nk(el, "gamma_q")].reshape(H, HEAD_DIM), eps)
        k_n = rn(q4[:, :, 2], params[nk(el, "gamma_k")].reshape(H, HEAD_DIM), eps)
        sc = 0.125 * jnp.einsum("brhd,bchd->bhrc", q_n, k_n, preferred_element_type=jnp.float32)
        if cfg.enable_graph_bias:
            sc = sc + f32(bf16(params[f"layers.{pl}.b_graph"]))[:, edge_idx][None]
        pr = bf16(jax.nn.softmax(sc, axis=-1))
        o_r = jnp.einsum("bhrc,bchd->brhd", pr, q4[:, :, 3], preferred_element_type=jnp.float32)
        g_o = bf16(o_r * jax.nn.sigmoid(f32(q4[:, :, 1]))).reshape(B, SEQ_LEN, W)
        da = gemm(g_o, params[f"layers.{pl}.w_o"])
        hist.append(da if (cfg.enable_attn_res and sa % 4 == 0) else bf16(f32(hist[sa]) + f32(da)))

        ln_f = rn(_pull(sf), params[nk(el, "gamma_pre_ffn")], eps)
        f_gu = gemm(ln_f, params[f"layers.{pl}.w_gate_up"])
        f_act = bf16(jax.nn.silu(f32(f_gu[:, :, :F])) * f32(f_gu[:, :, F : 2 * F]))
        ffn_sums.append(jnp.sum(jnp.abs(f32(f_act)) * vm[:, None, None], axis=(0, 1)))
        rf = bf16(f32(hist[sf]) + f32(gemm(f_act, params[f"layers.{pl}.w_down"])))
        hist.append(rf)
        post_glob.append(f32(rf[:, 38, :]))

    enc = rn(_pull(2 * eff_d), params["final_norm.gamma"], eps)
    post_glob.append(f32(enc[:, 38, :]))
    return jnp.stack(post_glob, axis=1), jnp.stack(ffn_sums, axis=0)


def run_panel_backbone_probes_batched(
    params: ParamsDict,
    cfg: V72ModelConfig,
    panel: dict[str, Any],
    row_indices: np.ndarray,
    chunk_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Run static-shape JIT backbone probes over `row_indices` -> `(global_toks, ffn_mean_abs)`."""
    idx = np.asarray(row_indices, dtype=np.int32).reshape(-1)
    n = int(idx.shape[0])
    if n == 0:
        g0 = np.empty((0, cfg.eff_depth + 1, cfg.width), np.float32)
        return g0, np.zeros((cfg.eff_depth, cfg.ff_dim), np.float32)
    re = panel.get("tok_ext_u16") if cfg.has_tok_ext else None
    ev = np.asarray(panel["events_u32"], np.uint32)[idx]
    tp = np.asarray(panel["tok_pub_u16"], np.uint16)[idx]
    el = np.asarray(panel["event_lens"], np.int32)[idx]
    ex = np.asarray(re, np.uint16)[idx] if re is not None else None
    arrs = (tp, ev, el, ex)
    eb = min(max(1, int(chunk_size)), n)
    key = ("probe", cfg, eb, arrs[3] is not None, ev.shape[1])

    def _build() -> Any:
        @jax.jit
        def _fn(p, t, ev_a, el, ex, vm):
            return backbone_post_block_probes(
                p, cfg, t, ev_a, el, tokens_ext_bf16=ex, valid_mask=vm
            )

        return _fn

    res = _run_chunked(params, n, eb, arrs, _get_cached(key, _build), True)
    globs = [np.asarray(jax.device_get(g), np.float32)[:tk] for tk, (g, _) in res]
    ffn_acc = sum(np.asarray(jax.device_get(f), np.float64) for _, (_, f) in res)
    return np.concatenate(globs, axis=0), (ffn_acc / float(max(n * SEQ_LEN, 1))).astype(np.float32)


def _accum_group_sq(
    pa: dict[str, Any], pb: dict[str, Any] | None = None
) -> tuple[dict[str, float], dict[str, float], list[str]]:
    sq_a: dict[str, float] = {"total": 0.0}
    sq_d: dict[str, float] = {"total": 0.0}
    pmap = {
        "stem": "stem",
        "event_gru": "event_gru",
        "attnres": "attnres",
        "loop_emb": "loop_emb",
        "scorer": "scorer",
        "readout": "scorer",
        "final_norm": "final_norm",
    }
    for k, va in pa.items():
        ks = str(k)
        if ks.startswith("_") or (pb is not None and k not in pb):
            continue
        p0, *rest = ks.split(".", 2)
        if p0 == "layers" and rest and rest[0].isdigit():
            grp = f"layers.{rest[0]}"
        elif p0 == "rec" and rest and rest[0] == "loop_emb":
            grp = "loop_emb"
        else:
            grp = pmap.get(p0, "other")
        a = np.asarray(jax.device_get(va), dtype=np.float64)
        n2 = float(np.sum(a * a))
        sq_a["total"] += n2
        if grp != "other":
            sq_a[grp] = sq_a.get(grp, 0.0) + n2
        if pb is not None:
            d = np.asarray(jax.device_get(pb[k]), dtype=np.float64) - a
            d2 = float(np.sum(d * d))
            sq_d["total"] += d2
            if grp != "other":
                sq_d[grp] = sq_d.get(grp, 0.0) + d2
    gs = set(sq_a)
    lyrs = sorted((g for g in gs if g.startswith("layers.")), key=lambda s: int(s.split(".")[1]))
    order = (
        [g for g in ("stem", "event_gru") if g in gs]
        + lyrs
        + [g for g in ("attnres", "loop_emb", "scorer", "final_norm", "total") if g in gs]
    )
    return sq_a, sq_d, order


def compute_layerwise_frob_norms(params: dict[str, Any]) -> dict[str, float]:
    """Compute FP64 Frobenius norms for `stem, event_gru, layers.0..D-1, scorer, final_norm, total`."""
    sq, _, order = _accum_group_sq(params)
    return {g: math.sqrt(max(sq[g], 0.0)) for g in order}


def compute_layerwise_rel_update_ratios(
    pre_actor_p: dict[str, Any], post_actor_p: dict[str, Any]
) -> dict[str, float]:
    """Compute `||W_post - W_pre||_F / ||W_pre||_F` across layer groups and total."""
    pre_sq, dif_sq, order = _accum_group_sq(pre_actor_p, post_actor_p)
    return {
        g: math.sqrt(max(dif_sq[g], 0.0)) / max(math.sqrt(max(pre_sq[g], 0.0)), 1e-12)
        for g in order
    }


@jax.jit
def _tree_add_scaled_fn(ga: ParamsDict, gb: ParamsDict, sa: jax.Array, sb: jax.Array) -> ParamsDict:
    fa, fb = sa.astype(jnp.float32), sb.astype(jnp.float32)
    return jax.tree.map(lambda a, b: fa * a + fb * b, ga, gb)


@jax.jit
def _tree_scale_fn(tree: ParamsDict, scale: jax.Array) -> ParamsDict:
    s = scale.astype(jnp.float32)
    return jax.tree.map(lambda g: g * s, tree)


@jax.jit
def _tree_dot_norm2_fn(
    a_leaves: tuple[jax.Array, ...], b_leaves: tuple[jax.Array, ...]
) -> jax.Array:
    dot = jnp.float32(0.0)
    na2 = jnp.float32(0.0)
    nb2 = jnp.float32(0.0)
    for a, b in zip(a_leaves, b_leaves, strict=True):
        af = a.astype(jnp.float32)
        bf = b.astype(jnp.float32)
        dot = dot + jnp.sum(af * bf, dtype=jnp.float32)
        na2 = na2 + jnp.sum(af * af, dtype=jnp.float32)
        nb2 = nb2 + jnp.sum(bf * bf, dtype=jnp.float32)
    return jnp.stack((dot, na2, nb2))


def _tree_dot_norm2(ga: ParamsDict, gb: ParamsDict) -> tuple[float, float, float]:
    ks = sorted(k for k in ga if (not str(k).startswith("_")) and (k in gb))
    if not ks:
        return 0.0, 0.0, 0.0
    a_leaves = tuple(ga[k] if isinstance(ga[k], jax.Array) else jnp.asarray(ga[k]) for k in ks)
    b_leaves = tuple(gb[k] if isinstance(gb[k], jax.Array) else jnp.asarray(gb[k]) for k in ks)
    vals = np.asarray(jax.device_get(_tree_dot_norm2_fn(a_leaves, b_leaves)), dtype=np.float64)
    return float(vals[0]), float(vals[1]), float(vals[2])


def _tree_cos(ga: ParamsDict, gb: ParamsDict) -> float:
    dot, na2, nb2 = _tree_dot_norm2(ga, gb)
    den = math.sqrt(max(na2, 0.0) * max(nb2, 0.0))
    return float(dot / den) if den > 1e-30 else 0.0


def _three_way_gae_cache_key(trainer: Any) -> tuple[Any, ...]:
    rc, pc = trainer.rl_cfg, trainer.privq_cfg
    use_mu = bool(trainer._use_multi_utility)
    mu_tbl = trainer._mu_u4_table_d
    u4_key = tuple(np.asarray(trainer.u4).tolist())
    return (
        "gae3",
        pc,
        int(rc.num_cohorts),
        int(rc.horizon),
        int(rc.batch_per_cohort),
        int(trainer.pack_steps),
        bool(rc.use_q_boost),
        float(rc.gamma),
        float(rc.score_shaping_weight),
        float(rc.vgrp_blend),
        bool(rc.unify_trunc_head),
        int(trainer._max_events),
        u4_key,
        use_mu,
        id(mu_tbl) if (use_mu and mu_tbl is not None) else None,
        id(trainer.rollout_kernel_ops),
    )


def _get_three_way_gae_fn(trainer: Any) -> Any:
    rc, pc = trainer.rl_cfg, trainer.privq_cfg
    C, T, Bc = int(rc.num_cohorts), int(rc.horizon), int(rc.batch_per_cohort)
    K = int(trainer.pack_steps)
    Bm, n_st, n_grp = K * Bc, C * T, (C * T) // K
    use_mu, mu_tbl, u4 = bool(trainer._use_multi_utility), trainer._mu_u4_table_d, trainer.u4
    ro = trainer.rollout_kernel_ops
    key = _three_way_gae_cache_key(trainer)

    def _build() -> Any:
        pkw: dict[str, Any] = {"B_micro": Bm, "Bc": Bc, "max_ev": int(trainer._max_events)}
        pkw.update({"mu_u4_tbl": mu_tbl, "privq_cfg": pc, "rkops": ro, "rl_cfg": rc})
        pkw.update({"u4": u4, "use_mu": use_mu})
        prep_fn = build_sweep_post_prep(**pkw)

        @jax.jit
        def _three(pq_ema, pkts, ch_all, old_all, q_all, v_st, out_tb, boot_pkts):
            p = prep_fn(boot_pkts=boot_pkts, outcomes_tb=out_tb, privq_ema=pq_ema)

            def _m(x: jax.Array) -> jax.Array:
                return jnp.swapaxes(x, 0, 1).reshape((T, p.B_tot) + x.shape[3:])

            def _u(x: jax.Array) -> jax.Array:
                return jnp.swapaxes(x.reshape((T, C, Bc) + x.shape[2:]), 0, 1).reshape(n_grp, Bm)

            if (not rc.use_q_boost) and (v_st is not None):
                ve_all, qc_all = v_st.reshape(n_st, Bc), jnp.zeros((n_st, Bc), jnp.float32)
                boot_ve = _project_v4_constant_sum(p.boot_rp_tot, u4, p.boot_u4_seat_tot)
            else:
                lc_i = pkts.legal_counts.astype(jnp.int32)[:, :, None]
                vbk = jnp.arange(32, dtype=jnp.int32)[None, None, :] < lc_i
                po = jnp.where(vbk, jnp.exp(old_all), jnp.float32(0.0))
                zo, vn = jnp.sum(po, axis=-1), jnp.sum(po * q_all, axis=-1)
                ve_all = jnp.where(zo > 1e-7, vn / jnp.maximum(zo, 1e-30), vn).reshape(n_st, Bc)
                cl = jnp.clip(ch_all.astype(jnp.int32), 0, 31)[:, :, None]
                qc_all = jnp.take_along_axis(q_all, cl, axis=-1)[..., 0].reshape(n_st, Bc)
                boot_ve = p.boot_v_exp_abs

            td_tb = _m(out_tb.term_done.reshape(C, T, Bc))
            rk4_tb = _m(out_tb.term_rank4.reshape(C, T, Bc, 4))
            ds4_tb = _m(out_tb.ds4_pts.reshape(C, T, Bc, 4))
            if use_mu and out_tb.u4_seat_prof_id is not None and mu_tbl is not None:
                u4_tb = mu_tbl[_m(out_tb.u4_seat_prof_id.reshape(C, T, Bc, 4))]
                idx_r = jnp.clip(rk4_tb, 0, 3)[..., None]
                term_u = jnp.take_along_axis(u4_tb, idx_r, axis=-1)[..., 0]
            else:
                term_u = u4[jnp.clip(rk4_tb, 0, 3)]
            sh_w = rc.score_shaping_weight
            nt = sh_w * (ds4_tb / 25000.0) if sh_w != 0.0 else jnp.zeros_like(ds4_tb)
            vg = out_tb.kyoku_vgrp_rp_abs
            vg_tb = _m(vg.reshape(C, T, Bc, 4, 4)) if vg is not None else None
            kw: dict[str, Any] = {"actor_seat": _m(pkts.actor_seat.reshape(C, T, Bc))}
            kw.update({"rewards4": jnp.where(td_tb[..., None], term_u, nt), "ds4_pts": ds4_tb})
            kw.update({"term_done": td_tb, "kyoku_done": _m(out_tb.kyoku_done.reshape(C, T, Bc))})
            kw.update({"term_rank4_abs": rk4_tb, "v_exp": _m(ve_all.reshape(C, T, Bc))})
            kw.update({"q_chosen": _m(qc_all.reshape(C, T, Bc)), "boot_rp_abs": p.boot_rp_tot})
            kw.update({"u4": u4, "gamma": float(rc.gamma), "gae_lambda_critic": 1.0})
            kw.update({"use_q_boost": bool(rc.use_q_boost), "boot_v_exp_abs": boot_ve})
            kw.update({"kyoku_vgrp_rp_abs": vg_tb, "vgrp_blend": float(rc.vgrp_blend)})
            kw.update({"u4_seat_b44": p.boot_u4_seat_tot, "return_opp_cv_trace": False})
            kw["legal_counts"] = _m(pkts.legal_counts.reshape(C, T, Bc))
            pairs = ((1.0, 1.0), (0.98, 0.98), (0.98, 0.85))
            return tuple(
                _u(compute_semimdp_gae(gae_lambda=a, gae_lam_inter=b, **kw).adv_td)
                for a, b in pairs
            )

        return _three

    return _get_cached(key, _build)


def run_credit_quality_audit(trainer: Any, ctx: Any) -> dict[str, Any]:
    """Run Report #12 Part (2) 3-way GAE & split-half actor gradient audit on resident cohort."""
    rc = trainer.rl_cfg
    C, T, Bc = int(rc.num_cohorts), int(rc.horizon), int(rc.batch_per_cohort)
    K, n_mb = int(trainer.pack_steps), int(rc.num_minibatches)
    n_grp, Bm = (C * T) // K, K * Bc
    pq_in = ctx.privq_ema_ro if ctx.privq_ema_ro is not None else ctx.state.privq_ema
    g_a = (pq_in, ctx.pkts_all, ctx.ch_local_all, ctx.old_all, ctx.q_all)
    advs = _get_three_way_gae_fn(trainer)(*g_a, ctx.v_state_all, ctx.outcomes_tb, ctx.boot_tuple)
    fast_mb = bool(C >= 2 and C % 2 == 0 and n_mb >= 2 and n_mb % 2 == 0)
    h0 = h1 = None
    s0 = s1 = 1.0
    if fast_mb:
        split_mode = "cohort_mb"
    else:
        crn = max(1, int(rc.crn_group))
        if Bc >= 2 * crn or C < 2:
            split_mode = "lane_crn_mask" if Bc >= 2 * crn else "lane_even_mask"
            step = crn if Bc >= 2 * crn else 1
            ml = ((np.arange(Bc, dtype=np.int32) // step) % 2) == 0
            m_np = np.broadcast_to(ml[None, None, :], (n_grp, K, Bc)).reshape(n_grp, Bm)
        else:
            split_mode = "cohort_mask"
            ch0 = (np.arange(C, dtype=np.int32) % 2) == 0
            m_np = np.broadcast_to(ch0[:, None, None], (C, T // K, Bm)).reshape(n_grp, Bm)
            c0 = int(np.sum(ch0))
            s0, s1 = float(C) / float(max(c0, 1)), float(C) / float(max(C - c0, 1))
        md = jax.device_put(jnp.asarray(m_np, dtype=jnp.bool_), trainer._sharding)
        hb = ctx.hero_all.astype(jnp.bool_)
        h0, h1 = hb & md, hb & (~md)

    z0 = trainer._zero_f32_d
    z_tail = (z0, z0, z0, None, None, None, None, None, None, None, z0, z0, z0)
    g_base = (ctx.state.actor, ctx.pkts_all, ctx.ch_local_all, ctx.old_all, ctx.ema_all, ctx.q_all)
    g_targs = (ctx.rk4_all, ctx.hlg_all, ctx.hlgm_all)

    grad_add = getattr(trainer, "_actor_grad_add", None)
    one_f, half_f = jnp.float32(1.0), jnp.float32(0.5)

    def _eval_half(adv: jax.Array, hero: jax.Array, mbs: range, scale: float) -> ParamsDict:
        acc: ParamsDict | None = None
        for mb_i in mbs:
            mb_idx = trainer._mb_grp_indices_ident_d[mb_i]
            g_mb, _ = trainer._actor_grad_only(*g_base, hero, adv, *g_targs, mb_idx, *z_tail)
            if acc is None:
                acc = g_mb
            elif grad_add is not None:
                acc = grad_add(acc, g_mb)
            else:
                acc = _tree_add_scaled_fn(acc, g_mb, one_f, one_f)
        assert acc is not None
        mult_f = float(scale) / float(max(len(mbs), 1))
        return acc if abs(mult_f - 1.0) <= 1.0e-12 else _tree_scale_fn(acc, jnp.float32(mult_f))

    win_ms = list(getattr(trainer, "_win_gen_ms", ()))
    clean_s = float(np.mean(win_ms)) / 1000.0 if win_ms else 0.0
    full_g: dict[str, ParamsDict] = {}
    traces: dict[str, dict[str, float]] = {}
    for name, adv in zip(("exact", "lam98_98", "lam98_85"), advs, strict=True):
        if fast_mb:
            g0 = _eval_half(adv, ctx.hero_all, range(n_mb // 2), 1.0)
            g1 = _eval_half(adv, ctx.hero_all, range(n_mb // 2, n_mb), 1.0)
        else:
            assert h0 is not None and h1 is not None
            g0, g1 = _eval_half(adv, h0, range(n_mb), s0), _eval_half(adv, h1, range(n_mb), s1)
        d01, n0, n1 = _tree_dot_norm2(g0, g1)
        den = math.sqrt(max(n0, 0.0) * max(n1, 0.0))
        g_var = 0.25 * max(n0 + n1 - 2.0 * d01, 0.0)
        full_g[name] = _tree_add_scaled_fn(g0, g1, half_f, half_f)
        gn = math.sqrt(max(0.25 * (n0 + n1 + 2.0 * d01), 0.0))
        shc = float(d01 / den) if den > 1e-30 else 0.0
        traces[name] = {"split_half_cos": shc, "grad_norm": gn, "grad_var": g_var}
        traces[name]["grad_var_x_gen_s"] = g_var * clean_s
    out: dict[str, Any] = {"split_mode": split_mode, "clean_gen_s": clean_s, "traces": traces}
    out["cos_exact_vs_98_98"] = _tree_cos(full_g["exact"], full_g["lam98_98"])
    out["cos_exact_vs_98_85"] = _tree_cos(full_g["exact"], full_g["lam98_85"])
    out["cos_98_98_vs_98_85"] = _tree_cos(full_g["lam98_98"], full_g["lam98_85"])
    return out
