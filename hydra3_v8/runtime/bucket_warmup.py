"""bucket_warmup runtime helpers."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np

from hydra3_v8.runtime.b1_sinkhorn import (
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    INFONCE_G_BUCKETS,
    KIND_DISCARD,
    KIND_RIICHI_DISCARD,
    KIND_TSUMOGIRI,
)
from hydra3_v8.runtime.common import (
    LoadedTpuSearchModels,
    _DecoupledInfoNCEIndexedFn,
    _same_infer_pytree_sig,
)


def _update_stage1_cv_slices_np(
    *,
    has_mass: np.ndarray,
    ctrl_all: np.ndarray,
    sl_faces: np.ndarray,
    k0: int,
    k1: int,
    g_idx: list[int],
    l_idx: list[int],
    idx1: np.ndarray,
    ctrl_sel: np.ndarray | None = None,
    cv_sel_list: list[np.ndarray] | None = None,
    h_cands: Sequence[np.ndarray] | None = None,
    desc_hard: np.ndarray | None = None,
) -> None:
    """Update Stage-1 Theorem #115 residual CV slices (`ctrl_sel` / `cv_sel_list`) in place."""
    if ctrl_sel is None and (cv_sel_list is None or h_cands is None or desc_hard is None):
        return
    m_sl = int(ctrl_all.shape[2])
    l_arr = np.asarray(l_idx, dtype=np.intp)
    hm_sel = np.asarray(has_mass[l_arr], dtype=bool)
    if ctrl_sel is not None:
        g_arr = np.asarray(g_idx, dtype=np.intp)
        c_s1 = np.ascontiguousarray(ctrl_all[l_arr[:, None], idx1], dtype=np.float64)
        if not bool(np.all(hm_sel)):
            c_s1[~hm_sel] = 0.0
        ctrl_sel[g_arr, k0 : k0 + k1, :m_sl] = c_s1
    if cv_sel_list is not None and h_cands is not None and desc_hard is not None:
        db_cv = np.asarray(desc_hard, dtype=np.int32)
        for i, (gi, li) in enumerate(zip(g_idx, l_idx)):
            cv_g = cv_sel_list[gi]
            if not bool(hm_sel[i]):
                cv_g[:, k0 : k0 + k1] = 0.0
                continue
            face_to_col = {
                int(f): col for col, f in enumerate(sl_faces[li].tolist()) if 0 <= int(f) < 34
            }
            for cpos, slot in enumerate(np.asarray(h_cands[gi], dtype=np.int32).tolist()):
                kind = int(db_cv[gi, slot, DESC_COL_KIND])
                face = int(db_cv[gi, slot, DESC_COL_PRIMARY_FACE])
                if kind in (KIND_DISCARD, KIND_TSUMOGIRI, KIND_RIICHI_DISCARD):
                    col = face_to_col.get(face)
                    if col is not None and col < m_sl:
                        cv_g[cpos, k0 : k0 + k1] = ctrl_all[li, idx1[i], col]
                    else:
                        cv_g[cpos, k0 : k0 + k1] = 0.0
                else:
                    cv_g[cpos, k0 : k0 + k1] = 0.0


def plan_adaptive_k_stages(k_min: int, k_max: int) -> tuple[tuple[int, int], ...]:
    """Return doubling world-range stages `(w_start, w_end)` from `k_min` up to `k_max`."""
    km, kx = int(k_min), int(k_max)
    if km <= 0 or kx <= 0:
        raise ValueError(f"k_min ({km}) and k_max ({kx}) must both be positive")
    stages: list[tuple[int, int]] = []
    prev, cur = 0, min(km, kx)
    while prev < kx:
        stages.append((prev, cur))
        prev = cur
        cur = min(cur * 2, kx)
    return tuple(stages)


def asympcs_prune_survivors(
    log_pi_s: np.ndarray,
    q_s_cum: np.ndarray,
    w_cum: np.ndarray,
    tau: float,
    alpha: float,
    rho: float = 0.5,
    payoff_range: float = 22.0 / 12.0,
    m_init: int | None = None,
    *,
    ctrl_bank_mean: np.ndarray | None = None,
    ctrl_worlds: np.ndarray | None = None,
) -> np.ndarray:
    """Return surviving local indices `[<= S]` after paired-CRN anytime-valid AsympCS pruning."""
    lp = np.asarray(log_pi_s, dtype=np.float64)
    qs = np.asarray(q_s_cum, dtype=np.float64)
    ww = np.asarray(w_cum, dtype=np.float64)
    s_cnt = int(lp.shape[0])
    if s_cnt <= 1:
        return np.arange(s_cnt, dtype=np.int32)
    w_sum = float(np.sum(ww))
    if qs.shape[1] < 2 or w_sum <= 0.0:
        return np.arange(s_cnt, dtype=np.int32)
    if (ctrl_bank_mean is None) != (ctrl_worlds is None):
        raise ValueError("ctrl_bank_mean and ctrl_worlds must both be provided or both be None")

    p_w = ww / w_sum
    n_eff = 1.0 / max(float(np.sum(p_w * p_w)), 1.0e-30)
    if n_eff <= 1.0 + 1.0e-9:
        return np.arange(s_cnt, dtype=np.int32)

    tau_f, rho_f, r_f = float(tau), float(rho), max(0.0, float(payoff_range))
    if ctrl_bank_mean is not None and ctrl_worlds is not None:
        c_bar = np.asarray(ctrl_bank_mean, dtype=np.float64)
        cw = np.asarray(ctrl_worlds, dtype=np.float64)
        if c_bar.shape != lp.shape or cw.shape != qs.shape:
            raise ValueError(
                f"Control variate shape mismatch: c_bar={c_bar.shape}, cw={cw.shape}, "
                f"expected ({lp.shape}, {qs.shape})"
            )
        res_s = qs - cw
        q_bar = c_bar + (res_s @ p_w)
        scores = q_bar + tau_f * lp
        best_idx = int(np.argmax(scores))
        delta = scores[best_idx] - scores
        res_diff = res_s[best_idx][None, :] - res_s
        res_mu = res_diff @ p_w
        var_w = ((res_diff - res_mu[:, None]) ** 2) @ p_w
    else:
        scores = (qs @ p_w) + tau_f * lp
        best_idx = int(np.argmax(scores))
        diff = (qs[best_idx][None, :] + tau_f * lp[best_idx]) - (qs + tau_f * lp[:, None])
        delta = diff @ p_w
        var_w = ((diff - delta[:, None]) ** 2) @ p_w
    bonf_m = max((int(m_init) if m_init is not None else s_cnt) - 1, 1)
    alpha_g = max(min(float(alpha) / float(bonf_m), 1.0 - 1.0e-12), 1.0e-15)
    n_rho2 = n_eff * (rho_f * rho_f)
    c_factor = math.sqrt(
        (2.0 * (n_rho2 + 1.0) / max(n_eff * n_rho2, 1.0e-30))
        * math.log(math.sqrt(n_rho2 + 1.0) / alpha_g)
    )
    # Bounded-range rare-event variance pseudocount prevents zero-variance spurious pruning.
    var_floor = (0.25 * r_f * r_f) / max(n_eff * n_eff, 1.0)
    s_pair = np.sqrt(np.maximum(0.0, var_w * (n_eff / max(n_eff - 1.0, 1.0e-9))) + var_floor)
    rad = s_pair * c_factor
    keep = (np.arange(s_cnt) == best_idx) | (~(delta > rad))
    return np.flatnonzero(keep).astype(np.int32)


class PlannedWave(NamedTuple):
    """One CRN-preserving pure-model ragged rollout wave sized to `<= wave_cap` lanes."""

    root_ids: np.ndarray
    pair_root_local: np.ndarray
    pair_root_global: np.ndarray
    pair_cand_pos: np.ndarray
    pair_cand_act_id: np.ndarray
    init_bucket: int
    model_idx: int
    world_cols: np.ndarray
    is_s4w: bool = False


def pick_bucket(n_items: int, buckets: tuple[int, ...]) -> int:
    """Select the smallest static bucket >= `n_items` (clamped to `buckets[-1]`)."""
    return next((b for b in buckets if n_items <= b), buckets[-1])


def apply_prior_kl_floor_np(
    log_pi: np.ndarray,
    prior_kl_floor: float = 0.0,
    *,
    skip_floor: bool = False,
) -> np.ndarray:
    """Apply Ataraxos uniform-magnet KL floor relative to top-1 prior when `prior_kl_floor < 0`.

    When `skip_floor=True` (e.g. Oorasu 4th-place must-push guard), preserves exact raw
    `log_pi - max(log_pi)` without clamping so strong anti-fold actor barriers remain intact.
    """
    lp = np.asarray(log_pi, dtype=np.float64)
    fl = float(prior_kl_floor)
    if (not math.isfinite(fl)) or fl > 0.0:
        raise ValueError(f"prior_kl_floor must be finite and <= 0.0, got {prior_kl_floor!r}")
    if fl == 0.0 or lp.size == 0:
        return lp
    rel = lp - float(np.max(lp))
    if skip_floor:
        return rel
    return np.maximum(rel, fl)


def plan_crn_waves(
    root_cpos: Sequence[np.ndarray],
    root_cact: Sequence[np.ndarray],
    k_st: int,
    wave_cap: int,
    buckets: tuple[int, ...],
    *,
    model_idx: int = 0,
    world_cols: np.ndarray | None = None,
    num_models: int = 1,
    is_s4w: bool = False,
) -> list[PlannedWave]:
    """Pack `(root, cand)` pairs into balanced CRN-exact pure-model waves of `<= wave_cap` lanes."""
    k_i = int(k_st)
    tot_p = sum(int(cp.size) for cp in root_cpos)
    if k_i <= 0 or tot_p <= 0:
        return []
    w_cols = (
        np.arange(k_i, dtype=np.int32)
        if world_cols is None
        else np.ascontiguousarray(world_cols, dtype=np.int32)
    )
    max_p = max(1, int(wave_cap) // k_i)
    nonempty = sum(1 for cp in root_cpos if cp.size > 0)
    n_waves = max(1, math.ceil(tot_p / max_p))
    if (
        int(num_models) == 1
        and (not bool(is_s4w))
        and nonempty >= 2
        and n_waves == 1
        and tot_p * k_i >= 2048
    ):
        n_waves = 2

    waves: list[PlannedWave] = []
    cur: list[tuple[int, np.ndarray, np.ndarray]] = []
    cur_p = 0
    rem_p = tot_p
    rem_waves = n_waves

    def _emit(groups: Sequence[tuple[int, np.ndarray, np.ndarray]]) -> None:
        nonlocal rem_p, rem_waves
        r_ids = np.asarray([g for g, _, _ in groups], dtype=np.int32)
        r_loc = np.concatenate(
            [np.full(int(cp.size), i, dtype=np.int32) for i, (_, cp, _) in enumerate(groups)]
        )
        r_glb = np.concatenate([np.full(int(cp.size), g, dtype=np.int32) for g, cp, _ in groups])
        c_pos = np.concatenate([np.asarray(cp, dtype=np.int32) for _, cp, _ in groups])
        c_act = np.concatenate([np.asarray(ca, dtype=np.int32) for _, _, ca in groups])
        b_init = pick_bucket(int(c_pos.size) * k_i, buckets)
        waves.append(
            PlannedWave(
                r_ids, r_loc, r_glb, c_pos, c_act, b_init, int(model_idx), w_cols, bool(is_s4w)
            )
        )
        rem_p -= int(c_pos.size)
        rem_waves = max(1, rem_waves - 1)

    for g_idx, (cp, ca) in enumerate(zip(root_cpos, root_cact)):
        n_c = int(cp.size)
        if n_c <= 0:
            continue
        if n_c > max_p:
            if cur:
                _emit(cur)
                cur, cur_p = [], 0
            for off in range(0, n_c, max_p):
                _emit([(g_idx, cp[off : off + max_p], ca[off : off + max_p])])
            continue
        eff_waves = max(rem_waves, math.ceil(rem_p / max_p))
        lim_p = max_p if eff_waves <= 1 else min(max_p, max(1, math.ceil(rem_p / eff_waves)))
        if cur and cur_p + n_c > lim_p:
            _emit(cur)
            cur, cur_p = [], 0
        cur.append((g_idx, cp, ca))
        cur_p += n_c
    if cur:
        _emit(cur)
    return waves


def _plan_model_grouped_group(
    root_cpos: Sequence[np.ndarray],
    root_cact: Sequence[np.ndarray],
    w_s: int,
    w_e: int,
    num_models: int,
    wave_cap: int,
    buckets: tuple[int, ...],
    *,
    is_s4w: bool,
) -> list[PlannedWave]:
    p_cnt = max(1, int(num_models))
    per_model: list[list[PlannedWave]] = []
    for p in range(p_cnt):
        w_cols = np.asarray(
            [k for k in range(int(w_s), int(w_e)) if (k % p_cnt) == p],
            dtype=np.int32,
        )
        if w_cols.size == 0:
            continue
        w_p = plan_crn_waves(
            root_cpos,
            root_cact,
            int(w_cols.size),
            wave_cap,
            buckets,
            model_idx=p,
            world_cols=w_cols,
            num_models=p_cnt,
            is_s4w=is_s4w,
        )
        if w_p:
            per_model.append(w_p)
    if not per_model:
        return []
    interleaved: list[PlannedWave] = []
    max_len = max(len(ws) for ws in per_model)
    for idx in range(max_len):
        for ws in per_model:
            if idx < len(ws):
                interleaved.append(ws[idx])
    return interleaved


def plan_model_grouped_crn_waves(
    root_cpos: Sequence[np.ndarray],
    root_cact: Sequence[np.ndarray],
    w_s: int,
    w_e: int,
    num_models: int,
    wave_cap: int,
    buckets: tuple[int, ...],
    *,
    is_s4w_hard: np.ndarray | None = None,
    merge_within_wave_cap: bool = False,
) -> list[PlannedWave]:
    """Plan CRN-exact pure-model (`P=1`) waves interleaved across portfolio models.

    When `is_s4w_hard` (`bool[H]`) is provided, segregates `e1_s3` (`~is_s4w_hard`) and
    `s4_west` (`is_s4w_hard`) roots into separate waves (`e1_s3` first, tagged via
    `PlannedWave.is_s4w`) so 256-ply South-4/West-1 stragglers never inflate E1-S3 waves.
    When `merge_within_wave_cap=True` and combined E1 + S4W lanes for each portfolio model
    fit inside one `wave_cap` wave, packs them together to halve TPU wave launches and
    maximize MXU utilization without altering rollout math.
    """
    if is_s4w_hard is None:
        return _plan_model_grouped_group(
            root_cpos, root_cact, w_s, w_e, num_models, wave_cap, buckets, is_s4w=False
        )
    s4w_m = np.asarray(is_s4w_hard, dtype=bool)
    if s4w_m.ndim != 1 or int(s4w_m.shape[0]) != len(root_cpos):
        raise ValueError(
            f"is_s4w_hard shape {s4w_m.shape} does not match len(root_cpos)={len(root_cpos)}"
        )
    if merge_within_wave_cap and bool(np.any(~s4w_m)) and bool(np.any(s4w_m)):
        p_cnt = max(1, int(num_models))
        max_k_p = (max(0, int(w_e) - int(w_s)) + p_cnt - 1) // p_cnt
        tot_p = sum(int(cp.size) for cp in root_cpos)
        if tot_p * max_k_p <= int(wave_cap):
            return _plan_model_grouped_group(
                root_cpos, root_cact, w_s, w_e, num_models, wave_cap, buckets, is_s4w=False
            )
    empty_i32 = np.zeros((0,), dtype=np.int32)
    cpos_e1 = [cp if not bool(s4w_m[g]) else empty_i32 for g, cp in enumerate(root_cpos)]
    cact_e1 = [ca if not bool(s4w_m[g]) else empty_i32 for g, ca in enumerate(root_cact)]
    cpos_s4 = [cp if bool(s4w_m[g]) else empty_i32 for g, cp in enumerate(root_cpos)]
    cact_s4 = [ca if bool(s4w_m[g]) else empty_i32 for g, ca in enumerate(root_cact)]
    e1_waves = _plan_model_grouped_group(
        cpos_e1, cact_e1, w_s, w_e, num_models, wave_cap, buckets, is_s4w=False
    )
    s4_waves = _plan_model_grouped_group(
        cpos_s4, cact_s4, w_s, w_e, num_models, wave_cap, buckets, is_s4w=True
    )
    return e1_waves + s4_waves


def resolve_rollout_wave_cap(k_worlds: int, shortlist_m: int, *, is_cpu: bool) -> int:
    """Compute rollout wave capacity matching TPU (6144) vs CPU (256) floor."""
    min_w = int(k_worlds) * int(shortlist_m)
    return max(6144, min_w) if (not is_cpu) else max(256, min_w)


def resolve_sb_buckets(hero_buckets: Sequence[int]) -> tuple[int, ...]:
    """Resolve static SafeBayes actor buckets, adding 1024/2048 when `max >= 512`."""
    base = sorted({int(b) for b in hero_buckets if int(b) > 0})
    if not base:
        return ()
    if base[-1] >= 512:
        for extra in (1024, 2048):
            if extra not in base:
                base.append(extra)
        base.sort()
    return tuple(base)


def warmup_v8_tpu_buckets(
    *,
    root_jit: Callable[..., Any],
    hero_fwd_p: Any,
    hero_buckets: Sequence[int],
    wire_v: int,
    jits_by_cfg: Mapping[Any, dict[int, Callable[..., Any]]],
    portfolio_cfgs: Sequence[Any],
    portfolio_infs: Sequence[Any],
    rollout_buckets: tuple[int, ...],
    pub_splits: Mapping[int, tuple[int, int]],
    infonce_jit: Callable[..., Any] | None,
    infonce_params: Any,
    infonce_use_physics: bool,
    hero_width: int,
    k_prop: int,
    sh: Any,
    sb_actor_jit: Callable[..., Any] | None = None,
    infonce_indexed_jit: Callable[..., Any] | None = None,
    sb_buckets: Sequence[int] | None = None,
    portfolio_bound_jits: Sequence[Mapping[int, Callable[[Any], Any]]] | None = None,
    fused_portfolio_jits: Mapping[int, Callable[..., Any]] | None = None,
    packed_tok_pub: bool = False,
) -> None:
    """Pre-compile every static root, rollout, SafeBayes, and InfoNCE bucket before tick 1."""
    import jax
    import jax.numpy as jnp

    from hydra3_tpu import config as tpu_cfg

    bf16_dt = np.dtype(jnp.bfloat16)
    wv_i = int(wire_v)
    if packed_tok_pub and wv_i not in (6, 8):
        raise ValueError(
            f"warmup_v8_tpu_buckets: packed_tok_pub requires wire_v in (6, 8), got {wv_i}"
        )
    max_ev_fn = getattr(tpu_cfg, "default_max_events_for_wire", lambda w: 96 if int(w) == 7 else 72)
    has_ext_fn = getattr(tpu_cfg, "wire_has_tok_ext", lambda w: int(w) in (7, 8))
    has_cf_fn = getattr(tpu_cfg, "wire_has_cand_feat", lambda w: int(w) == 7)
    max_ev = int(max_ev_fn(wv_i))
    has_ext = bool(has_ext_fn(wv_i))
    has_cf = bool(has_cf_fn(wv_i))
    tok_ext_cols = int(tpu_cfg.TOK_EXT_COLS_V73)
    cand_feat_cols = int(tpu_cfg.CAND_FEAT_COLS_V73)

    def _make_root_dummy(bi: int) -> tuple[Any, ...]:
        raw: tuple[np.ndarray, ...] = (
            np.zeros((bi, 39, 128), dtype=np.uint16),
            np.zeros((bi, max_ev), dtype=np.uint32),
            np.zeros((bi,), dtype=np.int32),
            np.full((bi, 32, 16), -1, dtype=np.int8),
            np.ones((bi,), dtype=np.int32),
        )
        if has_ext:
            raw = (*raw, np.zeros((bi, 39, tok_ext_cols), dtype=np.uint16))
        if has_cf:
            raw = (*raw, np.zeros((bi, 32, cand_feat_cols), dtype=np.uint16))
        return jax.device_put(raw, sh)

    hero_b_set = {int(bi) for bi in hero_buckets}
    for bi in hero_buckets:
        d_raw = _make_root_dummy(int(bi))
        jax.block_until_ready(root_jit(hero_fwd_p, *d_raw))
        if sb_actor_jit is not None and sb_actor_jit is not root_jit:
            jax.block_until_ready(sb_actor_jit(hero_fwd_p, *d_raw))
    if sb_actor_jit is not None:
        sb_b_all = (
            resolve_sb_buckets(hero_buckets)
            if sb_buckets is None
            else tuple(sorted({int(b) for b in sb_buckets if int(b) > 0}))
        )
        for bi in sb_b_all:
            if bi in hero_b_set:
                continue
            d_raw = _make_root_dummy(int(bi))
            jax.block_until_ready(sb_actor_jit(hero_fwd_p, *d_raw))
    dev_set = getattr(sh, "device_set", None)
    single_dev = (sh is None) or (dev_set is None) or (len(dev_set) <= 1)
    if portfolio_bound_jits:
        # Warm closure-bound `const_args` JITs with raw C-contiguous `np.ndarray` on single-device
        # TPU/CPU so JAX caches the NumPy `CallSignature` for zero-wrapper C++ `DevicePutWithDevice`.
        for b_sz in rollout_buckets:
            _, tot_w = pub_splits[b_sz]
            zf = np.zeros((tot_w,), dtype=np.uint32)
            arg_b = zf if single_dev else jax.device_put(zf, sh)
            for bound_map in portfolio_bound_jits:
                bfn = bound_map.get(b_sz)
                if bfn is not None:
                    jax.block_until_ready(bfn(arg_b))
    else:
        for pc, j_map in jits_by_cfg.items():
            infs_pc = [inf for c_i, inf in zip(portfolio_cfgs, portfolio_infs) if c_i == pc]
            ref_inf = infs_pc[0]
            can_precompile = all(_same_infer_pytree_sig(ref_inf, inf) for inf in infs_pc[1:])
            for b_sz in rollout_buckets:
                _, tot_w = pub_splits[b_sz]
                zf = np.zeros((tot_w,), dtype=np.uint32)
                d_flat = jax.device_put(zf, sh)
                fn = j_map[b_sz]
                lower_fn = getattr(fn, "lower", None)
                if can_precompile and lower_fn is not None:
                    compiled_fn = lower_fn(ref_inf, d_flat).compile()
                    jax.block_until_ready(compiled_fn(ref_inf, d_flat))
                    j_map[b_sz] = compiled_fn
                else:
                    jax.block_until_ready(fn(ref_inf, d_flat))
    if fused_portfolio_jits and len(portfolio_cfgs) >= 2:
        p_cnt = len(portfolio_cfgs)
        for b_sz in rollout_buckets:
            ffn = fused_portfolio_jits.get(b_sz)
            if ffn is None:
                continue
            _, tot_w = pub_splits[b_sz]
            zf = np.zeros((tot_w,), dtype=np.uint32)
            args_f = (zf,) * p_cnt if single_dev else jax.device_put((zf,) * p_cnt, sh)
            jax.block_until_ready(ffn(*args_f))
    if infonce_indexed_jit is not None and infonce_params is not None and hero_buckets:
        ed_by_b = {
            int(bi): jax.device_put(np.zeros((int(bi), 39, hero_width), dtype=bf16_dt), sh)
            for bi in hero_buckets
        }
        is_decoupled = isinstance(infonce_indexed_jit, _DecoupledInfoNCEIndexedFn)
        for g_b in INFONCE_G_BUCKETS:
            feas_bi = [
                int(bi) for bi in hero_buckets if g_b <= pick_bucket(int(bi), INFONCE_G_BUCKETS)
            ]
            if not feas_bi:
                continue
            idx_d = jax.device_put(np.zeros((g_b,), dtype=np.int32), sh)
            wd = jax.device_put(np.zeros((g_b, k_prop, 4, 37), dtype=np.uint8), sh)
            pd = (
                jax.device_put(np.zeros((g_b, k_prop, 3, 4), dtype=np.uint32), sh)
                if infonce_use_physics
                else None
            )
            if is_decoupled:
                assert isinstance(infonce_indexed_jit, _DecoupledInfoNCEIndexedFn)
                e_sub0 = infonce_indexed_jit.gather_jit(ed_by_b[feas_bi[0]], idx_d)
                if infonce_use_physics:
                    jax.block_until_ready(
                        infonce_indexed_jit.score_jit(infonce_params, e_sub0, wd, pd)
                    )
                else:
                    jax.block_until_ready(infonce_indexed_jit.score_jit(infonce_params, e_sub0, wd))
                for bi in feas_bi[1:]:
                    jax.block_until_ready(infonce_indexed_jit.gather_jit(ed_by_b[bi], idx_d))
            else:
                for bi in feas_bi:
                    ed = ed_by_b[bi]
                    if infonce_use_physics:
                        jax.block_until_ready(
                            infonce_indexed_jit(infonce_params, ed, idx_d, wd, pd)
                        )
                    else:
                        jax.block_until_ready(infonce_indexed_jit(infonce_params, ed, idx_d, wd))
    elif infonce_jit is not None and infonce_params is not None:
        for g_b in INFONCE_G_BUCKETS:
            ed = jax.device_put(np.zeros((g_b, 39, hero_width), dtype=bf16_dt), sh)
            wd = jax.device_put(np.zeros((g_b, k_prop, 4, 37), dtype=np.uint8), sh)
            if infonce_use_physics:
                pd = jax.device_put(np.zeros((g_b, k_prop, 3, 4), dtype=np.uint32), sh)
                jax.block_until_ready(infonce_jit(infonce_params, ed, wd, pd))
            else:
                jax.block_until_ready(infonce_jit(infonce_params, ed, wd))


def warmup_loaded_tpu_models(models: LoadedTpuSearchModels, ext_cfg: Any, cfg: Any) -> None:
    """Warm every root, rollout, SafeBayes, and InfoNCE bucket when executing on TPU."""
    if models.is_cpu:
        return
    use_sb_jit = float(getattr(cfg, "safebayes_eta", 0.0)) > 0.0 and not bool(
        getattr(cfg, "oracle_belief", False)
    )
    use_fused_p = bool(getattr(cfg, "fuse_portfolio_waves", True)) and bool(
        models.fused_portfolio_jits
    )
    warmup_v8_tpu_buckets(
        root_jit=models.root_jit,
        hero_fwd_p=models.hero_fwd_p,
        hero_buckets=ext_cfg.resolve_buckets(cfg.cohort_batch),
        wire_v=int(cfg.wire_version),
        jits_by_cfg=models.jits_by_cfg,
        portfolio_cfgs=models.portfolio_cfgs,
        portfolio_infs=models.portfolio_infs,
        rollout_buckets=models.rollout_buckets,
        pub_splits=models.pub_splits,
        infonce_jit=models.infonce_jit,
        infonce_params=models.infonce_params,
        infonce_use_physics=models.infonce_use_physics,
        hero_width=int(models.hero_cfg.width),
        k_prop=int(cfg.k_prop),
        sh=models.sharding,
        sb_actor_jit=models.sb_actor_jit if use_sb_jit else None,
        infonce_indexed_jit=models.infonce_indexed_jit,
        portfolio_bound_jits=models.portfolio_bound_jits or None,
        fused_portfolio_jits=models.fused_portfolio_jits if use_fused_p else None,
        packed_tok_pub=bool(getattr(cfg, "packed_tok_pub", False)),
    )
