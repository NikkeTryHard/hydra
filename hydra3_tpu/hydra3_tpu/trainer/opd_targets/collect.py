"""Root collection, world sampling, and repair/injection batches for OPD targets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import numpy as np

from ...config import PRIV_EXTRA_COLS
from ...model import ParamsDict
from ..exposure_helpers import (
    _compute_b1_mis_ll_batch_np,
    _extract_opd_genbutsu_u8,
)
from ..league_metrics_helpers import _put_one, _put_tuple
from ..raw_unpack_split import _prefetch_d2h


@dataclass
class CollectedOpdRoots:
    sp: Any
    max_roots: int
    g_cnt: int
    kept_roots: list[tuple[Any, ...]]
    sb_all: list[bytes]
    old_k: np.ndarray
    ema_k: np.ndarray | None
    tok_k: np.ndarray
    ev_k: np.ndarray
    el_k: np.ndarray
    desc_k: np.ndarray
    lc_k: np.ndarray
    tok_ext_k: np.ndarray | None
    cand_feat_k: np.ndarray | None
    worlds_all: np.ndarray
    wvalid_all: np.ndarray
    priv_all: np.ndarray
    dealin_all: np.ndarray
    ll_delta_all: np.ndarray
    base_seed: int
    wave_g: int
    depth: int


def collect_opd_roots(
    self: Any,
    captured_roots: list[tuple[Any, ...]],
    old_all: jax.Array,
    ema_all: jax.Array,
    actor_belief_params: ParamsDict | None,
    rl_cfg: Any,
    mext: Any,
    k_worlds: int,
    def_frac: float,
    def_cnt: int,
    use_eq_anchor: bool,
    gen: int,
) -> CollectedOpdRoots | None:
    sp = self._opd_search_pool
    max_roots = max(1, int(rl_cfg.opd_max_roots))
    cap_n = max(1, max_roots * 4)
    n_cap = len(captured_roots)
    grp_ids = np.asarray([r[0] for r in captured_roots], dtype=np.int32)
    row_ids = np.asarray([r[1] for r in captured_roots], dtype=np.int32)
    tok_all = np.stack([r[3] for r in captured_roots], axis=0)
    ev_all = np.stack([r[4] for r in captured_roots], axis=0)
    el_all = np.asarray([r[5] for r in captured_roots], dtype=np.int32)
    desc_all = np.stack([r[6] for r in captured_roots], axis=0)
    lc_all = np.asarray([r[7] for r in captured_roots], dtype=np.int32)

    hard_f = np.zeros((n_cap,), dtype=np.bool_)
    old_g_np = np.zeros((n_cap, 32), dtype=np.float32)
    ema_g_np: np.ndarray | None = np.zeros((n_cap, 32), dtype=np.float32) if use_eq_anchor else None
    ema_src_d = ema_all if use_eq_anchor else old_all
    for off in range(0, n_cap, cap_n):
        take = min(cap_n, n_cap - off)
        if take == cap_n:
            g_p = grp_ids[off : off + cap_n]
            r_p = row_ids[off : off + cap_n]
            lc_p = lc_all[off : off + cap_n]
            d_p = desc_all[off : off + cap_n]
            t_p = tok_all[off : off + cap_n]
        else:
            g_p = np.zeros((cap_n,), dtype=np.int32)
            r_p = np.zeros((cap_n,), dtype=np.int32)
            lc_p = np.zeros((cap_n,), dtype=np.int32)
            d_p = np.zeros((cap_n, 32, 16), dtype=np.int8)
            t_p = np.zeros((cap_n, 39, 128), dtype=np.uint16)
            g_p[:take] = grp_ids[off : off + take]
            r_p[:take] = row_ids[off : off + take]
            lc_p[:take] = lc_all[off : off + take]
            d_p[:take] = desc_all[off : off + take]
            t_p[:take] = tok_all[off : off + take]
        hf_d, og_d, eg_d = self._opd_hard_mask_fn(
            old_all,
            ema_src_d,
            *_put_tuple((g_p, r_p, lc_p, d_p, t_p), self._sharding),
        )
        hf_h, og_h, eg_h = jax.device_get((hf_d, og_d, eg_d))
        hard_f[off : off + take] = np.asarray(hf_h[:take], dtype=np.bool_)
        old_g_np[off : off + take] = np.asarray(og_h[:take], dtype=np.float32)
        if ema_g_np is not None:
            ema_g_np[off : off + take] = np.asarray(eg_h[:take], dtype=np.float32)

    keep_idx = np.flatnonzero(hard_f)
    if keep_idx.size == 0:
        return None
    if keep_idx.size > max_roots:
        # P1-14: Seeded uniform sampling across all rollout ticks/minibatches (no prefix bias).
        sel_seed = (int(self.seed) ^ (int(gen) * 0x9E3779B97F4A7C15) ^ 0xA5A5A5A55A5A5A5A) & (
            (1 << 64) - 1
        )
        sel_rng = np.random.default_rng(sel_seed)
        keep_idx = np.sort(sel_rng.choice(keep_idx, size=max_roots, replace=False))
    g_cnt = int(keep_idx.size)
    kept_roots = [captured_roots[int(i)] for i in keep_idx]
    sb_all = [bytes(root[2]) for root in kept_roots]
    old_k = old_g_np[keep_idx]
    ema_k = ema_g_np[keep_idx] if ema_g_np is not None else None
    tok_k = tok_all[keep_idx]
    ev_k = ev_all[keep_idx]
    el_k = el_all[keep_idx]
    desc_k = desc_all[keep_idx]
    lc_k = lc_all[keep_idx]
    has_ext_roots = self._has_tok_ext and all(
        len(root) >= 10 and root[9] is not None for root in kept_roots
    )
    has_cf_roots = self._has_cand_feat and all(
        len(root) >= 11 and root[10] is not None for root in kept_roots
    )
    tok_ext_k: np.ndarray | None = (
        np.stack([root[9] for root in kept_roots], axis=0) if has_ext_roots else None
    )
    cand_feat_k: np.ndarray | None = (
        np.stack([root[10] for root in kept_roots], axis=0) if has_cf_roots else None
    )
    gb_np = _extract_opd_genbutsu_u8(tok_k)

    worlds_all = np.zeros((g_cnt, k_worlds, 4, 37), dtype=np.uint8)
    wvalid_all = np.zeros((g_cnt, k_worlds), dtype=np.uint8)
    priv_all = np.zeros((g_cnt, k_worlds, 39, PRIV_EXTRA_COLS), dtype=np.uint16)
    dealin_all = np.zeros((g_cnt, 34), dtype=np.float32)
    ll_delta_all = np.zeros((g_cnt, k_worlds), dtype=np.float32)
    base_seed = (int(self.seed) ^ (int(gen) * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1)

    opd_wave_cap = max(2048, k_worlds) if self.device.platform == "tpu" else max(k_worlds, 16)
    wave_g = max(1, opd_wave_cap // k_worlds)

    depth = max(0, int(rl_cfg.opd_rollout_depth))
    repair_batch_fn = getattr(mext, "repair_and_validate_riichi_worlds_batch", None)
    sample_b1b2_batch_fn = getattr(mext, "sample_conserved_worlds_b1_b2_batch", None)
    inject_batch_fn = getattr(mext, "inject_worlds_priv_extra_and_dealin_batch", None)

    row_sums_all: np.ndarray | None = None
    b1_probs_all: np.ndarray | None = None
    b2_wait_probs_all: np.ndarray | None = None
    use_bnet_sampler = (
        (self._bnet_params is not None)
        and (self._opd_bnet_sample_fn is not None)
        and (actor_belief_params is not None)
        and (self._opd_actor_belief_fn is not None)
    )
    if actor_belief_params is not None and self._opd_actor_belief_fn is not None:
        row_sums_all = np.zeros((g_cnt, 4), dtype=np.int32)
        col_sums_all = np.zeros((g_cnt, 37), dtype=np.int32)
        rii_mask_all = np.zeros((g_cnt,), dtype=np.int32)
        used_batch_meta = False
        if sample_b1b2_batch_fn is not None:
            try:
                meta_b = sample_b1b2_batch_fn(sp, sb_all, None, None, K=0, seed=0)
                if (
                    isinstance(meta_b, dict)
                    and ("zone_sz" in meta_b)
                    and ("unseen_37" in meta_b)
                    and ("riichi_mask" in meta_b)
                ):
                    row_sums_all[:] = np.asarray(meta_b["zone_sz"], dtype=np.int32).reshape(
                        g_cnt, 4
                    )
                    col_sums_all[:] = np.asarray(meta_b["unseen_37"], dtype=np.int32).reshape(
                        g_cnt, 37
                    )
                    rii_mask_all[:] = np.asarray(meta_b["riichi_mask"], dtype=np.int32).reshape(
                        g_cnt
                    )
                    used_batch_meta = True
            except (RuntimeError, TypeError, ValueError):
                used_batch_meta = False
        if not used_batch_meta:
            for ri, sb in enumerate(sb_all):
                meta_sw = mext.sample_conserved_worlds_b1_b2(sp, sb, K=0, seed=0)
                row_sums_all[ri] = np.asarray(meta_sw["zone_sz"], dtype=np.int32)
                col_sums_all[ri] = np.asarray(meta_sw["unseen_37"], dtype=np.int32)
                rii_mask_all[ri] = int(meta_sw["riichi_mask"])
        if not use_bnet_sampler:
            b1_probs_all = np.zeros((g_cnt, 4, 37), dtype=np.float32)
            b2_wait_probs_all = np.zeros((g_cnt, 3, 34), dtype=np.float32)
        belief_futs: list[tuple[int, int, tuple[jax.Array, ...]]] = []
        for off in range(0, g_cnt, wave_g):
            take = min(wave_g, g_cnt - off)
            if take == wave_g:
                w_idx = np.arange(off, off + wave_g, dtype=np.int32)
            else:
                w_idx = np.concatenate(
                    [
                        np.arange(off, off + take, dtype=np.int32),
                        np.full((wave_g - take,), off + take - 1, dtype=np.int32),
                    ]
                )
            bel_raw: tuple[Any, ...] = (
                tok_k[w_idx],
                ev_k[w_idx],
                el_k[w_idx],
                row_sums_all[w_idx],
                col_sums_all[w_idx],
            )
            if tok_ext_k is not None:
                bel_dev = _put_tuple(bel_raw + (tok_ext_k[w_idx],), self._sharding)
                t_b_d, e_b_d, el_b_d, rs_b_d, cs_b_d, ext_b_d = bel_dev
                enc_w, b1_w, b2_wl_w, b2_wp_w = self._opd_actor_belief_fn(
                    actor_belief_params, t_b_d, e_b_d, el_b_d, rs_b_d, cs_b_d, ext_b_d
                )
            else:
                t_b_d, e_b_d, el_b_d, rs_b_d, cs_b_d = _put_tuple(bel_raw, self._sharding)
                enc_w, b1_w, b2_wl_w, b2_wp_w = self._opd_actor_belief_fn(
                    actor_belief_params, t_b_d, e_b_d, el_b_d, rs_b_d, cs_b_d
                )
            if use_bnet_sampler:
                assert self._bnet_params is not None and self._opd_bnet_sample_fn is not None
                rm_b_d = _put_one(rii_mask_all[w_idx], self._sharding)
                bk_seed = int((base_seed ^ (off * 0x9E3779B97F4A7C15)) & 0x7FFFFFFF)
                bnet_key_d = jax.device_put(jax.random.PRNGKey(bk_seed), self._sharding)
                w_b_d, wv_b_d, ll_b_d = self._opd_bnet_sample_fn(
                    self._bnet_params,
                    enc_w,
                    b2_wl_w,
                    t_b_d,
                    rs_b_d,
                    cs_b_d,
                    rm_b_d,
                    bnet_key_d,
                )
                _prefetch_d2h(w_b_d)
                _prefetch_d2h(wv_b_d)
                _prefetch_d2h(ll_b_d)
                belief_futs.append((off, take, (w_b_d, wv_b_d, ll_b_d)))
            else:
                _prefetch_d2h(b1_w)
                _prefetch_d2h(b2_wp_w)
                belief_futs.append((off, take, (b1_w, b2_wp_w)))
        if belief_futs:
            gathered_b = jax.device_get([f[2] for f in belief_futs])
            if use_bnet_sampler:
                for (off, take, _), (w_b_h, wv_b_h, ll_b_h) in zip(belief_futs, gathered_b):
                    worlds_all[off : off + take] = np.asarray(w_b_h[:take], dtype=np.uint8)
                    wvalid_all[off : off + take] = np.asarray(wv_b_h[:take], dtype=np.uint8)
                    ll_delta_all[off : off + take] = np.asarray(ll_b_h[:take], dtype=np.float32)
            else:
                assert b1_probs_all is not None and b2_wait_probs_all is not None
                for (off, take, _), (b1_h, b2_h) in zip(belief_futs, gathered_b):
                    b1_probs_all[off : off + take] = np.asarray(b1_h[:take], dtype=np.float32)
                    b2_wait_probs_all[off : off + take] = np.asarray(b2_h[:take], dtype=np.float32)

    if use_bnet_sampler:
        # P0-03 FIX: SWAR-repair all Riichi seats to legal tenpai + exact partial furiten ll.
        if repair_batch_fn is not None:
            rep = repair_batch_fn(
                sp,
                sb_all,
                np.ascontiguousarray(worlds_all, dtype=np.uint8),
                genbutsu_3x34=gb_np,
                seed=base_seed,
            )
            worlds_all[:] = np.asarray(rep["worlds_4x37"], dtype=np.uint8).reshape(
                g_cnt, k_worlds, 4, 37
            )
            wvalid_all &= np.asarray(rep["world_valid"], dtype=np.uint8).reshape(g_cnt, k_worlds)
            fur_pen = np.asarray(
                rep.get("furiten_penalty", rep.get("log_lik_delta", 0.0)), dtype=np.float32
            )
            ll_delta_all[:] = np.where(
                wvalid_all > 0, np.clip(ll_delta_all + fur_pen, -12.0, 12.0), 0.0
            ).astype(np.float32)
    else:
        # P1-02 + P1-11 FIX: multi-threaded C++ B1/B2 batch sampler + balance-heuristic MIS ll.
        if sample_b1b2_batch_fn is not None:
            sw_b = sample_b1b2_batch_fn(
                sp,
                sb_all,
                (
                    np.ascontiguousarray(b1_probs_all, dtype=np.float32)
                    if b1_probs_all is not None
                    else None
                ),
                (
                    np.ascontiguousarray(b2_wait_probs_all, dtype=np.float32)
                    if b2_wait_probs_all is not None
                    else None
                ),
                K=k_worlds,
                seed=base_seed,
                defensive_temp=1.35,
                defensive_count=def_cnt,
                genbutsu_3x34=gb_np,
            )
            worlds_all[:] = np.asarray(sw_b["worlds_4x37"], dtype=np.uint8).reshape(
                g_cnt, k_worlds, 4, 37
            )
            wvalid_all[:] = np.asarray(sw_b["world_valid"], dtype=np.uint8).reshape(g_cnt, k_worlds)
            sw_ll = sw_b.get("log_lik_delta", sw_b.get("ll_delta"))
            if sw_ll is not None:
                ll_delta_all[:] = np.where(
                    wvalid_all > 0,
                    np.clip(
                        np.asarray(sw_ll, dtype=np.float32).reshape(g_cnt, k_worlds),
                        -12.0,
                        12.0,
                    ),
                    0.0,
                ).astype(np.float32)
            elif b1_probs_all is not None and row_sums_all is not None:
                ll_delta_all[:] = _compute_b1_mis_ll_batch_np(
                    worlds_all,
                    wvalid_all,
                    b1_probs_all,
                    row_sums_all,
                    def_cnt=def_cnt,
                    def_temp=1.35,
                )
        else:
            zone_sz_fb = np.zeros((g_cnt, 4), dtype=np.int32)
            has_cpp_ll = False
            for ri, sb in enumerate(sb_all):
                r_seed = (base_seed + ri * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
                b1_i = (
                    np.ascontiguousarray(b1_probs_all[ri], dtype=np.float32)
                    if b1_probs_all is not None
                    else None
                )
                b2_i = (
                    np.ascontiguousarray(b2_wait_probs_all[ri], dtype=np.float32)
                    if b2_wait_probs_all is not None
                    else None
                )
                sw = mext.sample_conserved_worlds_b1_b2(
                    sp,
                    sb,
                    b1_probs=b1_i,
                    b2_wait_probs=b2_i,
                    K=k_worlds,
                    seed=r_seed,
                    defensive_temp=1.35,
                    defensive_count=def_cnt,
                )
                worlds_all[ri] = np.asarray(sw["worlds_4x37"], dtype=np.uint8)
                wvalid_all[ri] = np.asarray(sw["world_valid"], dtype=np.uint8)
                zone_sz_fb[ri] = np.asarray(sw["zone_sz"], dtype=np.int32)
                sw_ll_i = sw.get("log_lik_delta", sw.get("ll_delta"))
                if sw_ll_i is not None:
                    has_cpp_ll = True
                    ll_delta_all[ri] = np.where(
                        wvalid_all[ri] > 0,
                        np.clip(np.asarray(sw_ll_i, dtype=np.float32), -12.0, 12.0),
                        0.0,
                    ).astype(np.float32)
            if (not has_cpp_ll) and (b1_probs_all is not None):
                ll_delta_all[:] = _compute_b1_mis_ll_batch_np(
                    worlds_all,
                    wvalid_all,
                    b1_probs_all,
                    zone_sz_fb,
                    def_cnt=def_cnt,
                    def_temp=1.35,
                )

    need_dealin = bool(depth > 0 and def_frac > 0.0)
    if inject_batch_fn is not None:
        inj_b = inject_batch_fn(
            sp,
            sb_all,
            np.ascontiguousarray(worlds_all, dtype=np.uint8),
            np.ascontiguousarray(wvalid_all, dtype=np.uint8),
            seed=base_seed ^ 0x517CC1B727220A95,
            payoff=self.u4_np,
            compute_dealin=need_dealin,
        )
        priv_all[:] = np.asarray(inj_b["priv_extra_u16"], dtype=np.uint16).reshape(
            g_cnt, k_worlds, 39, PRIV_EXTRA_COLS
        )
        dealin_all[:] = np.asarray(inj_b["deal_in_prob"], dtype=np.float32).reshape(g_cnt, 34)
    else:
        for ri, sb in enumerate(sb_all):
            r_seed = (base_seed + ri * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
            inj = mext.inject_worlds_priv_extra_and_dealin(
                sp,
                sb,
                worlds_all[ri],
                wvalid_all[ri],
                seed=r_seed ^ 0x517CC1B727220A95,
                payoff=self.u4_np,
            )
            priv_all[ri] = np.asarray(inj["priv_extra_u16"], dtype=np.uint16)
            dealin_all[ri] = np.asarray(inj["deal_in_prob"], dtype=np.float32)

    return CollectedOpdRoots(
        sp=sp,
        max_roots=max_roots,
        g_cnt=g_cnt,
        kept_roots=kept_roots,
        sb_all=sb_all,
        old_k=old_k,
        ema_k=ema_k,
        tok_k=tok_k,
        ev_k=ev_k,
        el_k=el_k,
        desc_k=desc_k,
        lc_k=lc_k,
        tok_ext_k=tok_ext_k,
        cand_feat_k=cand_feat_k,
        worlds_all=worlds_all,
        wvalid_all=wvalid_all,
        priv_all=priv_all,
        dealin_all=dealin_all,
        ll_delta_all=ll_delta_all,
        base_seed=base_seed,
        wave_g=wave_g,
        depth=depth,
    )
