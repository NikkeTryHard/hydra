"""infonce_score runtime helpers."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

import numpy as np

from hydra3_v8.runtime.b1_sinkhorn import (
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    DESC_COL_PRIMARY_RED,
    INFONCE_G_BUCKETS,
    KIND_DISCARD,
    KIND_RIICHI_DISCARD,
    KIND_RON,
    KIND_TSUMO,
    KIND_TSUMOGIRI,
    TOK_HERO_SEAT_ROW,
    TOK_MATCH_COL_CERT_BOTTOM,
    TOK_MATCH_COL_CERT_TOP,
    TOK_MATCH_COL_IS_HAITEI,
    TOK_MATCH_COL_OORASU_SUB30K,
    TOK_MATCH_COL_STILL_4TH_ENDS,
    TOK_MATCH_ROW,
    TOK_SEAT_COL_RIICHI,
    _bf16_u16_to_f32,
)
from hydra3_v8.runtime.bucket_warmup import _update_stage1_cv_slices_np, pick_bucket
from hydra3_v8.runtime.common import (
    _DecoupledInfoNCEIndexedFn,
    _twin_collapse_mask_and_logits_np,
    prefetch_d2h,
)

_GATHER_ENC_JIT_CACHE: dict[int, Callable[[Any, Any], Any]] = {}


def weighted_pair_se_np(diff: np.ndarray, p_w: np.ndarray, n_eff: float) -> float:
    """Weighted Kish-ESS paired standard error of `E_w[diff]`."""
    if n_eff <= 1.0 + 1.0e-9:
        return 0.0
    mu = float(np.dot(p_w, diff))
    var = float(np.dot(p_w, (diff - mu) ** 2))
    return math.sqrt(max(0.0, var / max(n_eff - 1.0, 1.0e-12)))


def paired_crn_se_vs_prior_np(
    q_acc_g: np.ndarray,
    best_g: int,
    w_worlds: np.ndarray,
    *,
    prior_idx: int = 0,
    ctrl_worlds_g: np.ndarray | None = None,
) -> float:
    """Paired CRN SE of `Q[best_g] - Q[prior_idx]` across all shared finite worlds."""
    bg, pi = int(best_g), int(prior_idx)
    if bg == pi:
        return 0.0
    qa = np.asarray(q_acc_g, dtype=np.float64)
    ww = np.asarray(w_worlds, dtype=np.float64)
    shared = np.isfinite(qa[bg]) & np.isfinite(qa[pi])
    n_sh = int(np.sum(shared))
    if n_sh < 2:
        return 0.0
    w_sh = ww[shared]
    w_sum = float(np.sum(w_sh))
    if w_sum <= 0.0:
        w_sh = np.ones((n_sh,), dtype=np.float64)
        w_sum = float(n_sh)
    p_sh = w_sh / w_sum
    n_eff = 1.0 / max(float(np.sum(p_sh * p_sh)), 1.0e-30)
    if ctrl_worlds_g is not None:
        cw = np.asarray(ctrl_worlds_g, dtype=np.float64)
        diff = (qa[bg, shared] - cw[bg, shared]) - (qa[pi, shared] - cw[pi, shared])
    else:
        diff = qa[bg, shared] - qa[pi, shared]
    return weighted_pair_se_np(diff, p_sh, n_eff)


def apply_root_agari_and_twin_gate_np(
    logits: np.ndarray,
    desc_bk: np.ndarray,
    legal_counts: np.ndarray,
    tok_pub_128: np.ndarray | None,
    *,
    agari_certified: bool = True,
    collapse_red5_dominated: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unified pre-search root gate: RC-7 `AgariOrder.CERTIFIED` + same-tile twin collapse.

    When `collapse_red5_dominated=True`, additionally collapses dominated red-5 discards into
    co-occurring black-5 discards (separately in dama vs Riichi groups) via `logaddexp`, skipping
    Oorasu sub-30k West-entry sashikomi rows (`tok[:, 38, 97] > 0.5`).

    Returns `(eff_logits [B, K], chosen [B], has_cert_top [B], eff_valid_cnt [B])`.
    """
    lg = np.asarray(logits, dtype=np.float32)
    b_sz, k_max = int(lg.shape[0]), int(lg.shape[1])
    lc = np.asarray(legal_counts, dtype=np.int32)
    valid = np.arange(k_max, dtype=np.int32)[None, :] < lc[:, None]
    kind = np.asarray(desc_bk[:, :, DESC_COL_KIND], dtype=np.int32)
    tok = None if tok_pub_128 is None else np.asarray(tok_pub_128)

    if agari_certified and tok is not None and tok.ndim == 3 and tok.shape[-1] >= 117:
        is_cb_tsumo = _bf16_u16_to_f32(tok[:, TOK_MATCH_ROW, TOK_MATCH_COL_CERT_BOTTOM]) > 0.5
        hero_riichi = _bf16_u16_to_f32(tok[:, TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RIICHI]) > 0.5
        is_haitei = _bf16_u16_to_f32(tok[:, TOK_MATCH_ROW, TOK_MATCH_COL_IS_HAITEI]) > 0.5
        is_cb_ron = (
            (_bf16_u16_to_f32(tok[:, TOK_MATCH_ROW, TOK_MATCH_COL_STILL_4TH_ENDS]) > 0.5)
            & (~hero_riichi)
            & (~is_haitei)
        )
        raw_cb = (
            valid
            & (lc[:, None] >= 2)
            & (
                ((kind == KIND_TSUMO) & is_cb_tsumo[:, None])
                | ((kind == KIND_RON) & is_cb_ron[:, None])
            )
        )
        suppress_cb = raw_cb & np.any(valid & (~raw_cb), axis=-1, keepdims=True)
        is_ct = _bf16_u16_to_f32(tok[:, TOK_MATCH_ROW, TOK_MATCH_COL_CERT_TOP]) > 0.5
        ct_ok = valid & ((kind == KIND_RON) | (kind == KIND_TSUMO)) & is_ct[:, None]
        has_ct = np.any(ct_ok, axis=-1)
    else:
        suppress_cb = np.zeros((b_sz, k_max), dtype=bool)
        ct_ok = np.zeros((b_sz, k_max), dtype=bool)
        has_ct = np.zeros((b_sz,), dtype=bool)

    act_ok = valid & (~suppress_cb)
    is_dup, merged_lg = _twin_collapse_mask_and_logits_np(desc_bk, lc, lg, valid_mask=act_ok)
    eff_valid = act_ok & (~is_dup)

    if collapse_red5_dominated and b_sz > 0:
        skip_row = (
            _bf16_u16_to_f32(tok[:, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU_SUB30K]) > 0.5
            if (
                tok is not None
                and tok.ndim == 3
                and tok.shape[1] > TOK_MATCH_ROW
                and tok.shape[-1] > TOK_MATCH_COL_OORASU_SUB30K
            )
            else np.zeros((b_sz,), dtype=bool)
        )
        face = np.asarray(desc_bk[:, :, DESC_COL_PRIMARY_FACE], dtype=np.int32)
        red = np.asarray(desc_bk[:, :, DESC_COL_PRIMARY_RED], dtype=np.int32)
        is_f5 = (face == 4) | (face == 13) | (face == 22)
        cand_rows = np.flatnonzero((~skip_row) & np.any(eff_valid & is_f5 & (red == 1), axis=-1))
        if cand_rows.size > 0:
            if merged_lg is lg:
                merged_lg = lg.copy()
            for row in cand_rows.tolist():
                ev_r, k_r, f_r, r_r = eff_valid[row], kind[row], face[row], red[row]
                for grp_m in (
                    (k_r == KIND_DISCARD) | (k_r == KIND_TSUMOGIRI),
                    k_r == KIND_RIICHI_DISCARD,
                ):
                    g_ok = ev_r & grp_m
                    if not bool(np.any(g_ok & (r_r == 1))):
                        continue
                    for f5 in (4, 13, 22):
                        f_ok = g_ok & (f_r == f5)
                        ws = np.flatnonzero(f_ok & (r_r == 0))
                        rs = np.flatnonzero(f_ok & (r_r == 1))
                        if ws.size > 0 and rs.size > 0:
                            w = int(ws[int(np.argmax(merged_lg[row, ws]))])
                            for r_idx in rs.tolist():
                                eff_valid[row, r_idx] = False
                                merged_lg[row, w] = np.float32(
                                    np.logaddexp(
                                        float(merged_lg[row, w]), float(merged_lg[row, r_idx])
                                    )
                                )

    eff_logits = np.where(eff_valid, merged_lg, np.float32(-1.0e30))
    chosen_norm = np.argmax(eff_logits, axis=-1).astype(np.int32)
    if bool(np.any(has_ct)):
        chosen_ct = np.argmax(np.where(ct_ok, lg, np.float32(-1.0e30)), axis=-1).astype(np.int32)
        chosen = np.where(has_ct, chosen_ct, chosen_norm).astype(np.int32)
    else:
        chosen = chosen_norm
    eff_valid_cnt = np.sum(eff_valid, axis=-1).astype(np.int32)
    return eff_logits, chosen, has_ct, eff_valid_cnt


def _write_stage1_compressed_slice_np(
    *,
    w_raw: np.ndarray,
    wv_raw: np.ndarray,
    has_mass: np.ndarray,
    ctrl_all: np.ndarray,
    sl_faces: np.ndarray,
    k0: int,
    k1: int,
    g_idx: list[int],
    l_idx: list[int],
    idx1: np.ndarray,
    w1: np.ndarray,
    worlds: np.ndarray,
    wv: np.ndarray,
    weights: np.ndarray,
    ctrl_sel: np.ndarray | None = None,
    cv_sel_list: list[np.ndarray] | None = None,
    h_cands: Sequence[np.ndarray] | None = None,
    desc_hard: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Scatter Stage-1 compressed `(idx1, w1)` into `[k0:k0+k1]` and return `(ess_slot, ess_hid)`."""
    from hydra3_v8.balanced_compress import compute_compression_ess_stats

    l_arr = np.asarray(l_idx, dtype=np.intp)
    hm_sel = has_mass[l_arr]
    w_s1 = np.ascontiguousarray(w_raw[l_arr[:, None], idx1], dtype=np.uint8)
    wv_s1_raw = np.where(hm_sel[:, None], wv_raw[l_arr[:, None], idx1], np.uint8(0))
    wt_s1 = np.where(hm_sel[:, None], 0.5 * w1, 0.0)
    wv_s1 = np.ascontiguousarray((wv_s1_raw > 0) & (wt_s1 > 0.0), dtype=np.uint8)
    if not bool(np.all(hm_sel)):
        w_s1[~hm_sel] = 0
    g_arr = np.asarray(g_idx, dtype=np.intp)
    worlds[g_arr, k0 : k0 + k1] = w_s1
    wv[g_arr, k0 : k0 + k1] = wv_s1
    weights[g_arr, k0 : k0 + k1] = wt_s1
    _update_stage1_cv_slices_np(
        has_mass=has_mass,
        ctrl_all=ctrl_all,
        sl_faces=sl_faces,
        k0=k0,
        k1=k1,
        g_idx=g_idx,
        l_idx=l_idx,
        idx1=idx1,
        ctrl_sel=ctrl_sel,
        cv_sel_list=cv_sel_list,
        h_cands=h_cands,
        desc_hard=desc_hard,
    )
    return compute_compression_ess_stats(idx1, w1)


def unpack_encoded_b39(enc: Any, b_sz: int) -> Any:
    """Unpack 3-game tiled `enc_sb [n_sb, 128, W]` into `[b_sz, 39, W]`."""
    import jax.numpy as jnp

    if int(enc.shape[1]) == 39:
        return enc
    n_use = (b_sz + 2) // 3
    e = enc[:n_use]
    out = jnp.stack([e[:, :39], e[:, 39:78], e[:, 78:117]], axis=1).reshape(n_use * 3, 39, -1)
    return out if n_use * 3 == b_sz else out[:b_sz]


@lru_cache(maxsize=64)
def _van_der_corput_phi2_np(k_o: int) -> np.ndarray:
    """Return base-2 Van der Corput radical inverse `phi_2(k)` in `[0, 1)` for `k = 0..k_o-1`."""
    n = max(1, int(k_o))
    if n == 1:
        phi = np.zeros((1,), dtype=np.float64)
        phi.setflags(write=False)
        return phi
    bits = (n - 1).bit_length()
    idx = np.arange(n, dtype=np.uint64)
    rev = np.zeros((n,), dtype=np.uint64)
    for b in range(bits):
        rev = (rev << np.uint64(1)) | ((idx >> np.uint64(b)) & np.uint64(1))
    phi = rev.astype(np.float64) / float(1 << bits)
    phi.setflags(write=False)
    return phi


def infonce_systematic_resample_np(
    worlds_4x37: np.ndarray,
    world_valid: np.ndarray,
    scores: np.ndarray,
    k_out: int,
    temp: float,
    seed: int,
    sort_keys: np.ndarray | None = None,
    *,
    resample_meta_out: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic Randomly Shifted Van der Corput resampling `[G, K_prop, *D] -> [G, k_out, *D]`.

    Draws `u_full ~ Uniform[0, 1)` per root and evaluates `u[g, k] = (u_full[g] + phi_2(k)) % 1.0`
    so every individual sample is exact `Uniform[0, 1)` (`E[count_i] = k_out * p_i`) and every
    dyadic prefix `[0:2^m)` (`K/4`, `K/2`, `K`) is an exact uniformly stratified sample on `[0, 1)`.
    Preserves arbitrary payload trailing shape `*D` (e.g. `(4, 37)` worlds or `(3, 4)` physics)
    and dtype (`uint8`, `uint32`, `float32`, ...).
    When `sort_keys [G, K_prop]` is provided, valid proposal worlds are stably sorted by `sort_keys`
    prior to CDF inversion (Gerber & Chopin SQMC).
    """
    w_in = np.asarray(worlds_4x37)
    if w_in.ndim < 2:
        raise ValueError(f"worlds_4x37 must have ndim >= 2, got shape {w_in.shape}")
    wv_in = np.asarray(world_valid, dtype=np.uint8)
    sc_in = np.asarray(scores, dtype=np.float64)
    keys_in = (
        None
        if sort_keys is None
        else np.nan_to_num(
            np.asarray(sort_keys, dtype=np.float64), nan=0.0, posinf=1.0e9, neginf=-1.0e9
        )
    )
    g_sz, k_prop, k_o = int(w_in.shape[0]), int(w_in.shape[1]), max(1, int(k_out))
    w_out = np.zeros((g_sz, k_o, *w_in.shape[2:]), dtype=w_in.dtype)
    wv_out = np.zeros((g_sz, k_o), dtype=np.uint8)
    if g_sz == 0 or k_prop <= 0:
        if resample_meta_out is not None:
            resample_meta_out.clear()
            resample_meta_out["chosen_idx"] = np.zeros((g_sz, k_o), dtype=np.int32)
            resample_meta_out["p_norm"] = np.zeros((g_sz, max(k_prop, 0)), dtype=np.float64)
            resample_meta_out["has_valid"] = np.zeros((g_sz,), dtype=bool)
        return w_out, wv_out, np.zeros((g_sz,), dtype=np.float32)

    valid = (wv_in > 0) & np.isfinite(sc_in)
    n_v = np.sum(valid, axis=-1)
    scaled = np.where(valid, sc_in / max(float(temp), 1.0e-6), -1.0e30)
    mx = np.max(scaled, axis=-1, keepdims=True)
    ex = np.where(valid, np.exp(np.maximum(scaled - mx, -80.0)), 0.0)
    se = np.sum(ex, axis=-1, keepdims=True)
    pv = np.where(valid & (se > 1.0e-30), ex / np.maximum(se, 1.0e-30), 0.0)
    sum_p2 = np.maximum(np.sum(pv * pv, axis=-1), 1.0e-30)
    ess_f = np.where(n_v > 0, (1.0 / sum_p2) / np.maximum(n_v, 1), 0.0).astype(np.float32)

    with np.errstate(over="ignore"):
        g_idx = np.arange(1, g_sz + 1, dtype=np.uint64)
        z = np.uint64(int(seed) & ((1 << 64) - 1)) + g_idx * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
        u_full = (z >> np.uint64(11)).astype(np.float64) / float(1 << 53)

    phi2 = _van_der_corput_phi2_np(k_o)
    has_valid = n_v > 0
    p_sum = np.sum(pv, axis=-1, keepdims=True)
    p_eff = np.where(
        has_valid[:, None] & (p_sum <= 1.0e-30),
        np.where(valid, 1.0 / np.maximum(n_v[:, None], 1), 0.0),
        pv,
    )
    if keys_in is not None:
        sk = np.where(valid, keys_in, np.inf)
        order: np.ndarray | None = np.argsort(sk, axis=-1, kind="stable")
        p_ord = np.take_along_axis(p_eff, order, axis=-1)
    elif not bool(np.all(valid)):
        order = np.argsort(~valid, axis=-1, kind="stable")
        p_ord = np.take_along_axis(p_eff, order, axis=-1)
    else:
        order = None
        p_ord = p_eff

    cdf = np.minimum(np.cumsum(p_ord, axis=-1), 1.0)
    pos = np.arange(k_prop, dtype=np.intp)[None, :]
    last_v = np.maximum(n_v - 1, 0)[:, None]
    cdf = np.where(pos >= last_v, 1.0, cdf)
    u_all = np.mod(u_full[:, None] + phi2[None, :], 1.0)
    row_off = (np.arange(g_sz, dtype=np.float64) * 2.0)[:, None]
    sel = np.searchsorted(
        (cdf + row_off).ravel(),
        (u_all + row_off).ravel(),
        side="right",
    ).reshape(g_sz, k_o) - (np.arange(g_sz, dtype=np.intp)[:, None] * k_prop)
    np.clip(sel, 0, last_v, out=sel)
    chosen = sel if order is None else np.take_along_axis(order, sel, axis=-1)
    w_out = w_in[np.arange(g_sz, dtype=np.intp)[:, None], chosen]
    wv_out = np.broadcast_to(has_valid[:, None].astype(np.uint8), (g_sz, k_o)).copy()
    if not bool(np.all(has_valid)):
        empty_g = np.flatnonzero(~has_valid)
        w_out[empty_g] = 0
        m_fb = min(k_o, k_prop)
        w_out[empty_g, :m_fb] = w_in[empty_g, :m_fb]
    if resample_meta_out is not None:
        resample_meta_out.clear()
        resample_meta_out["chosen_idx"] = np.ascontiguousarray(chosen, dtype=np.int32)
        resample_meta_out["p_norm"] = np.ascontiguousarray(p_eff, dtype=np.float64)
        resample_meta_out["has_valid"] = np.ascontiguousarray(has_valid, dtype=bool)
    return w_out, wv_out, ess_f


def _get_gather_enc_jit() -> Callable[[Any, Any], Any]:
    """Return cached tiny 1-op static-shape TPU gather JIT `e_full[h_idx]`."""
    import jax

    jit_fn = getattr(jax, "jit", None)
    if jit_fn is None:
        return lambda enc, idx: enc[idx]
    key = id(jit_fn)
    fn = _GATHER_ENC_JIT_CACHE.get(key)
    if fn is None:
        fn = jit_fn(lambda enc, idx: enc[idx])
        _GATHER_ENC_JIT_CACHE[key] = fn
    return fn


def make_infonce_score_jit(ic_cfg: Any, *, use_physics: bool) -> Callable[..., Any]:
    """Compile static-bucket InfoNCE rescorer JIT over pre-gathered `[b_ic, 39, W]` encodings."""
    import jax
    from hydra3_tpu.infonce_rescorer import score_worlds

    if use_physics:
        return jax.jit(lambda p, e, w, ph: score_worlds(p, ic_cfg, e, w, ph, dropout_rate=0.0))
    return jax.jit(lambda p, e, w: score_worlds(p, ic_cfg, e, w, dropout_rate=0.0))


def make_infonce_score_indexed_jit(
    ic_cfg: Any,
    *,
    use_physics: bool,
    score_jit: Callable[..., Any] | None = None,
) -> Callable[..., Any]:
    """Compose tiny 1-op `_gather_enc_jit(e_full, h_idx)` + 6-bucket `score_jit`.

    Decoupling the gather from the full InfoNCE Transformer cuts heavy XLA compilations from
    the `(hero_buckets x INFONCE_G_BUCKETS)` Cartesian product (38 compiles) down to
    `len(INFONCE_G_BUCKETS)` (6 compiles) with 100% bit-identical outputs.
    """
    s_jit = (
        make_infonce_score_jit(ic_cfg, use_physics=use_physics) if score_jit is None else score_jit
    )
    return _DecoupledInfoNCEIndexedFn(
        gather_jit=_get_gather_enc_jit(),
        score_jit=s_jit,
        use_physics=bool(use_physics),
    )


def _gather_encoded_static(enc_dev: Any, h_idx_d: Any) -> Any:
    """Gather `[b_ic, 39, W]` rows from TPU `enc_dev` via a cached static-shape JIT."""
    return _get_gather_enc_jit()(enc_dev, h_idx_d)


def score_worlds_infonce_batched(
    infonce_score_fn: Callable[..., Any] | None,
    infonce_params: Any,
    enc_dev: Any,
    worlds_prop: np.ndarray,
    phys: np.ndarray | None,
    *,
    use_physics: bool,
    sharding: Any,
    enc_indices: np.ndarray | None = None,
    infonce_indexed_fn: Callable[..., Any] | None = None,
) -> np.ndarray:
    """Score `[G, K_prop, 4, 37]` proposal worlds via fixed static G-buckets on TPU.

    Eliminates all dynamic-shape eager TPU ops (`slice`/`gather`/`repeat`/`concatenate`):
    - When `infonce_indexed_fn` is provided, keeps `enc_dev [B_enc, 39, W]` untouched on TPU and
      gathers `enc_dev[h_idx_pad]` inside ONE static-bucket XLA JIT.
    - When `infonce_indexed_fn` is None and `enc_dev` is a CPU `np.ndarray`, gathers/pads to
      static `(b_ic, 39, W)` on CPU before one `device_put`.
    - When `infonce_indexed_fn` is None and `enc_dev` is already on device, uses exact match or
      a cached static-shape gather JIT (never calling `jnp.repeat` or `jnp.concatenate`).
    """
    import jax

    g_tot, k_p = int(worlds_prop.shape[0]), int(worlds_prop.shape[1])
    scores = np.zeros((g_tot, k_p), dtype=np.float32)
    if g_tot == 0:
        return scores
    idx_arr: np.ndarray | None = None
    if enc_indices is not None:
        idx_arr = np.asarray(enc_indices, dtype=np.int32).reshape(-1)
        if int(idx_arr.shape[0]) != g_tot:
            raise ValueError(f"enc_indices length {int(idx_arr.shape[0])} != G={g_tot}")
    if infonce_indexed_fn is None and infonce_score_fn is None:
        raise ValueError("Either infonce_score_fn or infonce_indexed_fn must be provided")

    enc_is_np = isinstance(enc_dev, np.ndarray)
    enc_in = (
        jax.device_put(enc_dev, sharding)
        if (infonce_indexed_fn is not None and enc_is_np and sharding is not None)
        else enc_dev
    )

    for off in range(0, g_tot, INFONCE_G_BUCKETS[-1]):
        end = min(g_tot, off + INFONCE_G_BUCKETS[-1])
        m_n, b_ic = end - off, pick_bucket(end - off, INFONCE_G_BUCKETS)
        if m_n == b_ic:
            w_pad = np.ascontiguousarray(worlds_prop[off:end], dtype=np.uint8)
        else:
            w_pad = np.empty((b_ic, *worlds_prop.shape[1:]), dtype=np.uint8)
            w_pad[:m_n] = worlds_prop[off:end]
            w_pad[m_n:] = worlds_prop[off : off + 1]
        p_pad: np.ndarray | None = None
        if use_physics:
            assert phys is not None
            p_pad = np.zeros((b_ic, k_p, 3, 4), dtype=np.uint32)
            p_pad[:m_n] = phys[off:end]

        if infonce_indexed_fn is not None:
            h_idx_pad = np.empty((b_ic,), dtype=np.int32)
            if idx_arr is not None:
                h_idx_pad[:m_n] = idx_arr[off:end]
                if m_n < b_ic:
                    h_idx_pad[m_n:] = idx_arr[off]
            else:
                h_idx_pad[:m_n] = np.arange(off, end, dtype=np.int32)
                if m_n < b_ic:
                    h_idx_pad[m_n:] = np.int32(off)
            if use_physics:
                assert p_pad is not None
                h_idx_d, w_d, p_d = jax.device_put((h_idx_pad, w_pad, p_pad), sharding)
                sc_d = infonce_indexed_fn(infonce_params, enc_in, h_idx_d, w_d, p_d)
            else:
                h_idx_d, w_d = jax.device_put((h_idx_pad, w_pad), sharding)
                sc_d = infonce_indexed_fn(infonce_params, enc_in, h_idx_d, w_d)
        else:
            assert infonce_score_fn is not None
            if enc_is_np:
                if idx_arr is not None:
                    h_idx_pad = np.empty((b_ic,), dtype=np.int32)
                    h_idx_pad[:m_n] = idx_arr[off:end]
                    if m_n < b_ic:
                        h_idx_pad[m_n:] = idx_arr[off]
                    e_cpu = np.ascontiguousarray(enc_dev[h_idx_pad])
                elif m_n == b_ic:
                    e_cpu = np.ascontiguousarray(enc_dev[off:end])
                else:
                    e_cpu = np.empty((b_ic, *enc_dev.shape[1:]), dtype=enc_dev.dtype)
                    e_cpu[:m_n] = enc_dev[off:end]
                    e_cpu[m_n:] = enc_dev[off : off + 1]
                if use_physics:
                    assert p_pad is not None
                    e_pad, w_d, p_d = jax.device_put((e_cpu, w_pad, p_pad), sharding)
                    sc_d = infonce_score_fn(infonce_params, e_pad, w_d, p_d)
                else:
                    e_pad, w_d = jax.device_put((e_cpu, w_pad), sharding)
                    sc_d = infonce_score_fn(infonce_params, e_pad, w_d)
            else:
                exact_match = (
                    idx_arr is None and off == 0 and m_n == b_ic and int(enc_dev.shape[0]) == b_ic
                )
                if exact_match:
                    e_pad = enc_dev
                    if use_physics:
                        assert p_pad is not None
                        w_d, p_d = jax.device_put((w_pad, p_pad), sharding)
                        sc_d = infonce_score_fn(infonce_params, e_pad, w_d, p_d)
                    else:
                        w_d = jax.device_put(w_pad, sharding)
                        sc_d = infonce_score_fn(infonce_params, e_pad, w_d)
                else:
                    h_idx_pad = np.empty((b_ic,), dtype=np.int32)
                    if idx_arr is not None:
                        h_idx_pad[:m_n] = idx_arr[off:end]
                        if m_n < b_ic:
                            h_idx_pad[m_n:] = idx_arr[off]
                    else:
                        h_idx_pad[:m_n] = np.arange(off, end, dtype=np.int32)
                        if m_n < b_ic:
                            h_idx_pad[m_n:] = np.int32(off)
                    if use_physics:
                        assert p_pad is not None
                        h_idx_d, w_d, p_d = jax.device_put((h_idx_pad, w_pad, p_pad), sharding)
                        e_pad = _gather_encoded_static(enc_dev, h_idx_d)
                        sc_d = infonce_score_fn(infonce_params, e_pad, w_d, p_d)
                    else:
                        h_idx_d, w_d = jax.device_put((h_idx_pad, w_pad), sharding)
                        e_pad = _gather_encoded_static(enc_dev, h_idx_d)
                        sc_d = infonce_score_fn(infonce_params, e_pad, w_d)
        prefetch_d2h(sc_d)
        scores[off:end] = np.asarray(jax.device_get(sc_d), dtype=np.float32)[:m_n]
    return scores
