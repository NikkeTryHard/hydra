"""rank_cube_wire runtime helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from hydra3_v8.joint_dfa_proposal import derive_joint_root_seed_u64
from hydra3_v8.runtime.b1_sinkhorn import (
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    KIND_DISCARD,
    KIND_RIICHI_DISCARD,
    KIND_TSUMOGIRI,
)
from hydra3_v8.runtime.bucket_warmup import _update_stage1_cv_slices_np
from hydra3_v8.runtime.ep_hook import (
    _mext_has_fused_rank_cube,
    _mext_has_fused_rank_cube_stage2,
    _record_cube_ess_telemetry,
)
from hydra3_v8.runtime.infonce_score import _write_stage1_compressed_slice_np
from hydra3_v8.runtime.shortlist_gate import (
    _populate_residual_cv_ctx_np,
    _resolve_shortlist_faces_np,
    _softmax_valid_p_norm_np,
)

_DEFAULT_ARENA_PAYOFF_F64: np.ndarray = np.array((1.0, 0.6, 0.0, -1.2), dtype=np.float64)


def _phi_diff_from_ctrl_all_np(
    ctrl_all: np.ndarray,
    sl_faces: np.ndarray,
    has_non_discard: np.ndarray | None = None,
) -> np.ndarray:
    """Reconstruct action-diff features `phi_diff` lazily from `(ctrl_all, sl_faces, has_non_discard)`."""
    g_sz, k_sz, m_sz = int(ctrl_all.shape[0]), int(ctrl_all.shape[1]), int(ctrl_all.shape[2])
    if m_sz == 0:
        return np.zeros((g_sz, k_sz, 0), dtype=np.float64)
    need_zero: np.ndarray | None = None
    if has_non_discard is not None and g_sz > 0:
        mix_mask = np.asarray(has_non_discard, dtype=bool)
        if bool(np.any(mix_mask)):
            inc_valid = (sl_faces[:, 0] >= 0) & (sl_faces[:, 0] < 34)
            has_pad_other = (
                np.any((sl_faces[:, 1:] < 0) | (sl_faces[:, 1:] >= 34), axis=1)
                if m_sz > 1
                else np.zeros((g_sz,), dtype=bool)
            )
            nz = mix_mask & inc_valid & (~has_pad_other)
            if bool(np.any(nz)):
                need_zero = nz
    if m_sz == 1:
        if need_zero is None:
            return np.zeros((g_sz, k_sz, 0), dtype=np.float64)
        zero_diff = np.where(need_zero[:, None], -ctrl_all[:, :, 0], 0.0)[:, :, None]
        return np.ascontiguousarray(zero_diff, dtype=np.float64)
    phi_diff = ctrl_all[:, :, 1:] - ctrl_all[:, :, 0:1]
    if need_zero is not None:
        zero_diff = np.where(need_zero[:, None], -ctrl_all[:, :, 0], 0.0)[:, :, None]
        phi_diff = np.concatenate((phi_diff, zero_diff), axis=-1)
    return np.ascontiguousarray(phi_diff, dtype=np.float64)


def cube_compress_two_stage_packed_np(
    w_raw: np.ndarray,
    wv_raw: np.ndarray,
    lw_final: np.ndarray,
    phys_u32: np.ndarray,
    tok_h: np.ndarray,
    k_w: int,
    seed_u64: int,
    *,
    temp: float = 1.0,
    shortlist_tile_faces: np.ndarray | None = None,
    cand_tile_mask: np.ndarray | None = None,
    shortlist_has_non_discard: np.ndarray | Sequence[bool] | bool | None = None,
    rank_cap_mode: bool = False,
    use_action_diff_features: bool = False,
    payoff: Sequence[float] | np.ndarray | None = None,
    telemetry: Any = None,
    stage2_ctx_out: dict[str, Any] | None = None,
    residual_cv_ctx_out: dict[str, Any] | None = None,
    stage0_only: bool = False,
    root_uids: np.ndarray | None = None,
    mext: Any = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run two-stage `K_prop -> k0 + k1` moment-preserving compression and pack `[G, k_w]`."""
    g_cnt = int(w_raw.shape[0])
    k0 = int(k_w) // 2
    k1 = int(k_w) - k0
    sl_faces = _resolve_shortlist_faces_np(g_cnt, shortlist_tile_faces, cand_tile_mask)
    seed_cube = (int(seed_u64) ^ 0x43554245) & ((1 << 64) - 1)
    ruids_arr: np.ndarray | None = None
    if root_uids is not None:
        ruids_arr = np.ascontiguousarray(root_uids, dtype=np.uint64).reshape(-1)
        if int(ruids_arr.shape[0]) != g_cnt:
            raise ValueError(f"root_uids length {int(ruids_arr.shape[0])} != G={g_cnt}")

    if (
        use_action_diff_features
        and _mext_has_fused_rank_cube(mext)
        and phys_u32 is not None
        and tok_h is not None
    ):
        w_arr = np.asarray(w_raw)
        wv_arr = np.asarray(wv_raw)
        lw_arr = np.asarray(lw_final)
        phys_arr = np.asarray(phys_u32)
        tok_arr = np.asarray(tok_h)
        k_prop = int(w_arr.shape[1]) if w_arr.ndim == 4 else -1
        m_sl = int(sl_faces.shape[1]) if sl_faces.ndim == 2 else -1
        temp_f = float(temp)
        pay_f64 = (
            _DEFAULT_ARENA_PAYOFF_F64
            if payoff is None
            else np.ascontiguousarray(payoff, dtype=np.float64)
        )
        pay_ok = pay_f64.shape == (4,) and bool(np.all(np.isfinite(pay_f64)))
        hnd_u8: np.ndarray | None = None
        hnd_ok = True
        if shortlist_has_non_discard is not None:
            if isinstance(shortlist_has_non_discard, (bool, np.bool_)):
                if bool(shortlist_has_non_discard):
                    hnd_u8 = np.ones((g_cnt,), dtype=np.uint8)
            else:
                hnd_tmp = np.asarray(shortlist_has_non_discard, dtype=bool)
                hnd_ok = hnd_tmp.shape == (g_cnt,)
                if hnd_ok and bool(np.any(hnd_tmp)):
                    hnd_u8 = np.ascontiguousarray(hnd_tmp, dtype=np.uint8)
        d_max_est = (max(0, m_sl - 1) + (1 if hnd_u8 is not None else 0)) if m_sl > 0 else 0
        if (
            g_cnt > 0
            and 1 <= k_prop <= 256
            and 1 <= k0 <= 128
            and 1 <= k1 <= 128
            and m_sl >= 0
            and w_arr.ndim == 4
            and w_arr.shape == (g_cnt, k_prop, 4, 37)
            and wv_arr.shape == (g_cnt, k_prop)
            and lw_arr.shape == (g_cnt, k_prop)
            and phys_arr.ndim == 4
            and phys_arr.shape == (g_cnt, k_prop, 3, 4)
            and tok_arr.dtype == np.uint16
            and tok_arr.shape == (g_cnt, 39, 128)
            and sl_faces.shape == (g_cnt, m_sl)
            and math.isfinite(temp_f)
            and pay_ok
            and hnd_ok
            and d_max_est <= min(31, k0 - 1)
            and (bool(stage0_only) or d_max_est <= k1 - 1)
        ):
            w_raw_c = np.ascontiguousarray(w_arr, dtype=np.uint8)
            wv_raw_c = np.ascontiguousarray(wv_arr, dtype=np.uint8)
            lw_c = np.ascontiguousarray(lw_arr, dtype=np.float64)
            phys_c = np.ascontiguousarray(phys_arr, dtype=np.uint32)
            tok_c = np.ascontiguousarray(tok_arr, dtype=np.uint16)
            sl_faces_c = np.ascontiguousarray(sl_faces, dtype=np.int32)
            need_cv_cpp = residual_cv_ctx_out is not None
            cpp_out = mext.rank_cube_action_diff_stage0_batch(
                w_raw_c,
                wv_raw_c,
                lw_c,
                phys_c,
                tok_c,
                sl_faces_c,
                pay_f64,
                k0,
                k1,
                seed_cube,
                has_non_discard=hnd_u8,
                root_uids=ruids_arr,
                temp=temp_f,
                tol=1.0e-12,
                prefix_k=16,
                rank_cap_mode=bool(rank_cap_mode),
                stage0_only=bool(stage0_only),
                return_idx=need_cv_cpp,
                num_threads=0,
            )
            _record_cube_ess_telemetry(telemetry, cpp_out["ess_slot0"], cpp_out["ess_hid0"])
            p_norm_c = cpp_out["p_norm"]
            ctrl_all_c = cpp_out["ctrl_all"]
            ess_frac_f64 = cpp_out["ess_frac"]
            if stage2_ctx_out is not None or need_cv_cpp:
                has_mass_c = np.ascontiguousarray(ess_frac_f64 > 0.0, dtype=bool)
                if stage2_ctx_out is not None:
                    valid_raw_c = (wv_raw_c > 0) & np.isfinite(lw_c)
                    stage2_ctx_out.clear()
                    s2_cpp_payload: dict[str, Any] = {
                        "w_raw": w_raw_c,
                        "wv_raw": wv_raw_c,
                        "p_norm": p_norm_c,
                        "has_mass": has_mass_c,
                        "valid_mask": valid_raw_c,
                        "ctrl_all": ctrl_all_c,
                        "sl_faces": sl_faces_c,
                        "k0": k0,
                        "k1": k1,
                        "seed": (int(seed_u64) ^ 0x52414E4B32) & ((1 << 64) - 1),
                        "mext": mext,
                    }
                    if stage0_only:
                        s2_cpp_payload["stage1_deferred"] = True
                        s2_cpp_payload["seed_stage1"] = seed_cube
                        if hnd_u8 is not None:
                            s2_cpp_payload["has_non_discard"] = hnd_u8
                    if ruids_arr is not None:
                        s2_cpp_payload["root_uids"] = ruids_arr
                    stage2_ctx_out.update(s2_cpp_payload)
                if need_cv_cpp and residual_cv_ctx_out is not None:
                    _populate_residual_cv_ctx_np(
                        residual_cv_ctx_out,
                        p_norm_c,
                        has_mass_c,
                        ctrl_all_c,
                        cpp_out["idx"],
                        sl_faces_c,
                    )
            return (
                cpp_out["worlds"],
                cpp_out["wv"],
                cpp_out["weights"],
                np.ascontiguousarray(ess_frac_f64, dtype=np.float32),
            )

    from hydra3_v8.balanced_compress import (
        build_action_diff_compression_features_np,
        build_mahjong_compression_features_np,
        compress_worlds_two_stage_np,
        compute_per_action_settlement_control_np,
    )

    ctrl_all: np.ndarray | None = None
    if use_action_diff_features:
        phi, ctrl_all = build_action_diff_compression_features_np(
            phys_u32,
            tok_h,
            sl_faces,
            payoff=payoff,
            has_non_discard=shortlist_has_non_discard,
        )
    else:
        phi = build_mahjong_compression_features_np(
            w_raw,
            phys_u32,
            tok_h,
            sl_faces,
            max_features=min(31, max(0, min(k0, k1) - 1)),
        )
        if residual_cv_ctx_out is not None:
            ctrl_all = compute_per_action_settlement_control_np(
                phys_u32,
                tok_h,
                sl_faces,
                payoff=payoff,
            )
    cube_rs0: np.ndarray | None = None
    if ruids_arr is not None:
        cube_rs0 = np.array(
            [derive_joint_root_seed_u64(seed_cube, int(u)) for u in ruids_arr.tolist()],
            dtype=np.uint64,
        )
    res = compress_worlds_two_stage_np(
        w_raw,
        wv_raw,
        lw_final,
        phi,
        k_stage0=k0,
        k_stage1=k1,
        seed=seed_cube,
        temp=float(temp),
        box_split=True,
        rank_cap_mode=bool(rank_cap_mode),
        stage0_only=bool(stage0_only),
        root_seeds_u64=cube_rs0,
    )
    _record_cube_ess_telemetry(telemetry, res.ess_slot_stage0, res.ess_hidden_stage0)
    need_s2 = stage2_ctx_out is not None and use_action_diff_features and ctrl_all is not None
    need_cv = residual_cv_ctx_out is not None and ctrl_all is not None
    if need_s2 or need_cv:
        assert ctrl_all is not None
        p_norm, has_mass, valid_raw = _softmax_valid_p_norm_np(wv_raw, lw_final, temp)
        if need_s2 and stage2_ctx_out is not None:
            stage2_ctx_out.clear()
            s2_payload: dict[str, Any] = {
                "w_raw": w_raw,
                "wv_raw": wv_raw,
                "p_norm": p_norm,
                "has_mass": has_mass,
                "valid_mask": valid_raw,
                "ctrl_all": ctrl_all,
                "sl_faces": sl_faces,
                "k0": k0,
                "k1": k1,
                "seed": (int(seed_u64) ^ 0x52414E4B32) & ((1 << 64) - 1),
            }
            if stage0_only:
                s2_payload["stage1_deferred"] = True
                s2_payload["phi_stage1"] = phi
                s2_payload["seed_stage1"] = seed_cube
            if ruids_arr is not None:
                s2_payload["root_uids"] = ruids_arr
            if mext is not None:
                s2_payload["mext"] = mext
            stage2_ctx_out.update(s2_payload)
        if need_cv and residual_cv_ctx_out is not None:
            sel_idx = np.concatenate([res.idx_stage0, res.idx_stage1], axis=1)
            _populate_residual_cv_ctx_np(
                residual_cv_ctx_out, p_norm, has_mass, ctrl_all, sel_idx, sl_faces
            )
    w_out = np.ascontiguousarray(
        np.concatenate([res.worlds_stage0, res.worlds_stage1], axis=1), dtype=np.uint8
    )
    wt_out = np.ascontiguousarray(
        np.concatenate([0.5 * res.w_stage0, 0.5 * res.w_stage1], axis=1), dtype=np.float64
    )
    wv_cat = np.concatenate([res.wv_stage0, res.wv_stage1], axis=1)
    wv_out = np.ascontiguousarray((wv_cat > 0) & (wt_out > 0.0), dtype=np.uint8)
    return w_out, wv_out, wt_out, res.ess_frac


def recompress_rank_cube_stage2_survivors_np(
    stage2_ctx: Mapping[str, Any],
    worlds: np.ndarray,
    wv: np.ndarray,
    weights: np.ndarray,
    *,
    global_roots: Sequence[int] | None = None,
    local_roots: Sequence[int] | None = None,
    survivor_cols: np.ndarray | None = None,
    surv: Sequence[np.ndarray] | None = None,
    h_cands: Sequence[np.ndarray] | None = None,
    desc_hard: np.ndarray | None = None,
    ctrl_sel: np.ndarray | None = None,
    cv_sel_list: list[np.ndarray] | None = None,
    mext: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """On-the-fly Stage-2 survivor-pair rank<=2 Box-Cube compression (`max_w <= 1/31`, `ESS >= 31/32`).

    Overwrites `worlds[g, k0:k0+k1]`, `wv[g, k0:k0+k1]`, `weights[g, k0:k0+k1]`, and (when
    Theorem #115 residual CV is active) `ctrl_sel` / `cv_sel_list` in place using exact paired
    control difference `C_{s0} - C_{s1}` and returns `(ess_slot_s1, ess_hidden_s1)`.
    """
    if not stage2_ctx or "ctrl_all" not in stage2_ctx or "p_norm" not in stage2_ctx:
        z = np.zeros((0,), dtype=np.float64)
        return z, z.copy()
    w_raw: np.ndarray = stage2_ctx["w_raw"]
    wv_raw: np.ndarray = stage2_ctx["wv_raw"]
    p_norm: np.ndarray = stage2_ctx["p_norm"]
    has_mass: np.ndarray = stage2_ctx["has_mass"]
    valid_mask: np.ndarray = stage2_ctx["valid_mask"]
    ctrl_all: np.ndarray = stage2_ctx["ctrl_all"]
    sl_faces: np.ndarray = stage2_ctx["sl_faces"]
    k0, k1 = int(stage2_ctx["k0"]), int(stage2_ctx["k1"])
    seed_s2 = int(stage2_ctx["seed"])
    g_ctx, k_prop, m_sl = int(ctrl_all.shape[0]), int(ctrl_all.shape[1]), int(ctrl_all.shape[2])

    if global_roots is None and local_roots is None:
        g_idx = list(range(g_ctx))
        l_idx = list(range(g_ctx))
    else:
        assert global_roots is not None and local_roots is not None
        g_idx = [int(x) for x in global_roots]
        l_idx = [int(x) for x in local_roots]
        if len(g_idx) != len(l_idx):
            raise ValueError(f"global_roots ({len(g_idx)}) != local_roots ({len(l_idx)})")
    n_sel = len(g_idx)
    if n_sel == 0:
        z = np.zeros((0,), dtype=np.float64)
        return z, z.copy()

    if survivor_cols is not None:
        sc = np.asarray(survivor_cols, dtype=np.int32)
        if sc.shape != (n_sel, 2):
            raise ValueError(f"survivor_cols must have shape ({n_sel}, 2), got {sc.shape}")
        surv_cols_i32 = np.ascontiguousarray(sc, dtype=np.int32)
    else:
        if surv is None or h_cands is None or desc_hard is None:
            raise ValueError("Provide either survivor_cols or (surv, h_cands, desc_hard)")
        surv_cols_i32 = np.full((n_sel, 2), -1, dtype=np.int32)
        db = np.asarray(desc_hard, dtype=np.int32)
        for i, (gi, li) in enumerate(zip(g_idx, l_idx)):
            s_pair = surv[gi]
            if int(s_pair.size) < 2:
                continue
            row_faces = sl_faces[li].tolist()
            for pos_j, cpos in ((0, int(s_pair[0])), (1, int(s_pair[1]))):
                slot = int(h_cands[gi][cpos])
                kind = int(db[gi, slot, DESC_COL_KIND])
                face = int(db[gi, slot, DESC_COL_PRIMARY_FACE])
                if (
                    kind in (KIND_DISCARD, KIND_TSUMOGIRI, KIND_RIICHI_DISCARD)
                    and 0 <= face < 34
                    and face in row_faces
                ):
                    col = row_faces.index(face)
                    if 0 <= col < m_sl:
                        surv_cols_i32[i, pos_j] = col

    ruids_ctx = stage2_ctx.get("root_uids")
    eff_mext = mext if mext is not None else stage2_ctx.get("mext")
    if _mext_has_fused_rank_cube_stage2(eff_mext):
        g_all = int(worlds.shape[0]) if isinstance(worlds, np.ndarray) and worlds.ndim == 4 else -1
        tot_slots = k0 + k1
        inout_ok = (
            isinstance(worlds, np.ndarray)
            and worlds.dtype == np.uint8
            and worlds.flags["C_CONTIGUOUS"]
            and worlds.flags["WRITEABLE"]
            and worlds.shape == (g_all, tot_slots, 4, 37)
            and isinstance(wv, np.ndarray)
            and wv.dtype in (np.uint8, np.bool_)
            and wv.flags["C_CONTIGUOUS"]
            and wv.flags["WRITEABLE"]
            and wv.shape == (g_all, tot_slots)
            and isinstance(weights, np.ndarray)
            and weights.dtype == np.float64
            and weights.flags["C_CONTIGUOUS"]
            and weights.flags["WRITEABLE"]
            and weights.shape == (g_all, tot_slots)
        )
        g_bounds_ok = (
            inout_ok
            and all(0 <= gi < g_all for gi in g_idx)
            and all(0 <= li < g_ctx for li in l_idx)
        )
        g_unique = (
            (n_sel <= 1)
            or all(g_idx[i] < g_idx[i + 1] for i in range(n_sel - 1))
            or (len(set(g_idx)) == n_sel)
        )
        if (
            g_bounds_ok
            and g_unique
            and 1 <= k_prop <= 256
            and k0 >= 0
            and 2 <= k1 <= 128
            and m_sl >= 0
            and np.asarray(w_raw).shape == (g_ctx, k_prop, 4, 37)
            and np.asarray(wv_raw).shape == (g_ctx, k_prop)
            and np.asarray(p_norm).shape == (g_ctx, k_prop)
            and np.asarray(ctrl_all).shape == (g_ctx, k_prop, m_sl)
            and np.asarray(valid_mask).shape == (g_ctx, k_prop)
            and np.asarray(has_mass).shape == (g_ctx,)
        ):
            w_raw_c = np.ascontiguousarray(w_raw, dtype=np.uint8)
            wv_raw_c = (
                wv_raw
                if (
                    isinstance(wv_raw, np.ndarray)
                    and wv_raw.flags["C_CONTIGUOUS"]
                    and wv_raw.dtype in (np.uint8, np.bool_)
                )
                else np.ascontiguousarray(wv_raw, dtype=np.uint8)
            )
            p_norm_c = np.ascontiguousarray(p_norm, dtype=np.float64)
            ctrl_all_c = np.ascontiguousarray(ctrl_all, dtype=np.float64)
            g_roots_i32 = np.ascontiguousarray(g_idx, dtype=np.int32)
            l_roots_i32 = np.ascontiguousarray(l_idx, dtype=np.int32)
            hm_arr = np.asarray(has_mass, dtype=bool)
            if bool(np.all(hm_arr)):
                vm_c = (
                    valid_mask
                    if (
                        isinstance(valid_mask, np.ndarray)
                        and valid_mask.flags["C_CONTIGUOUS"]
                        and valid_mask.dtype in (np.uint8, np.bool_)
                    )
                    else np.ascontiguousarray(valid_mask, dtype=np.uint8)
                )
            else:
                vm_c = np.ascontiguousarray(
                    np.asarray(valid_mask, dtype=bool) & hm_arr[:, None], dtype=np.uint8
                )
            root_seeds_c = (
                np.array(
                    [derive_joint_root_seed_u64(seed_s2, int(ruids_ctx[li])) for li in l_idx],
                    dtype=np.uint64,
                )
                if ruids_ctx is not None
                else None
            )
            need_idx1 = ctrl_sel is not None or (
                cv_sel_list is not None and h_cands is not None and desc_hard is not None
            )
            s2_res = eff_mext.rank_cube_recompress_stage2_batch(
                w_raw_c,
                wv_raw_c,
                p_norm_c,
                ctrl_all_c,
                g_roots_i32,
                l_roots_i32,
                surv_cols_i32,
                worlds,
                wv,
                weights,
                k0,
                k1,
                root_seeds=root_seeds_c,
                seed=seed_s2,
                valid_mask=vm_c,
                tol=1.0e-12,
                return_idx1=need_idx1,
                num_threads=0,
            )
            if need_idx1:
                _update_stage1_cv_slices_np(
                    has_mass=hm_arr,
                    ctrl_all=ctrl_all_c,
                    sl_faces=sl_faces,
                    k0=k0,
                    k1=k1,
                    g_idx=g_idx,
                    l_idx=l_idx,
                    idx1=s2_res["idx1"],
                    ctrl_sel=ctrl_sel,
                    cv_sel_list=cv_sel_list,
                    h_cands=h_cands,
                    desc_hard=desc_hard,
                )
            return (
                np.ascontiguousarray(s2_res["ess_slot1"], dtype=np.float64),
                np.ascontiguousarray(s2_res["ess_hid1"], dtype=np.float64),
            )

    from hydra3_v8.balanced_compress import randomized_moment_compress_batch

    phi_pair = np.zeros((n_sel, k_prop, 1), dtype=np.float64)
    for i, li in enumerate(l_idx):
        c0, c1 = int(surv_cols_i32[i, 0]), int(surv_cols_i32[i, 1])
        if 0 <= c0 < m_sl:
            phi_pair[i, :, 0] += ctrl_all[li, :, c0]
        if 0 <= c1 < m_sl:
            phi_pair[i, :, 0] -= ctrl_all[li, :, c1]

    # Derive per-root Stage-2 seed solely from `(seed_s2, root_uid_or_local_idx)` (never
    # `len(l_idx)` or chunk offset) for 0-ULP parity across chunked per-root S1->S2 overlap.
    root_seeds_s2 = np.array(
        [
            derive_joint_root_seed_u64(
                seed_s2,
                int(ruids_ctx[li]) if ruids_ctx is not None else int(li),
            )
            for li in l_idx
        ],
        dtype=np.uint64,
    )
    l_arr = np.asarray(l_idx, dtype=np.intp)
    idx1, w1 = randomized_moment_compress_batch(
        p_norm[l_arr],
        phi_pair,
        k1,
        seed=seed_s2,
        valid_mask=valid_mask[l_arr],
        box_split=True,
        rank_cap_mode=True,
        root_seeds_u64=root_seeds_s2,
    )
    return _write_stage1_compressed_slice_np(
        w_raw=w_raw,
        wv_raw=wv_raw,
        has_mass=has_mass,
        ctrl_all=ctrl_all,
        sl_faces=sl_faces,
        k0=k0,
        k1=k1,
        g_idx=g_idx,
        l_idx=l_idx,
        idx1=idx1,
        w1=w1,
        worlds=worlds,
        wv=wv,
        weights=weights,
        ctrl_sel=ctrl_sel,
        cv_sel_list=cv_sel_list,
        h_cands=h_cands,
        desc_hard=desc_hard,
    )
