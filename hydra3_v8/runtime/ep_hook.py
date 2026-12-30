"""ep_hook runtime helpers."""

from __future__ import annotations

import importlib
import math
import os
import sys
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, overload

import numpy as np

from hydra3_v8.joint_dfa_proposal import (
    load_lpl_calibration_cached,
    resolve_proposal_mode,
    sample_defensive_mis_worlds,
    sample_joint_dfa_lpl_worlds,
)
from hydra3_v8.runtime.b1_sinkhorn import (
    compute_b2_tenpai_probs_np,
    resolve_infonce_score_offset_mode,
)
from hydra3_v8.runtime.model_loader import ensure_tpu_import_path
from hydra3_v8.runtime.safe_bayes import extract_genbutsu_np
from hydra3_v8.runtime.shortlist_gate import (
    _softmax_valid_p_norm_np,
    _tile_mask_to_shortlist_faces_np,
)

_CPP_BEP_IMPORT_LOCK = threading.Lock()
_CPP_BEP_TRIED_IMPORT: bool = False
_CPP_BEP_MISSING: object = object()


def _mext_has_fused_rank_cube(mext: Any) -> bool:
    """Return True iff `mext` exposes Wave-148F fused C++ Stage-0 Rank-Cube and C++ is enabled."""
    return (
        os.environ.get("HYDRA3_DISABLE_CPP_RANK_CUBE", "0") != "1"
        and mext is not None
        and callable(getattr(mext, "rank_cube_action_diff_stage0_batch", None))
    )


def _mext_has_fused_rank_cube_stage2(mext: Any) -> bool:
    """Return True iff `mext` exposes Wave-148F fused C++ Stage-2 Rank-Cube and C++ is enabled."""
    return (
        os.environ.get("HYDRA3_DISABLE_CPP_RANK_CUBE", "0") != "1"
        and mext is not None
        and callable(getattr(mext, "rank_cube_recompress_stage2_batch", None))
    )


def _record_cube_ess_telemetry(
    telemetry: Any,
    ess_slot0: np.ndarray,
    ess_hid0: np.ndarray,
) -> None:
    """Accumulate Stage-0 rollout-slot and hidden-world ESS telemetry when supported."""
    if telemetry is None or not hasattr(telemetry, "cube_ess_roots"):
        return
    ok_g = ess_slot0 > 0.0
    n_ok = int(np.sum(ok_g))
    if n_ok > 0:
        telemetry.cube_ess_slot_sum += float(np.sum(ess_slot0[ok_g]))
        telemetry.cube_ess_hidden_sum += float(np.sum(ess_hid0[ok_g]))
        telemetry.cube_ess_roots += n_ok


def _get_cpp_bernoulli_ep_batch() -> Callable[..., dict[str, np.ndarray]] | None:
    """Return `_mahcu_tpu_ext.bernoulli_ep_batch` when available, else None."""
    global _CPP_BEP_TRIED_IMPORT
    mod = sys.modules.get("_mahcu_tpu_ext", _CPP_BEP_MISSING)
    if mod is None:
        return None
    if mod is not _CPP_BEP_MISSING:
        fn = getattr(mod, "bernoulli_ep_batch", None)
        if callable(fn):
            return fn
    elif _CPP_BEP_TRIED_IMPORT:
        return None
    with _CPP_BEP_IMPORT_LOCK:
        mod = sys.modules.get("_mahcu_tpu_ext", _CPP_BEP_MISSING)
        if mod is _CPP_BEP_MISSING:
            if _CPP_BEP_TRIED_IMPORT:
                return None
            ensure_tpu_import_path()
            repo_root = Path(__file__).resolve().parents[2]
            for cand in (
                repo_root / "build" / "hydra3-tpu",
                repo_root / "hydra3_tpu" / "cpp" / "build",
            ):
                if cand.is_dir() and str(cand) not in sys.path:
                    sys.path.append(str(cand))
            try:
                mod = importlib.import_module("_mahcu_tpu_ext")
            except ImportError:
                _CPP_BEP_TRIED_IMPORT = True
                return None
        if mod is None:
            return None
        fn = getattr(mod, "bernoulli_ep_batch", None)
        return fn if callable(fn) else None


@overload
def apply_bernoulli_ep_np(
    lw_in: np.ndarray,
    wv: np.ndarray,
    phys_u32: np.ndarray | None,
    b2_danger_h: np.ndarray | None,
    shortlist_tile_faces: np.ndarray | None,
    *,
    tau: float,
    eta_ess: float = 0.70,
    temp: float = 1.0,
    telemetry: Any | None = None,
    phys_true_u32: None = None,
    include_tenpai: bool = False,
    b2_tenpai_h: np.ndarray | None = None,
    b2_logit_bias: float = 0.0,
    b2_is_nwm: bool = False,
    force_python: bool = False,
) -> np.ndarray: ...


@overload
def apply_bernoulli_ep_np(
    lw_in: np.ndarray,
    wv: np.ndarray,
    phys_u32: np.ndarray | None,
    b2_danger_h: np.ndarray | None,
    shortlist_tile_faces: np.ndarray | None,
    *,
    tau: float,
    eta_ess: float = 0.70,
    temp: float = 1.0,
    telemetry: Any | None = None,
    phys_true_u32: np.ndarray,
    include_tenpai: bool = False,
    b2_tenpai_h: np.ndarray | None = None,
    b2_logit_bias: float = 0.0,
    b2_is_nwm: bool = False,
    force_python: bool = False,
) -> tuple[np.ndarray, np.ndarray]: ...


def apply_bernoulli_ep_np(
    lw_in: np.ndarray,
    wv: np.ndarray,
    phys_u32: np.ndarray | None,
    b2_danger_h: np.ndarray | None,
    shortlist_tile_faces: np.ndarray | None,
    *,
    tau: float,
    eta_ess: float = 0.70,
    temp: float = 1.0,
    telemetry: Any | None = None,
    phys_true_u32: np.ndarray | None = None,
    include_tenpai: bool = False,
    b2_tenpai_h: np.ndarray | None = None,
    b2_logit_bias: float = 0.0,
    b2_is_nwm: bool = False,
    force_python: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Apply opt-in per-root 4-D / 7-D Bernoulli-Deviance Trust-Region EP log-weight tilting.

    Returns `lw_in` unmodified (zero-copy no-op) whenever `tau <= 0.0` (or
    `(lw_in, zeros(G))` when `phys_true_u32` is provided). When `include_tenpai=False`
    (default), matches 4-D Ron-only Bernoulli-EP bit-for-bit; when `include_tenpai=True`,
    appends up to 3 non-Riichi opponent structural-tenpai Bernoulli constraints calibrated
    from `b2_tenpai_h` (`[G, 3]` or `[G, 3, 34]` `b2_wait_probs`). Uses C++23 AVX-512
    `_mahcu_tpu_ext.bernoulli_ep_batch` automatically when available (and `m_max <= 8` and
    `not force_python`), falling back seamlessly to `bernoulli_deviance_trust_region_ep`.
    """
    tau_f = float(tau)
    if (not math.isfinite(tau_f)) or tau_f < 0.0:
        raise ValueError(f"bernoulli_ep_tau must be finite and >= 0.0, got {tau!r}")
    if tau_f <= 0.0:
        if phys_true_u32 is not None:
            return lw_in, np.zeros((int(lw_in.shape[0]),), dtype=np.float64)
        return lw_in
    eta_f = float(eta_ess)
    if math.isnan(eta_f) or eta_f < 0.0:
        raise ValueError(f"bernoulli_ep_eta must be >= 0.0 or +inf, got {eta_ess!r}")
    if b2_danger_h is None:
        raise ValueError(
            "bernoulli_ep_tau > 0.0 requires calibrated b2_danger_probs; "
            "refusing to substitute b2_wait_probs."
        )
    if phys_u32 is None:
        raise ValueError("phys_u32 is required when bernoulli_ep_tau > 0.0")

    lw_f64 = np.asarray(lw_in, dtype=np.float64)
    wv_u8 = np.asarray(wv, dtype=np.uint8)
    if lw_f64.ndim != 2 or wv_u8.shape != lw_f64.shape:
        raise ValueError(f"Shape mismatch: lw_in={lw_f64.shape}, wv={wv_u8.shape}")
    g_sz, k_sz = int(lw_f64.shape[0]), int(lw_f64.shape[1])

    phys_arr = np.asarray(phys_u32, dtype=np.uint32)
    if phys_arr.shape != (g_sz, k_sz, 3, 4):
        raise ValueError(f"Expected phys_u32 shape {(g_sz, k_sz, 3, 4)}, got {phys_arr.shape}")

    b2_arr = np.asarray(b2_danger_h, dtype=np.float64)
    if b2_arr.ndim == 3:
        if b2_arr.shape != (g_sz, 3, 34):
            raise ValueError(f"Expected b2_danger_h shape {(g_sz, 3, 34)}, got {b2_arr.shape}")
        b2_any = 1.0 - np.prod(1.0 - np.clip(b2_arr, 0.0, 1.0), axis=1)
    elif b2_arr.ndim == 2:
        if b2_arr.shape != (g_sz, 34):
            raise ValueError(f"Expected b2_danger_h shape {(g_sz, 34)}, got {b2_arr.shape}")
        b2_any = np.clip(b2_arr, 0.0, 1.0)
    else:
        raise ValueError(f"Expected b2_danger_h ndim 2 or 3, got shape={b2_arr.shape}")

    inc_ten = bool(include_tenpai)
    b2_ten: np.ndarray | None = None
    if inc_ten:
        if b2_tenpai_h is None:
            raise ValueError(
                "bernoulli_ep_include_tenpai=True requires calibrated b2_tenpai_h (b2_h)."
            )
        b2_ten = compute_b2_tenpai_probs_np(
            b2_tenpai_h, b2_logit_bias=b2_logit_bias, b2_is_nwm=b2_is_nwm
        )
        if int(b2_ten.shape[0]) != g_sz:
            raise ValueError(f"Expected b2_tenpai_h leading dim {g_sz}, got {b2_ten.shape}")

    lr_true_any: np.ndarray | None = None
    ten_true_bool: np.ndarray | None = None
    if phys_true_u32 is not None:
        pt_raw = np.asarray(phys_true_u32, dtype=np.uint32)
        pt = pt_raw[:, 0] if (pt_raw.ndim == 4 and pt_raw.shape[1] == 1) else pt_raw
        if pt.shape != (g_sz, 3, 4):
            raise ValueError(f"Expected phys_true_u32 shape {(g_sz, 3, 4)}, got {pt_raw.shape}")
        pt_w1 = pt[..., 1].astype(np.uint64)
        pt_w2 = pt[..., 2]
        pt_hi = ((pt_w2 >> np.uint32(2)) & np.uint32(3)).astype(np.uint64)
        pt_lr3 = pt_w1 | (pt_hi << np.uint64(32))
        lr_true_any = pt_lr3[..., 0] | pt_lr3[..., 1] | pt_lr3[..., 2]
        if inc_ten:
            ten_true_bool = ((pt_w2 >> np.uint32(4)) & np.uint32(1)) != 0

    sl_faces = (
        np.full((g_sz, 0), -1, dtype=np.int32)
        if shortlist_tile_faces is None
        else np.asarray(shortlist_tile_faces, dtype=np.int32)
    )
    if sl_faces.ndim != 2 or int(sl_faces.shape[0]) != g_sz:
        raise ValueError(f"Expected shortlist_tile_faces shape ({g_sz}, M), got {sl_faces.shape}")

    true_tilt = np.zeros((g_sz,), dtype=np.float64)
    if g_sz == 0 or k_sz == 0:
        lw_empty = np.empty((g_sz, k_sz), dtype=np.float64)
        return (lw_empty, true_tilt) if phys_true_u32 is not None else lw_empty

    p_prior, has_mass, valid = _softmax_valid_p_norm_np(wv_u8, lw_f64, temp)
    inv_temp = 1.0 / max(float(temp), 1.0e-6)
    with np.errstate(invalid="ignore", over="ignore"):
        lw_out = np.where(valid, lw_f64 * inv_temp, -np.inf)

    if (not inc_ten) and int(sl_faces.shape[1]) == 0:
        return (lw_out, true_tilt) if phys_true_u32 is not None else lw_out

    w1 = phys_arr[..., 1].astype(np.uint64)
    w2 = phys_arr[..., 2]
    lr_hi = ((w2 >> np.uint32(2)) & np.uint32(3)).astype(np.uint64)
    lr_3 = w1 | (lr_hi << np.uint64(32))
    lr_any_u64 = lr_3[..., 0] | lr_3[..., 1] | lr_3[..., 2]
    ten_bool: np.ndarray | None = ((w2 >> np.uint32(4)) & np.uint32(1)) != 0 if inc_ten else None
    rii_bool: np.ndarray | None = ((w2 >> np.uint32(7)) & np.uint32(1)) != 0 if inc_ten else None

    opp_rii_list: list[list[bool]] | None = None
    b2_ten_list: list[list[float]] | None = None
    if inc_ten:
        assert rii_bool is not None and b2_ten is not None
        opp_rii_list = np.any(rii_bool & valid[:, :, None], axis=1).tolist()
        b2_ten_list = b2_ten.tolist()

    sl_list = sl_faces.tolist()
    has_mass_list = has_mass.tolist()
    act_roots: list[int] = []
    act_faces: list[list[int]] = []
    act_ten_opps: list[list[int]] = []
    m_max = 0
    for g in range(g_sz):
        if not has_mass_list[g]:
            continue
        uniq_faces = list(dict.fromkeys(x for x in sl_list[g] if 0 <= x < 34))
        ten_opps: list[int] = []
        if inc_ten:
            assert b2_ten_list is not None and opp_rii_list is not None
            rii_g = opp_rii_list[g]
            bt_g = b2_ten_list[g]
            ten_opps = [
                o for o in range(3) if (not rii_g[o]) and (1.0e-4 < bt_g[o] < (1.0 - 1.0e-4))
            ]
        m_g = len(uniq_faces) + len(ten_opps)
        if m_g == 0:
            continue
        act_roots.append(g)
        act_faces.append(uniq_faces)
        act_ten_opps.append(ten_opps)
        m_max = max(m_max, m_g)

    if not act_roots:
        return (lw_out, true_tilt) if phys_true_u32 is not None else lw_out

    has_tel = telemetry is not None and hasattr(telemetry, "bernoulli_ep_roots")
    cpp_bep_fn = None if (force_python or m_max > 8) else _get_cpp_bernoulli_ep_batch()
    if cpp_bep_fn is not None:
        g_act = len(act_roots)
        act_idx = np.asarray(act_roots, dtype=np.intp)
        p_prior_act = np.ascontiguousarray(p_prior[act_idx], dtype=np.float64)
        q_target = np.zeros((g_act, m_max), dtype=np.float64)
        m_per_root = np.empty((g_act,), dtype=np.int32)
        ron_bits = np.zeros((g_act, m_max), dtype=np.uint64)

        ron_i: list[int] = []
        ron_g: list[int] = []
        ron_c: list[int] = []
        ron_f: list[int] = []
        ten_i: list[int] = []
        ten_g: list[int] = []
        ten_c: list[int] = []
        ten_o: list[int] = []
        for idx, (g, f_list, t_list) in enumerate(zip(act_roots, act_faces, act_ten_opps)):
            nf = len(f_list)
            m_per_root[idx] = nf + len(t_list)
            for c, f in enumerate(f_list):
                ron_bits[idx, c] = np.uint64(1) << np.uint64(f)
                ron_i.append(idx)
                ron_g.append(g)
                ron_c.append(c)
                ron_f.append(f)
            for j, o in enumerate(t_list):
                ten_i.append(idx)
                ten_g.append(g)
                ten_c.append(nf + j)
                ten_o.append(o)

        phi_true_act: np.ndarray | None = None
        if ron_i:
            phi_u8 = ((lr_any_u64[act_idx, None, :] & ron_bits[:, :, None]) != np.uint64(0)).astype(
                np.uint8
            )
            q_target[np.asarray(ron_i, dtype=np.intp), np.asarray(ron_c, dtype=np.intp)] = b2_any[
                np.asarray(ron_g, dtype=np.intp), np.asarray(ron_f, dtype=np.intp)
            ]
            if lr_true_any is not None:
                phi_true_act = ((lr_true_any[act_idx, None] & ron_bits) != np.uint64(0)).astype(
                    np.float64
                )
        else:
            phi_u8 = np.zeros((g_act, m_max, k_sz), dtype=np.uint8)
            if lr_true_any is not None:
                phi_true_act = np.zeros((g_act, m_max), dtype=np.float64)

        if ten_i:
            assert ten_bool is not None and b2_ten is not None
            ti_arr = np.asarray(ten_i, dtype=np.intp)
            tg_arr = np.asarray(ten_g, dtype=np.intp)
            tc_arr = np.asarray(ten_c, dtype=np.intp)
            to_arr = np.asarray(ten_o, dtype=np.intp)
            phi_u8[ti_arr, tc_arr, :] = ten_bool[tg_arr, :, to_arr]
            q_target[ti_arr, tc_arr] = b2_ten[tg_arr, to_arr]
            if phi_true_act is not None:
                assert ten_true_bool is not None
                phi_true_act[ti_arr, tc_arr] = ten_true_bool[tg_arr, to_arr]

        if not bool(np.all(np.isfinite(q_target))):
            raise ValueError("m_dir contains non-finite values")

        res_cpp = cpp_bep_fn(
            p_prior_act,
            np.ascontiguousarray(phi_u8, dtype=np.uint8),
            q_target,
            m_per_root,
            tau_f,
            eta_f,
            40,
            1.0e-12,
            0,
        )
        delta_lw_b = res_cpp["delta_lw_f64"]
        v_act = valid[act_idx]
        with np.errstate(invalid="ignore"):
            lw_out[act_idx] = np.where(v_act, lw_out[act_idx] + delta_lw_b, -np.inf)
        if phi_true_act is not None:
            lam_eff_b = res_cpp["lam_eff_f64"]
            true_tilt[act_idx] = np.einsum("gm,gm->g", phi_true_act, lam_eff_b, dtype=np.float64)
        if has_tel:
            assert telemetry is not None
            telemetry.bernoulli_ep_roots += g_act
            telemetry.bernoulli_ep_kl_sum += float(np.sum(res_cpp["kl_div_f64"]))
            telemetry.bernoulli_ep_tr_hits += int(np.sum(res_cpp["tr_active_u8"] != 0))
            telemetry.bernoulli_ep_ess_ratio_sum += float(np.sum(res_cpp["ess_ratio_f64"]))
        return (lw_out, true_tilt) if phys_true_u32 is not None else lw_out

    from hydra3_v8.bernoulli_ep import bernoulli_deviance_trust_region_ep

    for g, uniq_faces, ten_opps in zip(act_roots, act_faces, act_ten_opps):
        vg = valid[g]
        bits_u: np.ndarray | None = None
        phi_ron: np.ndarray | None = None
        m_ron: np.ndarray | None = None
        if uniq_faces:
            bits_u = np.left_shift(np.uint64(1), np.asarray(uniq_faces, dtype=np.uint64))
            phi_ron = ((lr_any_u64[g, :, None] & bits_u[None, :]) != np.uint64(0)).astype(
                np.float64
            )
            m_ron = b2_any[g, uniq_faces]

        if ten_opps:
            assert ten_bool is not None and b2_ten is not None
            phi_ten = ten_bool[g][:, ten_opps].astype(np.float64)
            m_ten = b2_ten[g, ten_opps]
            if phi_ron is not None:
                assert m_ron is not None
                phi_g = np.concatenate((phi_ron, phi_ten), axis=1)
                m_dir_g = np.concatenate((m_ron, m_ten), axis=0)
            else:
                phi_g = phi_ten
                m_dir_g = m_ten
        else:
            assert phi_ron is not None and m_ron is not None
            phi_g = phi_ron
            m_dir_g = m_ron

        ep = bernoulli_deviance_trust_region_ep(
            p_prior[g], phi_g, m_dir_g, tau=tau_f, eta_ess=eta_f, max_iter=40, tol=1.0e-12
        )
        lw_out[g, vg] = lw_out[g, vg] + (phi_g[vg] @ ep.lam_eff)
        if lr_true_any is not None:
            if bits_u is not None and ten_opps:
                assert ten_true_bool is not None
                phi_t = np.concatenate(
                    (
                        ((lr_true_any[g] & bits_u) != np.uint64(0)).astype(np.float64),
                        ten_true_bool[g, ten_opps].astype(np.float64),
                    ),
                    axis=0,
                )
            elif bits_u is not None:
                phi_t = ((lr_true_any[g] & bits_u) != np.uint64(0)).astype(np.float64)
            else:
                assert ten_true_bool is not None
                phi_t = ten_true_bool[g, ten_opps].astype(np.float64)
            true_tilt[g] = float(phi_t @ ep.lam_eff)
        if has_tel:
            assert telemetry is not None
            telemetry.bernoulli_ep_roots += 1
            telemetry.bernoulli_ep_kl_sum += float(ep.kl_div)
            if ep.trust_region_active:
                telemetry.bernoulli_ep_tr_hits += 1
            telemetry.bernoulli_ep_ess_ratio_sum += float(ep.ess_ratio)

    return (lw_out, true_tilt) if phys_true_u32 is not None else lw_out


def sample_raw_proposal_worlds(
    *,
    cfg: Any,
    mext: Any,
    sp: Any,
    telemetry: Any,
    b2_logit_bias: float,
    sb_list: list[bytes],
    tok_h: np.ndarray,
    b1_h: np.ndarray | None,
    b2_h: np.ndarray | None,
    seed_u64: int,
    use_ic: bool,
    k_sample: int,
    cand_tile_mask: np.ndarray | None = None,
    shortlist_tile_faces: np.ndarray | None = None,
    root_actor_fn: Callable[..., dict[str, Any]] | None = None,
    b2_is_nwm: bool | None = None,
    infonce_meta: Mapping[str, str] | None = None,
    root_seeds_u64: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray | None]:
    """Sample raw proposal worlds `[G, k_sample, 4, 37]` for one cohort with exact `seed_u64`."""
    g_cnt = len(sb_list)
    prop_mode = resolve_proposal_mode(
        getattr(cfg, "proposal_mode", ""), bool(getattr(cfg, "constructive_tenpai", False))
    )
    b1_in = None if b1_h is None else np.ascontiguousarray(b1_h, dtype=np.float32)
    b2_in = None if b2_h is None else np.ascontiguousarray(b2_h, dtype=np.float32)
    eff_b2_is_nwm = (
        bool(getattr(root_actor_fn, "b2_is_nwm", False)) if b2_is_nwm is None else bool(b2_is_nwm)
    )
    ic_offset_mode = resolve_infonce_score_offset_mode(infonce_meta) if use_ic else ""
    seq_lw: np.ndarray | None = None
    if prop_mode == "defensive_mis":
        lpl = load_lpl_calibration_cached(str(getattr(cfg, "lpl_calib_json", "") or ""))
        sl_for_mis = shortlist_tile_faces
        if sl_for_mis is None and cand_tile_mask is not None:
            sl_for_mis = _tile_mask_to_shortlist_faces_np(cand_tile_mask, max_m=4)
        sw = sample_defensive_mis_worlds(
            mext,
            sp,
            sb_list,
            b1_in,
            b2_in,
            sl_for_mis,
            k_sample=k_sample,
            seed=seed_u64,
            genbutsu_3x34=extract_genbutsu_np(tok_h),
            b2_logit_bias=0.0 if eff_b2_is_nwm else b2_logit_bias,
            b2_is_nwm=eff_b2_is_nwm,
            lpl=lpl,
            use_a2_mixture=True,
            scarcity_delta=0.25,
            non_riichi_genbutsu=True,
            root_seeds_u64=root_seeds_u64,
        )
        telemetry.riichi_invalid_worlds += int(sw["raw_riichi_invalid"])
        if hasattr(telemetry, "mis_roots"):
            wv_mis = sw["world_valid"] > 0
            telemetry.mis_roots += g_cnt
            telemetry.mis_dead_ends += int(sw["dead_end_count"])
            telemetry.mis_in_e_count += int(np.sum(wv_mis & (sw["in_e_u8"] > 0)))
            telemetry.mis_in_v_count += int(np.sum(wv_mis & (sw["in_v_u8"] > 0)))
        lw_mis = np.asarray(sw["log_w_mis_f64"], dtype=np.float64)
        if use_ic and ic_offset_mode == "ratio_only":
            # Lean Theorem #111 legacy guard: `ratio_only` checkpoints absorbed `log_w_base`
            # into `sc_ic`, so subtract `log_w_base_f64` to avoid double-counting.
            lw_base = np.asarray(sw["log_w_base_f64"], dtype=np.float64)
            with np.errstate(invalid="ignore"):
                seq_lw = np.where(sw["world_valid"] > 0, lw_mis - lw_base, 0.0)
        else:
            seq_lw = lw_mis
    elif prop_mode == "joint_dfa_lpl":
        jdfa_mode = str(getattr(cfg, "joint_dfa_mode", "scarcity_imh")).strip().lower()
        lpl = load_lpl_calibration_cached(str(getattr(cfg, "lpl_calib_json", "") or ""))
        sw = sample_joint_dfa_lpl_worlds(
            mext,
            sp,
            sb_list,
            b1_in,
            b2_in,
            k_sample=k_sample,
            seed=seed_u64,
            genbutsu_3x34=extract_genbutsu_np(tok_h),
            b2_logit_bias=0.0 if eff_b2_is_nwm else b2_logit_bias,
            b2_is_nwm=eff_b2_is_nwm,
            lpl=lpl,
            mode=jdfa_mode,
        )
        telemetry.riichi_invalid_worlds += int(sw["raw_riichi_invalid"])
        if hasattr(telemetry, "joint_dfa_roots"):
            telemetry.joint_dfa_roots += g_cnt
            telemetry.joint_dfa_accept_rate_sum += float(np.sum(sw["accept_rate_f64"]))
            telemetry.joint_dfa_fallbacks += int(sw["fallback_count"])
            telemetry.joint_dfa_active_modes_total += int(sw["active_modes_total"])
        if jdfa_mode == "scarcity_seq" and not (use_ic and ic_offset_mode == "ratio_only"):
            seq_lw = np.asarray(sw["log_weight_f64"], dtype=np.float64)
    else:
        sw_kw: dict[str, Any] = {
            "K": k_sample,
            "seed": seed_u64,
            "defensive_temp": 1.35,
            "defensive_count": 0,
            "genbutsu_3x34": extract_genbutsu_np(tok_h),
            "b2_logit_bias": 0.0 if eff_b2_is_nwm else b2_logit_bias,
        }
        if prop_mode == "constructive":
            sw_kw["constructive_tenpai"] = True
        if eff_b2_is_nwm:
            sw_kw["b2_is_nwm"] = True
        sw = mext.sample_conserved_worlds_b1_b2_batch(sp, sb_list, b1_in, b2_in, **sw_kw)
        telemetry.riichi_invalid_worlds += int(sw.get("raw_riichi_invalid", 0))
    w_raw = np.ascontiguousarray(sw["worlds_4x37"], dtype=np.uint8)
    wv_raw = np.ascontiguousarray(sw["world_valid"], dtype=np.uint8)
    return sw, w_raw, wv_raw, seq_lw
