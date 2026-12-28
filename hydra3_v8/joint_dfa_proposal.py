"""Stage 7 (S7) L_PL-Calibrated Scarcity 3-Seat Joint DFA proposal wrapper.

Loads and validates L_PL natural-parameter calibrations (flat JSON or
`probe_joint_dfa_lpl.py` output schema), resolves backward-compatible proposal
and resampler mode flags, and dispatches `mext.sample_joint_dfa_worlds_batch`
with validated C-contiguous arrays.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

VALID_PROPOSAL_MODES: tuple[str, ...] = (
    "",
    "legacy",
    "constructive",
    "joint_dfa_lpl",
    "defensive_mis",
)
VALID_RESAMPLERS: tuple[str, ...] = ("", "vdc", "box_split_cube", "rank_cube")
VALID_JOINT_DFA_MODES: tuple[str, ...] = ("scarcity_imh", "scarcity_seq")

_ORPHANS_13: tuple[int, ...] = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)
_IS_ORPHAN_34: np.ndarray = np.isin(np.arange(34, dtype=np.int32), _ORPHANS_13)
_MASK64: int = (1 << 64) - 1


def derive_joint_root_seed_u64(base_seed: int, root_g: int) -> int:
    """Bit-exact Python twin of C++ `derive_joint_root_seed(base_seed, root_g)`."""
    mix = ((int(root_g) & _MASK64) * 0x9E3779B97F4A7C15 + 0xBF58476D1CE4E5B9) & _MASK64
    s = ((int(base_seed) & _MASK64) ^ mix) & _MASK64
    s = (s + 0x9E3779B97F4A7C15) & _MASK64
    z = ((s ^ (s >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return int((z ^ (z >> 31)) & _MASK64)


def _normalize_beta_34(raw: Any, *, name: str) -> np.ndarray | None:
    """Parse a 34-face vector or 2-group `{simples, orphans}` mapping into zero-mean float64[34]."""
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        s_val = raw.get("simples", raw.get("simple"))
        o_val = raw.get("orphans", raw.get("orphan"))
        if s_val is None or o_val is None:
            raise ValueError(f"{name} group dict must define simples/orphans, got {sorted(raw)}")
        arr = np.where(_IS_ORPHAN_34, float(o_val), float(s_val)).astype(np.float64)
    else:
        arr = np.asarray(raw, dtype=np.float64)
        if arr.shape == (2,):
            arr = np.where(_IS_ORPHAN_34, float(arr[1]), float(arr[0])).astype(np.float64)
        elif arr.shape != (34,):
            raise ValueError(f"{name} must have shape (34,) or (2,), got {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} contains non-finite values")
    return np.ascontiguousarray(arr - float(np.mean(arr)), dtype=np.float64)


@dataclass(frozen=True)
class LplCalibrationParams:
    """L_PL-calibrated natural parameters for the 3-seat Scarcity Joint DFA proposal."""

    alpha_bag: float = 0.9785
    alpha_tenpai: float = 0.4271
    beta_bag_34: np.ndarray | None = None
    beta_tenpai_34: np.ndarray | None = None
    source: str = "default_mortal2k_lpl"

    def __post_init__(self) -> None:
        ab, at = float(self.alpha_bag), float(self.alpha_tenpai)
        if (not math.isfinite(ab)) or (not math.isfinite(at)):
            raise ValueError(f"alpha_bag ({ab!r}) and alpha_tenpai ({at!r}) must be finite")
        object.__setattr__(self, "alpha_bag", ab)
        object.__setattr__(self, "alpha_tenpai", at)
        object.__setattr__(
            self, "beta_bag_34", _normalize_beta_34(self.beta_bag_34, name="beta_bag_34")
        )
        object.__setattr__(
            self, "beta_tenpai_34", _normalize_beta_34(self.beta_tenpai_34, name="beta_tenpai_34")
        )


def _extract_param_block(data: Mapping[str, Any], path_str: str) -> tuple[Mapping[str, Any], str]:
    """Locate the active L_PL parameter block across flat and `probe_joint_dfa_lpl` schemas."""
    fit_blk = data.get("fit")
    if isinstance(fit_blk, Mapping) and isinstance(fit_blk.get("params"), Mapping):
        params = fit_blk["params"]
        arm = str(fit_blk.get("best_calibrated") or "lpl_linear")
        if arm not in params:
            arm = next((k for k in ("lpl_linear", "lpl_affine") if k in params), "")
        if arm and isinstance(params[arm], Mapping):
            return params[arm], f"{path_str}:{arm}"

    arms_blk = data.get("arms")
    if isinstance(arms_blk, Mapping):
        arm = str(data.get("best_calibrated") or "lpl_linear")
        if arm not in arms_blk:
            arm = next((k for k in ("lpl_linear", "lpl_affine") if k in arms_blk), "")
        if arm and isinstance(arms_blk[arm], Mapping):
            entry = arms_blk[arm]
            inner = entry.get("fitted_params", entry.get("params", entry))
            if isinstance(inner, Mapping):
                return inner, f"{path_str}:{arm}"

    params_blk = data.get("params")
    if isinstance(params_blk, Mapping):
        if "alpha_bag" in params_blk and "alpha_tenpai" in params_blk:
            return params_blk, path_str
        arm = str(data.get("best_calibrated") or "lpl_linear")
        if arm not in params_blk:
            arm = next((k for k in ("lpl_linear", "lpl_affine") if k in params_blk), "")
        if arm and isinstance(params_blk[arm], Mapping):
            return params_blk[arm], f"{path_str}:{arm}"

    return data, path_str


def load_lpl_calibration(path: str | Path | None) -> LplCalibrationParams:
    """Load L_PL calibration JSON (flat or `probe_joint_dfa_lpl.py` schema); empty returns defaults."""
    raw_s = "" if path is None else str(path).strip()
    if not raw_s:
        return LplCalibrationParams()
    p = Path(raw_s).expanduser()
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise TypeError(f"L_PL calibration JSON must be an object, got {type(data).__name__}")
    pblk, src = _extract_param_block(data, str(p))
    if "alpha_bag" not in pblk or "alpha_tenpai" not in pblk:
        raise ValueError(f"L_PL calibration {p} missing required alpha_bag/alpha_tenpai keys")

    beta_mode = pblk.get("beta_mode")
    bm0: Any = None
    bm1: Any = None
    if beta_mode is not None:
        if not isinstance(beta_mode, (list, tuple, np.ndarray)) or len(beta_mode) != 2:
            raise ValueError(f"beta_mode in {p} must have 2 entries (bag, tenpai)")
        bm0, bm1 = beta_mode[0], beta_mode[1]

    def _pick_beta(mode_name: str, bm_fallback: Any) -> Any:
        k34 = f"beta_{mode_name}_34"
        if k34 in pblk:
            return pblk[k34]
        if bm_fallback is not None:
            return bm_fallback
        kgrp = f"beta_{mode_name}_group"
        if kgrp in pblk:
            return pblk[kgrp]
        ks, ko = f"beta_{mode_name}_mean_simple", f"beta_{mode_name}_mean_orphan"
        if ks in pblk and ko in pblk:
            return {"simples": pblk[ks], "orphans": pblk[ko]}
        return None

    return LplCalibrationParams(
        alpha_bag=float(pblk["alpha_bag"]),
        alpha_tenpai=float(pblk["alpha_tenpai"]),
        beta_bag_34=_pick_beta("bag", bm0),
        beta_tenpai_34=_pick_beta("tenpai", bm1),
        source=src,
    )


@lru_cache(maxsize=32)
def load_lpl_calibration_cached(path: str = "") -> LplCalibrationParams:
    """LRU-cached `load_lpl_calibration` keyed by path string for zero per-turn JSON I/O."""
    return load_lpl_calibration(path)


def resolve_proposal_mode(proposal_mode: str, constructive_tenpai: bool) -> str:
    """Resolve effective proposal mode (`legacy` | `constructive` | `joint_dfa_lpl` | `defensive_mis`)."""
    pm = str(proposal_mode or "").strip().lower()
    if pm == "":
        return "constructive" if bool(constructive_tenpai) else "legacy"
    if pm in ("legacy", "constructive", "joint_dfa_lpl", "defensive_mis"):
        return pm
    raise ValueError(f"Unsupported --proposal-mode={proposal_mode!r}; valid={VALID_PROPOSAL_MODES}")


def resolve_resampler(resampler: str, cube_compress: bool) -> str:
    """Resolve effective world resampler (`vdc` | `box_split_cube` | `rank_cube`)."""
    rm = str(resampler or "").strip().lower()
    if rm == "":
        return "box_split_cube" if bool(cube_compress) else "vdc"
    if rm in ("vdc", "box_split_cube", "rank_cube"):
        return rm
    raise ValueError(f"Unsupported --resampler={resampler!r}; valid={VALID_RESAMPLERS}")


def split_defensive_mis_budget(k_prop: int) -> tuple[int, int, int]:
    """Split proposal budget `k_prop` into `(k_ordinary, k_marked_ron, k_marked_hv)`.

    Maps `192 -> (128, 32, 32)` and guarantees `k_ord + k_ron + k_hv == k_prop` with
    strict Defensive MIS ordinary weight `k_ord / k_prop >= 2/3` (`w_mis / w_base <= 3/2`).
    """
    k_i = int(k_prop)
    if k_i <= 0:
        raise ValueError(f"k_prop must be > 0, got {k_prop!r}")
    k_ord = max(1, (2 * k_i + 2) // 3)
    k_rem = k_i - k_ord
    k_ron = k_rem // 2
    k_hv = k_rem - k_ron
    return k_ord, k_ron, k_hv


def sample_joint_dfa_lpl_worlds(
    mext: Any,
    sp: Any,
    sb_list: list[bytes],
    b1_probs: np.ndarray | None,
    b2_wait_probs: np.ndarray | None,
    *,
    k_sample: int,
    seed: int,
    genbutsu_3x34: np.ndarray | None,
    b2_logit_bias: float,
    b2_is_nwm: bool,
    lpl: LplCalibrationParams,
    mode: str = "scarcity_imh",
    burn_in: int = 8,
    n_chains: int = 16,
    delta: float = 0.25,
    non_riichi_genbutsu: bool = True,
) -> dict[str, Any]:
    """Validate arrays and invoke C++ `mext.sample_joint_dfa_worlds_batch`."""
    mode_s = str(mode or "").strip().lower()
    if mode_s not in VALID_JOINT_DFA_MODES:
        raise ValueError(f"Unsupported --joint-dfa-mode={mode!r}; valid={VALID_JOINT_DFA_MODES}")
    k_i = int(k_sample)
    if k_i <= 0:
        raise ValueError(f"k_sample must be > 0, got {k_sample!r}")
    g_cnt = len(sb_list)
    b1_in: np.ndarray | None = None
    if b1_probs is not None:
        b1_in = np.ascontiguousarray(b1_probs, dtype=np.float32)
        if b1_in.shape != (g_cnt, 4, 37) or not bool(np.all(np.isfinite(b1_in))):
            raise ValueError(f"b1_probs must be finite float32[{g_cnt}, 4, 37], got {b1_in.shape}")
    b2_in: np.ndarray | None = None
    if b2_wait_probs is not None:
        b2_in = np.ascontiguousarray(b2_wait_probs, dtype=np.float32)
        if b2_in.shape != (g_cnt, 3, 34) or not bool(np.all(np.isfinite(b2_in))):
            raise ValueError(
                f"b2_wait_probs must be finite float32[{g_cnt}, 3, 34], got {b2_in.shape}"
            )
    genb_in: np.ndarray | None = None
    if genbutsu_3x34 is not None:
        genb_in = np.ascontiguousarray(genbutsu_3x34, dtype=np.uint8)
        if genb_in.shape != (g_cnt, 3, 34):
            raise ValueError(f"genbutsu_3x34 must have shape ({g_cnt}, 3, 34), got {genb_in.shape}")

    eff_nwm = bool(b2_is_nwm)
    eff_bias = 0.0 if eff_nwm else float(b2_logit_bias)
    if not math.isfinite(eff_bias):
        raise ValueError(f"b2_logit_bias must be finite, got {b2_logit_bias!r}")
    delta_f = float(delta)
    if (not math.isfinite(delta_f)) or delta_f < 0.0:
        raise ValueError(f"delta must be finite and >= 0.0, got {delta!r}")

    beta_bag = (
        None if lpl.beta_bag_34 is None else np.ascontiguousarray(lpl.beta_bag_34, dtype=np.float64)
    )
    beta_ten = (
        None
        if lpl.beta_tenpai_34 is None
        else np.ascontiguousarray(lpl.beta_tenpai_34, dtype=np.float64)
    )

    raw = mext.sample_joint_dfa_worlds_batch(
        sp,
        sb_list,
        b1_in,
        b2_in,
        K=k_i,
        seed=int(seed),
        genbutsu_3x34=genb_in,
        b2_logit_bias=eff_bias,
        b2_is_nwm=eff_nwm,
        alpha_bag=float(lpl.alpha_bag),
        alpha_tenpai=float(lpl.alpha_tenpai),
        beta_bag_34=beta_bag,
        beta_tenpai_34=beta_ten,
        mode=mode_s,
        burn_in=int(burn_in),
        n_chains=int(n_chains),
        delta=delta_f,
        non_riichi_genbutsu=bool(non_riichi_genbutsu),
    )
    worlds = np.ascontiguousarray(raw["worlds_4x37"], dtype=np.uint8)
    wv = np.ascontiguousarray(raw["world_valid"], dtype=np.uint8)
    lw = np.ascontiguousarray(raw["log_weight_f64"], dtype=np.float64)
    acc = np.ascontiguousarray(raw["accept_rate_f64"], dtype=np.float64)
    if worlds.shape != (g_cnt, k_i, 4, 37) or wv.shape != (g_cnt, k_i) or lw.shape != (g_cnt, k_i):
        raise ValueError(
            f"Unexpected sample_joint_dfa_worlds_batch shapes: worlds={worlds.shape}, "
            f"world_valid={wv.shape}, log_weight_f64={lw.shape}"
        )
    if acc.shape != (g_cnt,) or not bool(np.all(np.isfinite(acc))):
        raise ValueError(f"accept_rate_f64 must be finite float64[{g_cnt}], got {acc.shape}")
    if bool(np.any((wv > 0) & (~np.isfinite(lw)))):
        raise ValueError("sample_joint_dfa_worlds_batch returned non-finite log_weight_f64")
    return {
        "worlds_4x37": worlds,
        "world_valid": wv,
        "log_weight_f64": lw,
        "accept_rate_f64": acc,
        "fallback_count": int(raw.get("fallback_count", 0)),
        "active_modes_total": int(raw.get("active_modes_total", 0)),
        "raw_riichi_invalid": int(raw.get("raw_riichi_invalid", 0)),
    }


def sample_defensive_mis_worlds(
    mext: Any,
    sp: Any,
    sb_list: list[bytes],
    b1_probs: np.ndarray | None,
    b2_wait_probs: np.ndarray | None,
    shortlist_tile_faces: np.ndarray | None,
    *,
    k_sample: int,
    seed: int,
    genbutsu_3x34: np.ndarray | None,
    b2_logit_bias: float,
    b2_is_nwm: bool,
    lpl: LplCalibrationParams,
    use_a2_mixture: bool = True,
    scarcity_delta: float = 0.25,
    non_riichi_genbutsu: bool = True,
    k_ordinary: int | None = None,
    k_marked_ron: int | None = None,
    k_marked_hv: int | None = None,
    root_seeds_u64: np.ndarray | None = None,
) -> dict[str, Any]:
    """Validate C-contiguous arrays and invoke C++ `mext.sample_defensive_mis_worlds_batch`."""
    if k_ordinary is None and k_marked_ron is None and k_marked_hv is None:
        k_ord, k_ron, k_hv = split_defensive_mis_budget(int(k_sample))
    else:
        if k_ordinary is None or k_marked_ron is None or k_marked_hv is None:
            raise ValueError("k_ordinary, k_marked_ron, and k_marked_hv must all be set or None")
        k_ord, k_ron, k_hv = int(k_ordinary), int(k_marked_ron), int(k_marked_hv)
        if min(k_ord, k_ron, k_hv) < 0 or (k_ord + k_ron + k_hv) <= 0:
            raise ValueError(
                f"Invalid defensive MIS budget ({k_ord}, {k_ron}, {k_hv}); sum must be > 0"
            )
    k_tot = k_ord + k_ron + k_hv
    g_cnt = len(sb_list)
    b1_in: np.ndarray | None = None
    if b1_probs is not None:
        b1_in = np.ascontiguousarray(b1_probs, dtype=np.float32)
        if b1_in.shape != (g_cnt, 4, 37) or not bool(np.all(np.isfinite(b1_in))):
            raise ValueError(f"b1_probs must be finite float32[{g_cnt}, 4, 37], got {b1_in.shape}")
    b2_in: np.ndarray | None = None
    if b2_wait_probs is not None:
        b2_in = np.ascontiguousarray(b2_wait_probs, dtype=np.float32)
        if b2_in.shape != (g_cnt, 3, 34) or not bool(np.all(np.isfinite(b2_in))):
            raise ValueError(
                f"b2_wait_probs must be finite float32[{g_cnt}, 3, 34], got {b2_in.shape}"
            )
    sl_in: np.ndarray | None = None
    if shortlist_tile_faces is not None:
        sl_arr = np.asarray(shortlist_tile_faces, dtype=np.int32)
        if sl_arr.ndim == 1:
            if sl_arr.shape[0] != g_cnt:
                raise ValueError(f"1D shortlist_tile_faces length {sl_arr.shape[0]} != G={g_cnt}")
            sl_in = np.ascontiguousarray(sl_arr[:, None], dtype=np.int32)
        elif sl_arr.ndim == 2 and sl_arr.shape[0] == g_cnt:
            sl_in = np.ascontiguousarray(sl_arr, dtype=np.int32)
        else:
            raise ValueError(
                f"shortlist_tile_faces must have shape ({g_cnt}, M), got {sl_arr.shape}"
            )
    genb_in: np.ndarray | None = None
    if genbutsu_3x34 is not None:
        genb_in = np.ascontiguousarray(genbutsu_3x34, dtype=np.uint8)
        if genb_in.shape != (g_cnt, 3, 34):
            raise ValueError(f"genbutsu_3x34 must have shape ({g_cnt}, 3, 34), got {genb_in.shape}")

    eff_nwm = bool(b2_is_nwm)
    eff_bias = 0.0 if eff_nwm else float(b2_logit_bias)
    if not math.isfinite(eff_bias):
        raise ValueError(f"b2_logit_bias must be finite, got {b2_logit_bias!r}")
    delta_f = float(scarcity_delta)
    if (not math.isfinite(delta_f)) or not (0.0 < delta_f <= 1.0):
        raise ValueError(f"scarcity_delta must be finite in (0.0, 1.0], got {scarcity_delta!r}")

    beta_bag = (
        None if lpl.beta_bag_34 is None else np.ascontiguousarray(lpl.beta_bag_34, dtype=np.float64)
    )
    beta_ten = (
        None
        if lpl.beta_tenpai_34 is None
        else np.ascontiguousarray(lpl.beta_tenpai_34, dtype=np.float64)
    )

    rs_in: np.ndarray | None = None
    if root_seeds_u64 is not None:
        rs_in = np.ascontiguousarray(root_seeds_u64, dtype=np.uint64)
        if rs_in.ndim != 1 or rs_in.shape[0] != g_cnt:
            raise ValueError(f"root_seeds_u64 must have shape ({g_cnt},), got {rs_in.shape}")

    mis_kw: dict[str, Any] = {
        "k_ordinary": k_ord,
        "k_marked_ron": k_ron,
        "k_marked_hv": k_hv,
        "seed": int(seed),
        "genbutsu_3x34": genb_in,
        "b2_logit_bias": eff_bias,
        "b2_is_nwm": eff_nwm,
        "alpha_bag": float(lpl.alpha_bag),
        "alpha_tenpai": float(lpl.alpha_tenpai),
        "beta_bag_34": beta_bag,
        "beta_tenpai_34": beta_ten,
        "use_a2_mixture": bool(use_a2_mixture),
        "scarcity_delta": delta_f,
        "non_riichi_genbutsu": bool(non_riichi_genbutsu),
    }
    if rs_in is not None:
        mis_kw["root_seeds_u64"] = rs_in
    raw = mext.sample_defensive_mis_worlds_batch(
        sp,
        sb_list,
        b1_in,
        b2_in,
        sl_in,
        **mis_kw,
    )
    worlds = np.ascontiguousarray(raw["worlds_4x37"], dtype=np.uint8)
    wv = np.ascontiguousarray(raw["world_valid"], dtype=np.uint8)
    lw_mis = np.ascontiguousarray(raw["log_w_mis_f64"], dtype=np.float64)
    lw_base = np.ascontiguousarray(raw["log_w_base_f64"], dtype=np.float64)
    branch_id = np.ascontiguousarray(raw["branch_id_u8"], dtype=np.uint8)
    in_e = np.ascontiguousarray(raw["in_e_u8"], dtype=np.uint8)
    in_v = np.ascontiguousarray(raw["in_v_u8"], dtype=np.uint8)
    p_e = np.ascontiguousarray(raw["p_e_f64"], dtype=np.float64)
    p_v = np.ascontiguousarray(raw["p_v_f64"], dtype=np.float64)
    target_seat = np.ascontiguousarray(raw["target_seat_i32"], dtype=np.int32)
    if (
        worlds.shape != (g_cnt, k_tot, 4, 37)
        or wv.shape != (g_cnt, k_tot)
        or lw_mis.shape != (g_cnt, k_tot)
        or lw_base.shape != (g_cnt, k_tot)
        or branch_id.shape != (g_cnt, k_tot)
        or in_e.shape != (g_cnt, k_tot)
        or in_v.shape != (g_cnt, k_tot)
    ):
        raise ValueError(
            f"Unexpected sample_defensive_mis_worlds_batch shapes: worlds={worlds.shape}, "
            f"world_valid={wv.shape}, log_w_mis_f64={lw_mis.shape}, branch_id={branch_id.shape}"
        )
    if (
        p_e.shape != (g_cnt,)
        or p_v.shape != (g_cnt,)
        or target_seat.shape != (g_cnt,)
        or not bool(np.all(np.isfinite(p_e)))
        or not bool(np.all(np.isfinite(p_v)))
    ):
        raise ValueError(
            f"Unexpected per-root shapes/values in sample_defensive_mis_worlds_batch: "
            f"p_e={p_e.shape}, p_v={p_v.shape}, target_seat={target_seat.shape}"
        )
    if bool(np.any((wv > 0) & (~np.isfinite(lw_mis)))):
        raise ValueError("sample_defensive_mis_worlds_batch returned non-finite log_w_mis_f64")
    if bool(np.any((wv > 0) & (~np.isfinite(lw_base)))):
        raise ValueError("sample_defensive_mis_worlds_batch returned non-finite log_w_base_f64")
    return {
        "worlds_4x37": worlds,
        "world_valid": wv,
        "log_w_mis_f64": lw_mis,
        "log_w_base_f64": lw_base,
        "branch_id_u8": branch_id,
        "in_e_u8": in_e,
        "in_v_u8": in_v,
        "p_e_f64": p_e,
        "p_v_f64": p_v,
        "target_seat_i32": target_seat,
        "dead_end_count": int(raw.get("dead_end_count", 0)),
        "fallback_count": int(raw.get("fallback_count", 0)),
        "raw_riichi_invalid": int(raw.get("raw_riichi_invalid", 0)),
    }
