"""Dual-cohort staging handles, bucket resolution, and tail-merge prep helpers."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any

import jax
import numpy as np


def _pick_bucket_ext(n_items: int, buckets: Sequence[int]) -> int:
    """Return smallest ascending static bucket >= `n_items` (clamped to `buckets[-1]`)."""
    n_i = int(n_items)
    for b in buckets:
        bi = int(b)
        if n_i <= bi:
            return bi
    return int(buckets[-1])


def _concat_pad_axis0(
    a0: np.ndarray,
    n0: int,
    a1: np.ndarray,
    n1: int,
    b_pad: int,
    pad_val: float = 0,
) -> np.ndarray:
    """Concatenate `a0[:n0]` and `a1[:n1]` along axis 0 and pad up to `b_pad`."""
    arr0 = np.asarray(a0)
    arr1 = np.asarray(a1)
    out = np.empty((int(b_pad), *arr0.shape[1:]), dtype=arr0.dtype)
    if n0 > 0:
        out[:n0] = arr0[:n0]
    if n1 > 0:
        out[n0 : n0 + n1] = arr1[:n1]
    if n0 + n1 < int(b_pad):
        out[n0 + n1 :] = pad_val
    return out


def _resolve_tail_merge_alive_cap(
    buckets: Sequence[int],
    cfg_cohort_batch: int,
    cohort_b: int,
    *,
    has_merged_hero_selector: bool,
) -> int:
    """Resolve `n_alive_0 + n_alive_1` threshold for dual-cohort lockstep tail merging.

    0-ply evaluation (and selectors without `select_merged_cohort_actions`) keeps the
    conservative `256` cap so 0-ply ping-pong overlap stays untouched. Search mode with
    a merged dual-cohort selector merges up to `min(2 * buckets[-1], 2 * cfg_cohort_batch,
    2 * cohort_b)` (e.g. `2048` when `cohort_b=1024, buckets[-1]=1024`), because in
    bidirectional `1v3`/`3v1` evaluation `n_hero ~= 0.5 * n_alive` and
    `n_opp ~= 0.5 * n_alive`; `_can_merge_hero_counts(..., max_bucket)` and
    `_can_merge_opp_preps(..., max_bucket)` strictly enforce `<= max_bucket` on both
    neural batches so zero new XLA compiles can ever be triggered.
    """
    if not has_merged_hero_selector:
        return min(256, int(cfg_cohort_batch), int(cohort_b))
    max_bucket = int(buckets[-1])
    return min(2 * max_bucket, 2 * int(cfg_cohort_batch), 2 * int(cohort_b))


def _resolve_eps_search_opp_buckets(
    buckets: Sequence[int],
    cohort_b: int,
    *,
    explicit_nn_buckets: bool = False,
) -> tuple[int, ...]:
    """Return compact per-cohort opp buckets for Epsilon-760 lockstep search mode.

    In search mode, Epsilon-760 opponent inference stays unmerged per cohort (`n_opp <=
    cohort_b`, `<1.5%` of tick wall time), while each Pallas `(bsz, max_ev, max_tr, max_act)`
    graph takes `~8.6s` to compile. Pairing C++ `epsilon_force_max_bucket=True` (single
    `(112, 96, 48)` shape) with coarse `(64, 256, 512, 1024)` buckets (clamped to `cohort_b`)
    cuts cold warmup from `24 -> 4` compiles (`~206.5s -> ~35s`) with zero mid-eval recompiles
    because C++ receives the exact same `opp_buckets`.
    """
    bc = max(1, int(cohort_b))
    base = tuple(sorted({int(b) for b in buckets if int(b) > 0}))
    if bc < 128 or (explicit_nn_buckets and base and len(base) <= 4):
        small = tuple(b for b in base if b <= bc)
        if not small:
            return (bc,)
        return small if small[-1] >= bc else (*small, bc)
    coarse = [b for b in (64, 256, 512, 1024) if b <= bc]
    if (not coarse) or coarse[-1] < bc:
        coarse.append(bc)
    return tuple(coarse)


def _resolve_eps_warmup_plan(
    opp_buckets: Sequence[int],
    *,
    force_max_bucket: bool,
) -> tuple[tuple[int, ...], tuple[tuple[int, int, int], ...]]:
    """Return `(warmup_bsz_buckets, warmup_ev_tr_act_shapes)` for Epsilon-760 cold warmup."""
    b_set = {int(b) for b in opp_buckets if int(b) > 0}
    if force_max_bucket:
        return tuple(sorted(b_set)), ((112, 96, 48),)
    if b_set and max(b_set) >= 128:
        b_set.add(64)
    return tuple(sorted(b_set)), ((32, 48, 48), (64, 64, 48), (112, 96, 48))


def _resolve_merged_opp_buckets(
    buckets: Sequence[int],
    cohort_b: int,
    opp_type: str,
    *,
    has_merged_hero_selector: bool,
    explicit_nn_buckets: bool,
    has_opp_adapter_override: bool,
) -> tuple[int, ...]:
    """Resolve merged-opponent buckets, adding `max_b + 128` headroom in default search mode.

    At `cohort_b >= 1024` in bidirectional `1v3`/`3v1` search (`n_alive = 2048`), `n_opp`
    fluctuates in `1025..1060` on ticks `1..25`. Extending only the internal merged-opponent
    bucket ladder with `max_b + 128` (`1152`, exact 128-lane TPU MXU tile multiple) when
    `opp_type in ("mortal0308", "v71", "v72")` eliminates `n_opp` unmerge blips without
    mutating `default_nn_buckets` or clashing with `search_v8_tpu.py` `hero_buckets`.
    """
    base = tuple(sorted({int(b) for b in buckets if int(b) > 0}))
    if (
        has_merged_hero_selector
        and (not explicit_nn_buckets)
        and (not has_opp_adapter_override)
        and opp_type in ("mortal0308", "v71", "v72")
        and int(cohort_b) >= 1024
        and base
        and base[-1] == int(cohort_b)
        and (base[-1] % 128) == 0
    ):
        return (*base, base[-1] + 128)
    return base


def _can_merge_hero_counts(
    prep0: dict[str, Any],
    prep1: dict[str, Any],
    max_bucket: int,
) -> bool:
    """Return True iff combined dual-cohort hero decisions fit within `max_bucket`."""
    return int(prep0.get("n_hero", 0)) + int(prep1.get("n_hero", 0)) <= int(max_bucket)


def _opp_preps_structurally_mergeable(
    prep0: dict[str, Any],
    prep1: dict[str, Any],
    opp_type: str,
) -> bool:
    """Check structural opponent key compatibility for tail merging (bucket-independent)."""
    n0 = int(prep0.get("n_opp", 0))
    n1 = int(prep1.get("n_opp", 0))
    for p, n in ((prep0, n0), (prep1, n1)):
        if n <= 0:
            continue
        if opp_type == "mortal0308":
            has_obs = ("opp_obs_bin" in p and "opp_obs_cont" in p) or ("opp_obs" in p)
            if not (has_obs and "opp_mask46" in p):
                return False
        elif opp_type == "v71":
            if not ("opp_tokens" in p and "opp_cands" in p and "opp_n_legal" in p):
                return False
        elif opp_type == "v72":
            req = (
                "opp_tok_pad128_u16",
                "opp_events_u32",
                "opp_event_lens",
                "opp_desc_bk",
                "opp_legal_counts",
            )
            if not all(k in p for k in req):
                return False
        else:
            return False
    return not (
        opp_type == "mortal0308"
        and n0 > 0
        and n1 > 0
        and ("opp_obs_bin" in prep0) != ("opp_obs_bin" in prep1)
    )


def _can_merge_opp_preps(
    prep0: dict[str, Any],
    prep1: dict[str, Any],
    opp_type: str,
    max_bucket: int,
) -> bool:
    """Check whether two cohort preps expose compatible opponent arrays for tail merging."""
    n0 = int(prep0.get("n_opp", 0))
    n1 = int(prep1.get("n_opp", 0))
    if n0 + n1 > int(max_bucket):
        return False
    return _opp_preps_structurally_mergeable(prep0, prep1, opp_type)


def _merge_opp_preps(
    prep0: dict[str, Any],
    prep1: dict[str, Any],
    opp_type: str,
    buckets: Sequence[int],
) -> tuple[dict[str, Any] | None, int, int]:
    """Merge opponent Pass-1 arrays from cohorts 0 and 1 into one bucket-padded prep dict."""
    n0 = int(prep0.get("n_opp", 0))
    n1 = int(prep1.get("n_opp", 0))
    if n0 <= 0 and n1 <= 0:
        return None, 0, 0
    if n0 > 0 and n1 <= 0:
        return prep0, n0, 0
    if n0 <= 0 and n1 > 0:
        return prep1, 0, n1

    n_tot = n0 + n1
    b_o = _pick_bucket_ext(n_tot, buckets)
    if opp_type == "mortal0308":
        if "opp_obs_bin" in prep0 and "opp_obs_bin" in prep1:
            return (
                {
                    "n_opp": n_tot,
                    "b_opp": b_o,
                    "opp_obs_bin": _concat_pad_axis0(
                        prep0["opp_obs_bin"], n0, prep1["opp_obs_bin"], n1, b_o, 0
                    ),
                    "opp_obs_cont": _concat_pad_axis0(
                        prep0["opp_obs_cont"], n0, prep1["opp_obs_cont"], n1, b_o, 0.0
                    ),
                    "opp_mask46": _concat_pad_axis0(
                        prep0["opp_mask46"], n0, prep1["opp_mask46"], n1, b_o, 1
                    ),
                },
                n0,
                n1,
            )
        return (
            {
                "n_opp": n_tot,
                "b_opp": b_o,
                "opp_obs": _concat_pad_axis0(prep0["opp_obs"], n0, prep1["opp_obs"], n1, b_o, 0.0),
                "opp_mask46": _concat_pad_axis0(
                    prep0["opp_mask46"], n0, prep1["opp_mask46"], n1, b_o, 1
                ),
            },
            n0,
            n1,
        )

    if opp_type == "v71":
        merged_v71: dict[str, Any] = {
            "n_opp": n_tot,
            "b_opp": b_o,
            "opp_tokens": _concat_pad_axis0(
                prep0["opp_tokens"], n0, prep1["opp_tokens"], n1, b_o, 0
            ),
            "opp_cands": _concat_pad_axis0(prep0["opp_cands"], n0, prep1["opp_cands"], n1, b_o, -1),
            "opp_n_legal": _concat_pad_axis0(
                prep0["opp_n_legal"], n0, prep1["opp_n_legal"], n1, b_o, 1
            ),
        }
        if "v71_cand_words_u32" in prep0 and "v71_cand_words_u32" in prep1:
            cw0 = np.asarray(prep0["v71_cand_words_u32"])
            cw1 = np.asarray(prep1["v71_cand_words_u32"])
            cw_out = np.zeros((cw0.shape[0], b_o, cw0.shape[2]), dtype=cw0.dtype)
            cw_out[:, :n0, :] = cw0[:, :n0, :]
            cw_out[:, n0:n_tot, :] = cw1[:, :n1, :]
            merged_v71["v71_cand_words_u32"] = cw_out
        return merged_v71, n0, n1

    merged_v72: dict[str, Any] = {
        "n_opp": n_tot,
        "b_opp": b_o,
        "opp_tok_pad128_u16": _concat_pad_axis0(
            prep0["opp_tok_pad128_u16"], n0, prep1["opp_tok_pad128_u16"], n1, b_o, 0
        ),
        "opp_events_u32": _concat_pad_axis0(
            prep0["opp_events_u32"], n0, prep1["opp_events_u32"], n1, b_o, 0
        ),
        "opp_event_lens": _concat_pad_axis0(
            prep0["opp_event_lens"], n0, prep1["opp_event_lens"], n1, b_o, 0
        ),
        "opp_desc_bk": _concat_pad_axis0(
            prep0["opp_desc_bk"], n0, prep1["opp_desc_bk"], n1, b_o, -1
        ),
        "opp_legal_counts": _concat_pad_axis0(
            prep0["opp_legal_counts"], n0, prep1["opp_legal_counts"], n1, b_o, 1
        ),
    }
    if "opp_tok_ext_u16" in prep0 and "opp_tok_ext_u16" in prep1:
        merged_v72["opp_tok_ext_u16"] = _concat_pad_axis0(
            prep0["opp_tok_ext_u16"], n0, prep1["opp_tok_ext_u16"], n1, b_o, 0
        )
    if "opp_cand_feat_u16" in prep0 and "opp_cand_feat_u16" in prep1:
        merged_v72["opp_cand_feat_u16"] = _concat_pad_axis0(
            prep0["opp_cand_feat_u16"], n0, prep1["opp_cand_feat_u16"], n1, b_o, 0
        )
    return merged_v72, n0, n1


def _merge_mortal_p2_dicts(
    p2_0: dict[str, Any],
    p2_1: dict[str, Any],
    p2_buckets: Sequence[int],
) -> dict[str, Any]:
    """Concatenate and pad two non-empty Mortal Pass-2 dicts into one `p2_buckets` launch."""
    n0 = int(p2_0.get("n_pass2", 0))
    n1 = int(p2_1.get("n_pass2", 0))
    n_tot = n0 + n1
    b_p2 = _pick_bucket_ext(n_tot, p2_buckets)
    if "obs_bin" in p2_0 and "obs_bin" in p2_1:
        return {
            "n_pass2": n_tot,
            "b_pass2": b_p2,
            "obs_bin": _concat_pad_axis0(p2_0["obs_bin"], n0, p2_1["obs_bin"], n1, b_p2, 0),
            "obs_cont": _concat_pad_axis0(p2_0["obs_cont"], n0, p2_1["obs_cont"], n1, b_p2, 0.0),
            "mask46": _concat_pad_axis0(p2_0["mask46"], n0, p2_1["mask46"], n1, b_p2, 1),
        }
    return {
        "n_pass2": n_tot,
        "b_pass2": b_p2,
        "obs": _concat_pad_axis0(p2_0["obs"], n0, p2_1["obs"], n1, b_p2, 0.0),
        "mask46": _concat_pad_axis0(p2_0["mask46"], n0, p2_1["mask46"], n1, b_p2, 1),
    }


@dataclass(frozen=True)
class _StagedCohort:
    """Device-resident inputs for one cohort, staged asynchronously off the main TPU thread."""

    cohort_done: bool
    hero_args: tuple[jax.Array, ...] | None = None
    opp_staged: Any = None
    opp_raw_prep: dict[str, Any] | None = None
    hero_prep_raw: dict[str, Any] | None = None
    cohort_idx: int = 0
    replay_prep: dict[str, Any] | None = None
    n_alive: int = 0
    raw_prep: dict[str, Any] | None = None


@dataclass
class _TwoStageHandle:
    """Two-stage H2D handle signaling as soon as Hero H2D finishes so Hero(cur) launches
    immediately while heavy opponent H2D (`mortal0308`/`epsilon760`) completes asynchronously
    on a dedicated `h2d_exec`."""

    hero_ev: threading.Event = field(default_factory=threading.Event)
    ok: bool = False
    cohort_done: bool = False
    hero_args: tuple[jax.Array, ...] | None = None
    opp_prep: dict[str, Any] | None = None
    opp_fut: Future[Any] | None = None
    step_fut: Future[None] | None = None
    n_alive: int = 0
    raw_prep: dict[str, Any] | None = None
