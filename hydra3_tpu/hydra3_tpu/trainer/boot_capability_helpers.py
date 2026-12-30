"""Runtime capability probes and boot packet serialization helpers."""

from __future__ import annotations

import inspect
from typing import Any

import jax

from ..eval_tpu import (
    _supports_skip_compact,
)
from .init_state import _views_to_boot_np
from .league_metrics_helpers import _put_tuple
from .packets import BootRawPacket


def _put_boot_packet(
    v: dict[str, Any],
    device: jax.Device | jax.sharding.Sharding,
    *,
    boot_beh_lp: jax.Array | None = None,
    packed_tok_pub: bool = False,
) -> BootRawPacket:
    has_ext = "tok_ext_u16" in v
    has_cf = "cand_feat_u16" in v
    use_packed = bool(packed_tok_pub) or (
        ("tok_tile_u32" in v) and ("tok_meta_u16" in v) and ("tok_pub_pad128_u16" not in v)
    )
    if boot_beh_lp is not None:
        raw_b = _views_to_boot_np(v, include_desc=True, packed_tok_pub=use_packed)
        if has_ext:
            raw_b = raw_b + (v["tok_ext_u16"],)
        if has_cf:
            raw_b = raw_b + (v["cand_feat_u16"],)
        vals = _put_tuple(raw_b, device)
        if use_packed:
            idx_v = 8
            ext_d = vals[idx_v] if has_ext else None
            if has_ext:
                idx_v += 1
            cf_d = vals[idx_v] if has_cf else None
            return BootRawPacket(
                tok_pub_pad128_u16=None,
                priv_extra_u16=vals[2],
                events_u32=vals[3],
                event_lens=vals[4],
                actor_seat=vals[5],
                desc_bk=vals[6],
                legal_counts=vals[7],
                boot_beh_lp=boot_beh_lp,
                tok_ext_u16=ext_d,
                cand_feat_u16=cf_d,
                tok_tile_u32=vals[0],
                tok_meta_u16=vals[1],
            )
        idx_v = 7
        ext_d = vals[idx_v] if has_ext else None
        if has_ext:
            idx_v += 1
        cf_d = vals[idx_v] if has_cf else None
        return BootRawPacket(
            tok_pub_pad128_u16=vals[0],
            priv_extra_u16=vals[1],
            events_u32=vals[2],
            event_lens=vals[3],
            actor_seat=vals[4],
            desc_bk=vals[5],
            legal_counts=vals[6],
            boot_beh_lp=boot_beh_lp,
            tok_ext_u16=ext_d,
            cand_feat_u16=cf_d,
        )
    raw_b = _views_to_boot_np(v, include_desc=False, packed_tok_pub=use_packed)
    if has_ext:
        raw_b = raw_b + (v["tok_ext_u16"],)
    vals = _put_tuple(raw_b, device)
    if use_packed:
        return BootRawPacket(
            tok_pub_pad128_u16=None,
            priv_extra_u16=vals[2],
            events_u32=vals[3],
            event_lens=vals[4],
            actor_seat=vals[5],
            tok_ext_u16=(vals[6] if has_ext else None),
            tok_tile_u32=vals[0],
            tok_meta_u16=vals[1],
        )
    return BootRawPacket(
        tok_pub_pad128_u16=vals[0],
        priv_extra_u16=vals[1],
        events_u32=vals[2],
        event_lens=vals[3],
        actor_seat=vals[4],
        tok_ext_u16=(vals[5] if has_ext else None),
    )


_POOL_CAP_CACHE: dict[tuple[type, str], bool] = {}


def _supports_skip_compact_cached(pool: Any) -> bool:
    key = (type(pool), "skip_compact")
    cached = _POOL_CAP_CACHE.get(key)
    if cached is not None:
        return cached
    val = bool(_supports_skip_compact(pool))
    _POOL_CAP_CACHE[key] = val
    return val


def _supports_per_seat_draw_queues(pool: Any) -> bool:
    key = (type(pool), "per_seat_draw_queues")
    cached = _POOL_CAP_CACHE.get(key)
    if cached is not None:
        return cached
    val = hasattr(pool, "fork_per_seat_draw_queues")
    if not val:
        fn = getattr(pool, "materialize_crn_forks", None)
        if fn is not None:
            if "per_seat_draw_queues" in (getattr(fn, "__doc__", "") or ""):
                val = True
            else:
                try:
                    val = "per_seat_draw_queues" in inspect.signature(fn).parameters
                except (TypeError, ValueError):
                    val = False
    _POOL_CAP_CACHE[key] = val
    return val


def _supports_compute_aivat(pool: Any) -> bool:
    key = (type(pool), "compute_aivat")
    cached = _POOL_CAP_CACHE.get(key)
    if cached is not None:
        return cached
    val = hasattr(pool, "enable_aivat_vr2")
    if not val:
        fn = getattr(pool, "step_and_encode", None)
        if fn is not None:
            if "compute_aivat" in (getattr(fn, "__doc__", "") or ""):
                val = True
            else:
                try:
                    val = "compute_aivat" in inspect.signature(fn).parameters
                except (TypeError, ValueError):
                    val = False
    _POOL_CAP_CACHE[key] = val
    return val


def _supports_stop_at_kyoku(pool: Any) -> bool:
    key = (type(pool), "stop_at_kyoku")
    cached = _POOL_CAP_CACHE.get(key)
    if cached is not None:
        return cached
    fn = getattr(pool, "step_and_encode", None)
    val = False
    if fn is not None:
        if "stop_at_kyoku" in (getattr(fn, "__doc__", "") or ""):
            val = True
        else:
            try:
                val = "stop_at_kyoku" in inspect.signature(fn).parameters
            except (TypeError, ValueError):
                val = False
    _POOL_CAP_CACHE[key] = val
    return val


def _supports_encode_belief(pool: Any) -> bool:
    key = (type(pool), "encode_belief")
    cached = _POOL_CAP_CACHE.get(key)
    if cached is not None:
        return cached
    fn = getattr(pool, "step_and_encode", None)
    val = False
    if fn is not None:
        if "encode_belief" in (getattr(fn, "__doc__", "") or ""):
            val = True
        else:
            try:
                val = "encode_belief" in inspect.signature(fn).parameters
            except (TypeError, ValueError):
                val = False
    _POOL_CAP_CACHE[key] = val
    return val


def _supports_packed_select_tv_uniform_into(pool: Any) -> bool:
    key = (type(pool), "packed_select_tv_uniform_into")
    cached = _POOL_CAP_CACHE.get(key)
    if cached is not None:
        return cached
    fn = getattr(pool, "select_tv_uniform_into", None)
    val = False
    if fn is not None:
        if "out_tok_tile_u32" in (getattr(fn, "__doc__", "") or ""):
            val = True
        else:
            try:
                val = "out_tok_tile_u32" in inspect.signature(fn).parameters
            except (TypeError, ValueError):
                val = False
    _POOL_CAP_CACHE[key] = val
    return val


def _supports_tick_meta(pool: Any) -> bool:
    key = (type(pool), "tick_meta")
    cached = _POOL_CAP_CACHE.get(key)
    if cached is not None:
        return cached
    fn = getattr(pool, "save_fork_snaps", None)
    val = False
    if fn is not None:
        if "tick_meta" in (getattr(fn, "__doc__", "") or ""):
            val = True
        else:
            try:
                val = "tick_meta" in inspect.signature(fn).parameters
            except (TypeError, ValueError):
                val = False
    _POOL_CAP_CACHE[key] = val
    return val
