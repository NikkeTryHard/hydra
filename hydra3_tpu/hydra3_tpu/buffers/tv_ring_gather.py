"""TerminalVerifiedRing device gather and sampling mixin."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .critic_ring import _prefault_zero
from .host_put import (
    _BF16_NP_DTYPE,
    _tv_ring_update_chunk_jit,
    _tv_ring_update_chunk_packed_jit,
    fast_put_tuple,
    get_pin_tok_3d_jit,
    get_tv_ring_update_blocks_jit,
)

_TV_SYNC_BUCKETS: tuple[int, ...] = (16, 32, 64, 128, 256, 320)


class _TvRingGatherMixin:
    """Device gather and sampling methods for TerminalVerifiedRing."""

    def is_heldout_lane(self, global_lane: int) -> bool:
        """Reserve 1/8 independent game lanes (whole quads under crn_group==4) for held-out TV calibration."""
        gl = int(global_lane)
        if self.crn_group == 4:
            if self.L >= 32:
                return ((gl >> 2) & 7) == 0
            if self.L >= 8:
                return (gl >> 2) == 0
            return False
        if self.L >= 8:
            return (gl & 7) == 0
        if self.L >= 2:
            return gl == 0
        return False

    def _build_heldout_mask_cohort(self, cohort: int) -> np.ndarray:
        base = cohort * self.Bc
        lanes = np.arange(base, base + self.Bc, dtype=np.int32)
        if self.crn_group == 4:
            if self.L >= 32:
                return ((lanes >> 2) & 7) == 0
            if self.L >= 8:
                return (lanes >> 2) == 0
            return np.zeros((self.Bc,), dtype=np.bool_)
        if self.L >= 8:
            return (lanes & 7) == 0
        if self.L >= 2:
            return lanes == 0
        return np.zeros((self.Bc,), dtype=np.bool_)

    def _heldout_mask_cohort(self, cohort: int) -> np.ndarray:
        if 0 <= cohort < len(self._heldout_masks):
            return self._heldout_masks[cohort]
        return self._build_heldout_mask_cohort(cohort)

    def _put_indices(
        self,
        idx: np.ndarray,
        tok_pub_arr: np.ndarray,
        priv_ex_arr: np.ndarray,
        ev_arr: np.ndarray,
        evl_arr: np.ndarray,
        desc_arr: np.ndarray,
        ret_arr: np.ndarray,
        rk4_arr: np.ndarray,
        device: jax.Device,
        tok_ext_arr: np.ndarray | None = None,
        ch_cf_arr: np.ndarray | None = None,
        u4_act_arr: np.ndarray | None = None,
    ) -> tuple[jax.Array, ...]:
        if self.packed_tok_pub:
            raise ValueError(
                "TerminalVerifiedRing(packed_tok_pub=True) requires split-stem helpers "
                "(sample_train_batch_split / sample_uniform_eval_batch_split / sync_verified_to_device)"
            )
        items: tuple[np.ndarray, ...] = (
            tok_pub_arr[idx],
            priv_ex_arr[idx],
            ev_arr[idx],
            evl_arr[idx],
            desc_arr[idx],
            ret_arr[idx],
            rk4_arr[idx],
        )
        has_ext_item = self.has_tok_ext and tok_ext_arr is not None
        has_cf_item = self.has_cand_feat and ch_cf_arr is not None
        if has_ext_item:
            assert tok_ext_arr is not None
            items = items + (tok_ext_arr[idx],)
        if has_cf_item:
            assert ch_cf_arr is not None
            items = items + (ch_cf_arr[idx],)
        has_u4_item = self.has_multi_utility and u4_act_arr is not None
        if has_u4_item:
            assert u4_act_arr is not None
            items = items + (u4_act_arr[idx],)
        d = jax.device_put(items, device)
        tok_priv = jnp.concatenate(
            [
                jax.lax.bitcast_convert_type(d[0], jnp.bfloat16),
                jax.lax.bitcast_convert_type(d[1], jnp.bfloat16),
            ],
            axis=-1,
        )
        out: tuple[jax.Array, ...] = (tok_priv, d[2], d[3], d[4], d[5], d[6])
        pos = 7
        if has_ext_item:
            out = out + (jax.lax.bitcast_convert_type(d[pos], jnp.bfloat16),)
            pos += 1
        if has_cf_item:
            out = out + (jax.lax.bitcast_convert_type(d[pos], jnp.bfloat16),)
            pos += 1
        if has_u4_item:
            out = out + (d[pos],)
        return out

    def _put_indices_split(
        self,
        idx: np.ndarray,
        tok_pub_arr: np.ndarray | tuple[np.ndarray, np.ndarray],
        priv_ex_arr: np.ndarray,
        ev_arr: np.ndarray,
        evl_arr: np.ndarray,
        desc_arr: np.ndarray,
        ret_arr: np.ndarray,
        rk4_arr: np.ndarray,
        device: jax.Device,
        tok_ext_arr: np.ndarray | None = None,
        ch_cf_arr: np.ndarray | None = None,
        u4_act_arr: np.ndarray | None = None,
    ) -> tuple[jax.Array, ...]:
        """Transfer split-stem (tok_pub_bf16 | (tok_tile_u32, tok_meta_bf16), priv_ex_bf16, ...) directly."""
        if self.packed_tok_pub:
            assert isinstance(tok_pub_arr, tuple) and len(tok_pub_arr) == 2
            items: tuple[np.ndarray, ...] = (
                tok_pub_arr[0][idx],
                tok_pub_arr[1][idx].view(_BF16_NP_DTYPE),
                priv_ex_arr[idx].view(_BF16_NP_DTYPE),
                ev_arr[idx],
                evl_arr[idx],
                desc_arr[idx],
                ret_arr[idx],
                rk4_arr[idx],
            )
        else:
            assert isinstance(tok_pub_arr, np.ndarray)
            items = (
                tok_pub_arr[idx].view(_BF16_NP_DTYPE),
                priv_ex_arr[idx].view(_BF16_NP_DTYPE),
                ev_arr[idx],
                evl_arr[idx],
                desc_arr[idx],
                ret_arr[idx],
                rk4_arr[idx],
            )
        if self.has_tok_ext and tok_ext_arr is not None:
            items = items + (tok_ext_arr[idx].view(_BF16_NP_DTYPE),)
        if self.has_cand_feat and ch_cf_arr is not None:
            items = items + (ch_cf_arr[idx].view(_BF16_NP_DTYPE),)
        if self.has_multi_utility and u4_act_arr is not None:
            items = items + (u4_act_arr[idx],)
        return fast_put_tuple(items, device)

    def _host_v_fields(self) -> tuple[tuple[np.ndarray, bool], ...]:
        """Return `(host_arr, is_bf16_u16)` tuples in exact `self._dev_cache` order."""
        if self.packed_tok_pub:
            assert self.v_tok_tile is not None and self.v_tok_meta is not None
            fields: list[tuple[np.ndarray, bool]] = [
                (self.v_tok_tile, False),
                (self.v_tok_meta, True),
                (self.v_priv_ex, True),
                (self.v_events, False),
                (self.v_ev_lens, False),
                (self.v_ch_desc, False),
                (self.v_ret, False),
                (self.v_rk4, False),
            ]
        else:
            fields = [
                (self.v_tok_pub, True),
                (self.v_priv_ex, True),
                (self.v_events, False),
                (self.v_ev_lens, False),
                (self.v_ch_desc, False),
                (self.v_ret, False),
                (self.v_rk4, False),
            ]
        if self.has_tok_ext:
            assert self.v_tok_ext is not None
            fields.append((self.v_tok_ext, True))
        if self.has_cand_feat:
            assert self.v_ch_cf is not None
            fields.append((self.v_ch_cf, True))
        if self.has_multi_utility:
            assert self.v_u4_act is not None
            fields.append((self.v_u4_act, False))
        return tuple(fields)

    def _ensure_sync_stage_bufs(
        self,
        fields: tuple[tuple[np.ndarray, bool], ...],
    ) -> tuple[tuple[np.ndarray, ...], np.ndarray, int]:
        """Lazily allocate prefaulted `[max_b, 64, *tail]` host staging buffers for batched delta sync."""
        bufs = self._sync_stage_bufs
        starts = self._sync_stage_starts
        max_b = self._sync_stage_max_bucket
        if bufs is not None and starts is not None and len(bufs) == len(fields) and max_b > 0:
            return bufs, starts, max_b
        max_b = min(320, self._n_v_blocks)
        new_bufs: list[np.ndarray] = []
        for arr, _is_bf16 in fields:
            b = np.zeros((max_b, 64) + arr.shape[1:], dtype=arr.dtype)
            _prefault_zero(b)
            new_bufs.append(b)
        new_starts = np.zeros((max_b,), dtype=np.int32)
        _prefault_zero(new_starts)
        bufs_t = tuple(new_bufs)
        self._sync_stage_bufs = bufs_t
        self._sync_stage_starts = new_starts
        self._sync_stage_max_bucket = max_b
        return bufs_t, new_starts, max_b

    def sync_verified_to_device(self, device: jax.Device) -> tuple[jax.Array, ...]:
        """Keep fixed-shape `[cap, ...]` verified training ring (`v_*` ONLY) resident in TPU HBM.

        Uses coalesced bucketed 64-row block-scatter (`_block_size == 64`) or fixed-chunk donated
        in-place `dynamic_update_slice_in_dim` so XLA never recompiles as `v_fill` grows and only
        newly committed training entries traverse PCIe. Held-out calibration ring `u_*` is never
        mixed into `_dev_cache`.
        """
        is_cpu = device.platform == "cpu"

        def _put_safe(vals: tuple[Any, ...]) -> tuple[jax.Array, ...]:
            return fast_put_tuple(vals, device, is_cpu=is_cpu)

        if (self._block_size == 64) and (self._v_dirty_count > 0) and (not self._v_dirty_blocks):
            start_d = int(self._v_dirty_start) % self.cap
            cnt_d = min(int(self._v_dirty_count), self.cap)
            spans_compat: tuple[tuple[int, int], ...] = (
                ((start_d, start_d + cnt_d),)
                if (start_d + cnt_d <= self.cap)
                else ((start_d, self.cap), (0, (start_d + cnt_d) - self.cap))
            )
            for s_lo, s_hi in spans_compat:
                for b_id in range(s_lo // 64, (s_hi + 63) // 64):
                    self._v_dirty_blocks.add(b_id)

        fields = self._host_v_fields()
        n_fields = len(fields)
        need_full = (
            self._dev_cache is None
            or self._dev_cache_device != device
            or len(self._dev_cache) != n_fields
            or self._v_dirty_count >= self.cap
            or (self._block_size == 64 and len(self._v_dirty_blocks) >= self._n_v_blocks)
        )
        if need_full:
            full_vals: tuple[Any, ...] = tuple(
                arr.view(_BF16_NP_DTYPE) if is_bf16 else arr for arr, is_bf16 in fields
            )
            d = _put_safe(full_vals)
            if (not is_cpu) and (not self.packed_tok_pub) and (self._block_size == 64):
                d = (get_pin_tok_3d_jit(device)(d[0]),) + d[1:]
            self._dev_cache = tuple(d)
            self._dev_cache_ver = self.v_committed_total
            self._dev_cache_device = device
            self._v_dirty_blocks.clear()
            self._v_dirty_count = 0
            self._v_dirty_start = self.v_ptr
            self._sync_full_count += 1
            return self._dev_cache

        if (
            (not self._v_dirty_blocks)
            and self._v_dirty_count == 0
            and self._dev_cache_ver == self.v_committed_total
        ):
            cur_dev = self._dev_cache
            assert cur_dev is not None
            return cur_dev

        ring = self._dev_cache
        assert ring is not None
        self._dev_cache = None

        if self._block_size == 64:
            dirty_ids = sorted(self._v_dirty_blocks)
            if dirty_ids:
                stage_bufs, starts_buf, max_b = self._ensure_sync_stage_bufs(fields)
                upd_blocks_jit = get_tv_ring_update_blocks_jit(
                    device, n_fields, pin_tok0_3d=(not self.packed_tok_pub)
                )
                n_blks = self._n_v_blocks
                src_blks = tuple(
                    src_arr.reshape((n_blks, 64) + src_arr.shape[1:]) for src_arr, _ in fields
                )
                n_dirty = len(dirty_ids)
                off = 0
                while off < n_dirty:
                    if not is_cpu and any(
                        hasattr(x, "is_ready") and not x.is_ready() for x in ring
                    ):
                        jax.block_until_ready(ring)
                    rem = n_dirty - off
                    if rem >= max_b:
                        bucket = max_b
                    else:
                        bucket = next(
                            (b for b in _TV_SYNC_BUCKETS if b >= rem and b < max_b),
                            max_b,
                        )
                    take = min(rem, bucket)
                    batch_ids = dirty_ids[off : off + take]
                    runs: list[tuple[int, int]] = []
                    r0 = batch_ids[0]
                    rlen = 1
                    for b_cur in batch_ids[1:]:
                        if b_cur == r0 + rlen:
                            rlen += 1
                        else:
                            runs.append((r0, rlen))
                            r0 = b_cur
                            rlen = 1
                    runs.append((r0, rlen))
                    for src_blk, dst_buf in zip(src_blks, stage_bufs, strict=True):
                        pos = 0
                        for b0, rl in runs:
                            dst_buf[pos : pos + rl] = src_blk[b0 : b0 + rl]
                            pos += rl
                    for j, b_id in enumerate(batch_ids):
                        starts_buf[j] = b_id * 64
                    if take < bucket:
                        starts_buf[take:bucket] = 0
                    put_items: tuple[Any, ...] = tuple(
                        dst_buf[:bucket].view(_BF16_NP_DTYPE) if is_bf16 else dst_buf[:bucket]
                        for (_src, is_bf16), dst_buf in zip(fields, stage_bufs, strict=True)
                    ) + (starts_buf[:bucket], np.int32(take))
                    dev_items = _put_safe(put_items)
                    ring = upd_blocks_jit(
                        ring,
                        dev_items[:n_fields],
                        dev_items[n_fields],
                        dev_items[n_fields + 1],
                    )
                    self._sync_delta_chunks += take
                    self._sync_delta_calls += 1
                    off += take
            self._v_dirty_blocks.clear()
        else:
            chunk = self._sync_chunk
            upd_jit = (
                _tv_ring_update_chunk_packed_jit
                if self.packed_tok_pub
                else _tv_ring_update_chunk_jit
            )

            def _push_chunk_at(p: int) -> None:
                nonlocal ring
                sl = slice(p, p + chunk)
                chunk_vals: tuple[Any, ...] = tuple(arr[sl] for arr, _ in fields)
                c_raw_p = _put_safe(chunk_vals + (np.int32(p),))
                ring = upd_jit(ring, c_raw_p[:n_fields], c_raw_p[n_fields])
                self._sync_delta_chunks += 1

            start = self._v_dirty_start
            cnt = self._v_dirty_count
            spans: list[tuple[int, int]] = []
            if start + cnt <= self.cap:
                spans.append((start, start + cnt))
            else:
                spans.append((start, self.cap))
                rem_u = (start + cnt) - self.cap
                if rem_u > 0:
                    spans.append((0, rem_u))
            for s_lo, s_hi in spans:
                cur = s_lo
                while cur < s_hi:
                    p = min(cur, self.cap - chunk)
                    _push_chunk_at(p)
                    cur = p + chunk

        self._dev_cache = ring
        self._dev_cache_ver = self.v_committed_total
        self._v_dirty_count = 0
        self._v_dirty_start = self.v_ptr
        return self._dev_cache

    def sample_train_batch(self, batch_size: int, device: jax.Device):
        idx = self.rng.integers(0, self.v_fill, size=batch_size)
        return self._put_indices(
            idx,
            self.v_tok_pub,
            self.v_priv_ex,
            self.v_events,
            self.v_ev_lens,
            self.v_ch_desc,
            self.v_ret,
            self.v_rk4,
            device,
            self.v_tok_ext,
            self.v_ch_cf,
            self.v_u4_act,
        )

    def sample_train_batch_split(self, batch_size: int, device: jax.Device):
        """Sample split-stem (tok_pub_bf16 | (tok_tile_u32, tok_meta_bf16), priv_ex_bf16, ...) training batch."""
        idx = self.rng.integers(0, self.v_fill, size=batch_size)
        v_tok: np.ndarray | tuple[np.ndarray, np.ndarray] = (
            (self.v_tok_tile, self.v_tok_meta)  # type: ignore[assignment]
            if self.packed_tok_pub
            else self.v_tok_pub
        )
        return self._put_indices_split(
            idx,
            v_tok,
            self.v_priv_ex,
            self.v_events,
            self.v_ev_lens,
            self.v_ch_desc,
            self.v_ret,
            self.v_rk4,
            device,
            self.v_tok_ext,
            self.v_ch_cf,
            self.v_u4_act,
        )

    def sample_uniform_eval_batch(self, batch_size: int, device: jax.Device):
        replace = self.u_fill < batch_size
        idx = self.rng.choice(self.u_fill, size=batch_size, replace=replace)
        return self._put_indices(
            idx,
            self.u_tok_pub,
            self.u_priv_ex,
            self.u_events,
            self.u_ev_lens,
            self.u_ch_desc,
            self.u_ret,
            self.u_rk4,
            device,
            self.u_tok_ext,
            self.u_ch_cf,
            self.u_u4_act,
        )

    def sample_uniform_eval_batch_split(self, batch_size: int, device: jax.Device):
        """Sample split-stem uniform held-out EMA eval batch with zero concat."""
        replace = self.u_fill < batch_size
        idx = self.rng.choice(self.u_fill, size=batch_size, replace=replace)
        u_tok: np.ndarray | tuple[np.ndarray, np.ndarray] = (
            (self.u_tok_tile, self.u_tok_meta)  # type: ignore[assignment]
            if self.packed_tok_pub
            else self.u_tok_pub
        )
        return self._put_indices_split(
            idx,
            u_tok,
            self.u_priv_ex,
            self.u_events,
            self.u_ev_lens,
            self.u_ch_desc,
            self.u_ret,
            self.u_rk4,
            device,
            self.u_tok_ext,
            self.u_ch_cf,
            self.u_u4_act,
        )
