"""TerminalVerifiedRing device gather and sampling mixin."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .host_put import (
    _BF16_NP_DTYPE,
    _tv_ring_update_chunk_jit,
    _tv_ring_update_chunk_packed_jit,
    fast_put_tuple,
)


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

    def sync_verified_to_device(self, device: jax.Device) -> tuple[jax.Array, ...]:
        """Keep fixed-shape `[cap, ...]` verified training ring (`v_*` ONLY) resident in TPU HBM.

        Uses fixed-chunk (`min(512, cap)`, ~4.3 MB/gen) donated in-place `dynamic_update_slice_in_dim`
        so XLA never recompiles as `v_fill` grows and only newly committed training entries traverse
        PCIe. Held-out calibration ring `u_*` is never mixed into `_dev_cache`.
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

        need_full = (
            self._dev_cache is None
            or self._dev_cache_device != device
            or self._v_dirty_count >= self.cap
            or (self._block_size == 64 and len(self._v_dirty_blocks) >= self._n_v_blocks)
        )
        if need_full:
            if self.packed_tok_pub:
                assert self.v_tok_tile is not None and self.v_tok_meta is not None
                full_vals: tuple[Any, ...] = (
                    self.v_tok_tile,
                    self.v_tok_meta.view(_BF16_NP_DTYPE),
                    self.v_priv_ex.view(_BF16_NP_DTYPE),
                    self.v_events,
                    self.v_ev_lens,
                    self.v_ch_desc,
                    self.v_ret,
                    self.v_rk4,
                )
            else:
                full_vals = (
                    self.v_tok_pub.view(_BF16_NP_DTYPE),
                    self.v_priv_ex.view(_BF16_NP_DTYPE),
                    self.v_events,
                    self.v_ev_lens,
                    self.v_ch_desc,
                    self.v_ret,
                    self.v_rk4,
                )
            if self.has_tok_ext:
                assert self.v_tok_ext is not None
                full_vals = full_vals + (self.v_tok_ext.view(_BF16_NP_DTYPE),)
            if self.has_cand_feat:
                assert self.v_ch_cf is not None
                full_vals = full_vals + (self.v_ch_cf.view(_BF16_NP_DTYPE),)
            if self.has_multi_utility:
                assert self.v_u4_act is not None
                full_vals = full_vals + (self.v_u4_act,)
            d = _put_safe(full_vals)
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

        # Delta sync ONLY newly committed training blocks in fixed `chunk`-sized slices (0 recompiles!)
        chunk = self._sync_chunk
        ring = self._dev_cache
        assert ring is not None
        base_fields = 8 if self.packed_tok_pub else 7
        n_fields = (
            base_fields
            + int(self.has_tok_ext)
            + int(self.has_cand_feat)
            + int(self.has_multi_utility)
        )
        upd_jit = (
            _tv_ring_update_chunk_packed_jit if self.packed_tok_pub else _tv_ring_update_chunk_jit
        )

        def _push_chunk_at(p: int) -> None:
            nonlocal ring
            sl = slice(p, p + chunk)
            if self.packed_tok_pub:
                assert self.v_tok_tile is not None and self.v_tok_meta is not None
                chunk_vals: tuple[Any, ...] = (
                    self.v_tok_tile[sl],
                    self.v_tok_meta[sl],
                    self.v_priv_ex[sl],
                    self.v_events[sl],
                    self.v_ev_lens[sl],
                    self.v_ch_desc[sl],
                    self.v_ret[sl],
                    self.v_rk4[sl],
                )
            else:
                chunk_vals = (
                    self.v_tok_pub[sl],
                    self.v_priv_ex[sl],
                    self.v_events[sl],
                    self.v_ev_lens[sl],
                    self.v_ch_desc[sl],
                    self.v_ret[sl],
                    self.v_rk4[sl],
                )
            if self.has_tok_ext:
                assert self.v_tok_ext is not None
                chunk_vals = chunk_vals + (self.v_tok_ext[sl],)
            if self.has_cand_feat:
                assert self.v_ch_cf is not None
                chunk_vals = chunk_vals + (self.v_ch_cf[sl],)
            if self.has_multi_utility:
                assert self.v_u4_act is not None
                chunk_vals = chunk_vals + (self.v_u4_act[sl],)
            c_raw_p = _put_safe(chunk_vals + (np.int32(p),))
            ring = upd_jit(ring, c_raw_p[:n_fields], c_raw_p[n_fields])
            self._sync_delta_chunks += 1

        if self._block_size == 64:
            for b_id in sorted(self._v_dirty_blocks):
                _push_chunk_at(b_id * 64)
            self._v_dirty_blocks.clear()
        else:
            start = self._v_dirty_start
            cnt = self._v_dirty_count
            spans: list[tuple[int, int]] = []
            if start + cnt <= self.cap:
                spans.append((start, start + cnt))
            else:
                spans.append((start, self.cap))
                rem = (start + cnt) - self.cap
                if rem > 0:
                    spans.append((0, rem))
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
