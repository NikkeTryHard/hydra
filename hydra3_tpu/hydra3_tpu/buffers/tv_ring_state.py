"""TerminalVerifiedRing pool growth and NPZ state persistence mixin."""

from __future__ import annotations

from typing import Any

import numpy as np


class _TvRingStateMixin:
    """Pool growth and state-persistence methods for TerminalVerifiedRing."""

    def _bind_cpp_bridge_pool(self) -> None:
        if self._cpp_bridge is None:
            return
        if self.packed_tok_pub:
            assert self._pool_tok_tile is not None and self._pool_tok_meta is not None
            check_arrs: tuple[np.ndarray | None, ...] = (
                self._pool_tok_tile,
                self._pool_tok_meta,
                self._pool_priv_ex,
                self._pool_events,
                self._pool_ev_lens,
                self._pool_ch_desc,
                self._pool_seat,
                self._pool_u4_act,
                self._pool_tok_ext,
                self._pool_ch_cf,
            )
        else:
            check_arrs = (
                self._pool_tok_pub,
                self._pool_priv_ex,
                self._pool_events,
                self._pool_ev_lens,
                self._pool_ch_desc,
                self._pool_seat,
                self._pool_u4_act,
                self._pool_tok_ext,
                self._pool_ch_cf,
            )
        for arr in check_arrs:
            if arr is not None:
                assert arr.flags.c_contiguous and arr.flags.writeable, (
                    "TvHostRingBridge pending pool array must be writable C-contiguous"
                )
        if self.packed_tok_pub:
            self._cpp_bridge.bind_pending_pool(
                None,
                self._pool_priv_ex,
                self._pool_events,
                self._pool_ev_lens,
                self._pool_ch_desc,
                self._pool_seat,
                pool_weight=None,
                pool_u4=self._pool_u4_act,
                pool_tok_ext=self._pool_tok_ext,
                pool_ch_cand_feat=self._pool_ch_cf,
                pool_tok_tile=self._pool_tok_tile,
                pool_tok_meta=self._pool_tok_meta,
            )
        else:
            self._cpp_bridge.bind_pending_pool(
                self._pool_tok_pub,
                self._pool_priv_ex,
                self._pool_events,
                self._pool_ev_lens,
                self._pool_ch_desc,
                self._pool_seat,
                pool_weight=None,
                pool_u4=self._pool_u4_act,
                pool_tok_ext=self._pool_tok_ext,
                pool_ch_cand_feat=self._pool_ch_cf,
            )
        self._bound_bridge = self._cpp_bridge
        self._bridge_pool_bound = True

    def _enable_multi_utility(self) -> None:
        """Lazily allocate per-entry `[N, 4]` float32 `u4_act` storage (0 RAM when off)."""
        if self.has_multi_utility:
            return
        self.has_multi_utility = True
        self._pool_u4_act = np.array(
            np.broadcast_to(self.u4[None, :], (self._pool_cap, 4)),
            dtype=np.float32,
            order="C",
            copy=True,
        )
        self.v_u4_act = np.array(
            np.broadcast_to(self.u4[None, :], (self.cap, 4)),
            dtype=np.float32,
            order="C",
            copy=True,
        )
        self.u_u4_act = np.array(
            np.broadcast_to(self.u4[None, :], (self.unif_cap, 4)),
            dtype=np.float32,
            order="C",
            copy=True,
        )
        self._dev_cache = None
        self._v_dirty_blocks.clear()
        self._v_dirty_count = self.v_fill
        self._v_dirty_start = 0
        self._bind_cpp_bridge_pool()
        self._bind_cpp_bridge_rings()

    def _grow_pool(self, min_extra: int) -> None:
        old_cap = self._pool_cap
        new_cap = max(old_cap * 2, old_cap + min_extra + 256)
        pad = new_cap - old_cap

        def _extend(a: np.ndarray) -> np.ndarray:
            ext = np.zeros((pad,) + a.shape[1:], dtype=a.dtype)
            return np.concatenate([a, ext], axis=0)

        if self.packed_tok_pub:
            assert self._pool_tok_tile is not None and self._pool_tok_meta is not None
            self._pool_tok_tile = _extend(self._pool_tok_tile)
            self._pool_tok_meta = _extend(self._pool_tok_meta)
        else:
            self._pool_tok_pub = _extend(self._pool_tok_pub)
        self._pool_priv_ex = _extend(self._pool_priv_ex)
        self._pool_events = _extend(self._pool_events)
        self._pool_ev_lens = _extend(self._pool_ev_lens)
        self._pool_ch_desc = _extend(self._pool_ch_desc)
        self._pool_seat = _extend(self._pool_seat)
        if self.has_tok_ext:
            assert self._pool_tok_ext is not None
            self._pool_tok_ext = _extend(self._pool_tok_ext)
        if self.has_cand_feat:
            assert self._pool_ch_cf is not None
            self._pool_ch_cf = _extend(self._pool_ch_cf)
        if self.has_multi_utility:
            assert self._pool_u4_act is not None
            ext_u4 = np.array(
                np.broadcast_to(self.u4[None, :], (pad, 4)),
                dtype=np.float32,
                order="C",
                copy=True,
            )
            self._pool_u4_act = np.ascontiguousarray(
                np.concatenate([self._pool_u4_act, ext_u4], axis=0), dtype=np.float32
            )
        new_stack = np.empty((new_cap,), dtype=np.int32)
        if self._free_top > 0:
            new_stack[: self._free_top] = self._free_stack[: self._free_top]
        new_stack[self._free_top : self._free_top + pad] = np.arange(
            new_cap - 1, old_cap - 1, -1, dtype=np.int32
        )
        self._free_stack = new_stack
        self._free_top += pad
        self._pool_cap = new_cap
        self._bind_cpp_bridge_pool()

    def save_state_npz(self, path: str | Any) -> None:
        """Persist verified `train_ring (v_*)` & `calib_ring (u_*)` atomically with fsync for preemption-proof resume."""
        import os
        from pathlib import Path

        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}.npz")
        vf = int(self.v_fill)
        uf = int(self.u_fill)
        try:
            with tmp.open("wb") as fh:
                save_kw: dict[str, np.ndarray] = {
                    "v_priv_ex": self.v_priv_ex[:vf],
                    "v_events": self.v_events[:vf],
                    "v_ev_lens": self.v_ev_lens[:vf],
                    "v_ch_desc": self.v_ch_desc[:vf],
                    "v_ret": self.v_ret[:vf],
                    "v_rk4": self.v_rk4[:vf],
                    "u_priv_ex": self.u_priv_ex[:uf],
                    "u_events": self.u_events[:uf],
                    "u_ev_lens": self.u_ev_lens[:uf],
                    "u_ch_desc": self.u_ch_desc[:uf],
                    "u_ret": self.u_ret[:uf],
                    "u_rk4": self.u_rk4[:uf],
                    "meta": np.array(
                        [
                            self.v_fill,
                            self.v_ptr,
                            self.v_committed_total,
                            self.u_fill,
                            self.u_ptr,
                            self.u_committed_total,
                            self.verified_total,
                            self.wire_version,
                            int(self.packed_tok_pub),
                        ],
                        dtype=np.int64,
                    ),
                }
                if self.packed_tok_pub:
                    assert (
                        self.v_tok_tile is not None
                        and self.v_tok_meta is not None
                        and self.u_tok_tile is not None
                        and self.u_tok_meta is not None
                    )
                    save_kw["v_tok_tile"] = self.v_tok_tile[:vf]
                    save_kw["v_tok_meta"] = self.v_tok_meta[:vf]
                    save_kw["u_tok_tile"] = self.u_tok_tile[:uf]
                    save_kw["u_tok_meta"] = self.u_tok_meta[:uf]
                else:
                    save_kw["v_tok_pub"] = self.v_tok_pub[:vf]
                    save_kw["u_tok_pub"] = self.u_tok_pub[:uf]
                if self.has_tok_ext:
                    assert self.v_tok_ext is not None and self.u_tok_ext is not None
                    save_kw["v_tok_ext"] = self.v_tok_ext[:vf]
                    save_kw["u_tok_ext"] = self.u_tok_ext[:uf]
                if self.has_cand_feat:
                    assert self.v_ch_cf is not None and self.u_ch_cf is not None
                    save_kw["v_ch_cf"] = self.v_ch_cf[:vf]
                    save_kw["u_ch_cf"] = self.u_ch_cf[:uf]
                if self.has_multi_utility:
                    assert self.v_u4_act is not None and self.u_u4_act is not None
                    save_kw["v_u4_act"] = self.v_u4_act[:vf]
                    save_kw["u_u4_act"] = self.u_u4_act[:uf]
                if self._block_size == 64:
                    save_kw["v_blk_order"] = self._v_blk_order
                    save_kw["v_blk_state"] = np.array(
                        [self._v_blk_cursor, self._v_blk_off], dtype=np.int64
                    )
                np.savez_compressed(fh, **save_kw)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, dst)
            try:
                dir_fd = os.open(str(dst.parent), os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError:
                pass
        except BaseException:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            raise

    def _reset_rings_on_load_fail(self) -> None:
        """Reset host/device ring state and block-shuffle metadata cleanly on incompatible load."""
        self.v_fill = 0
        self.v_ptr = 0
        self.u_fill = 0
        self.u_ptr = 0
        self._dev_cache = None
        self._v_dirty_count = 0
        self._v_dirty_start = 0
        self._v_dirty_blocks.clear()
        if self._block_size == 64:
            self._v_blk_order = np.arange(self._n_v_blocks, dtype=np.int32)
            self._v_blk_cursor = 0
            self._v_blk_off = 0
            self._v_blk_is_shuffled = False

    def load_state_npz(self, path: str | Any) -> bool:
        """Restore verified `train_ring (v_*)` & `calib_ring (u_*)` after preemption.

        Guards cleanly against wire-width upgrades (e.g. legacy `[39, 96]` / `[39, 8]` ->
        `[39, 112]` / `[39, 16]`): resets rings cleanly and returns False instead of crashing
        or contaminating new-wire critic batches with zero-padded stale features.
        """
        with np.load(str(path), allow_pickle=False) as z:
            meta = z["meta"]
            saved_packed = (
                bool(int(meta[8]))
                if len(meta) >= 9
                else (("v_tok_tile" in z.files) or ("u_tok_tile" in z.files))
            )
            if saved_packed != self.packed_tok_pub:
                print(
                    f"[TV-RING WARN] Skipping incompatible {path} "
                    f"(saved packed_tok_pub={saved_packed} != expected {self.packed_tok_pub}); "
                    "resetting TV rings cleanly.",
                    flush=True,
                )
                self._reset_rings_on_load_fail()
                return False
            vf = min(int(meta[0]), self.cap, int(z["v_ret"].shape[0]))
            uf = min(int(meta[3]), self.unif_cap, int(z["u_ret"].shape[0]))
            exp_checks: list[tuple[str, tuple[int, ...], bool]] = [
                ("v_priv_ex", self.v_priv_ex.shape[1:], vf > 0),
                ("v_events", self.v_events.shape[1:], vf > 0),
                ("v_ch_desc", self.v_ch_desc.shape[1:], vf > 0),
                ("v_rk4", self.v_rk4.shape[1:], vf > 0),
                ("u_priv_ex", self.u_priv_ex.shape[1:], uf > 0),
                ("u_events", self.u_events.shape[1:], uf > 0),
                ("u_ch_desc", self.u_ch_desc.shape[1:], uf > 0),
                ("u_rk4", self.u_rk4.shape[1:], uf > 0),
            ]
            if self.packed_tok_pub:
                assert (
                    self.v_tok_tile is not None
                    and self.v_tok_meta is not None
                    and self.u_tok_tile is not None
                    and self.u_tok_meta is not None
                )
                exp_checks.extend(
                    [
                        ("v_tok_tile", self.v_tok_tile.shape[1:], vf > 0),
                        ("v_tok_meta", self.v_tok_meta.shape[1:], vf > 0),
                        ("u_tok_tile", self.u_tok_tile.shape[1:], uf > 0),
                        ("u_tok_meta", self.u_tok_meta.shape[1:], uf > 0),
                    ]
                )
            else:
                exp_checks.extend(
                    [
                        ("v_tok_pub", self.v_tok_pub.shape[1:], vf > 0),
                        ("u_tok_pub", self.u_tok_pub.shape[1:], uf > 0),
                    ]
                )
            if self.has_tok_ext:
                assert self.v_tok_ext is not None and self.u_tok_ext is not None
                exp_checks.extend(
                    [
                        ("v_tok_ext", self.v_tok_ext.shape[1:], vf > 0),
                        ("u_tok_ext", self.u_tok_ext.shape[1:], uf > 0),
                    ]
                )
            if self.has_cand_feat:
                assert self.v_ch_cf is not None and self.u_ch_cf is not None
                exp_checks.extend(
                    [
                        ("v_ch_cf", self.v_ch_cf.shape[1:], vf > 0),
                        ("u_ch_cf", self.u_ch_cf.shape[1:], uf > 0),
                    ]
                )
            has_saved_v_u4 = "v_u4_act" in z.files
            has_saved_u_u4 = "u_u4_act" in z.files
            if has_saved_v_u4 and vf > 0:
                exp_checks.append(("v_u4_act", (4,), True))
            if has_saved_u_u4 and uf > 0:
                exp_checks.append(("u_u4_act", (4,), True))
            for key_name, exp_tail, need_check in exp_checks:
                if not need_check:
                    continue
                if key_name not in z.files:
                    print(
                        f"[TV-RING WARN] Skipping incompatible {path} (missing {key_name!r} "
                        f"for wire_version={self.wire_version}); resetting TV rings cleanly.",
                        flush=True,
                    )
                    self._reset_rings_on_load_fail()
                    return False
                got_tail = tuple(int(d) for d in z[key_name].shape[1:])
                if got_tail != exp_tail:
                    print(
                        f"[TV-RING WARN] Skipping incompatible {path} ({key_name} tail "
                        f"{got_tail} != expected {exp_tail}, e.g. 96->112 or v6->v7 wire upgrade); "
                        "resetting TV rings cleanly.",
                        flush=True,
                    )
                    self._reset_rings_on_load_fail()
                    return False
            if (has_saved_v_u4 or has_saved_u_u4) and (not self.has_multi_utility):
                self._enable_multi_utility()
            u4_f32 = np.asarray(self.u4, dtype=np.float32).reshape(4)
            repriced_v = 0
            repriced_u = 0
            if vf > 0:
                if self.packed_tok_pub:
                    assert self.v_tok_tile is not None and self.v_tok_meta is not None
                    self.v_tok_tile[:vf] = z["v_tok_tile"][:vf]
                    self.v_tok_meta[:vf] = z["v_tok_meta"][:vf]
                else:
                    self.v_tok_pub[:vf] = z["v_tok_pub"][:vf]
                self.v_priv_ex[:vf] = z["v_priv_ex"][:vf]
                self.v_events[:vf] = z["v_events"][:vf]
                self.v_ev_lens[:vf] = z["v_ev_lens"][:vf]
                self.v_ch_desc[:vf] = z["v_ch_desc"][:vf]
                self.v_ret[:vf] = z["v_ret"][:vf]
                self.v_rk4[:vf] = z["v_rk4"][:vf]
                if self.has_tok_ext:
                    assert self.v_tok_ext is not None
                    self.v_tok_ext[:vf] = z["v_tok_ext"][:vf]
                if self.has_cand_feat:
                    assert self.v_ch_cf is not None
                    self.v_ch_cf[:vf] = z["v_ch_cf"][:vf]
                if self.has_multi_utility:
                    assert self.v_u4_act is not None
                    if has_saved_v_u4:
                        self.v_u4_act[:vf] = np.asarray(z["v_u4_act"][:vf], dtype=np.float32)
                    else:
                        self.v_u4_act[:vf] = u4_f32[None, :]
                v_rk0 = self.v_rk4[:vf, 0, :]
                v_valid = np.all(np.isfinite(v_rk0), axis=-1) & (
                    np.abs(v_rk0.sum(axis=-1) - np.float32(1.0)) < np.float32(1e-3)
                )
                if bool(np.any(v_valid)):
                    if has_saved_v_u4 and self.v_u4_act is not None:
                        new_v_ret = np.sum(v_rk0 * self.v_u4_act[:vf], axis=-1).astype(np.float32)
                    else:
                        new_v_ret = np.asarray(v_rk0 @ u4_f32, dtype=np.float32)
                    changed_v = v_valid & (
                        ~np.isclose(self.v_ret[:vf], new_v_ret, rtol=0.0, atol=1e-6)
                    )
                    if bool(np.any(changed_v)):
                        repriced_v = int(np.count_nonzero(changed_v))
                        self.v_ret[:vf] = np.where(v_valid, new_v_ret, self.v_ret[:vf]).astype(
                            np.float32, copy=False
                        )
            if uf > 0:
                if self.packed_tok_pub:
                    assert self.u_tok_tile is not None and self.u_tok_meta is not None
                    self.u_tok_tile[:uf] = z["u_tok_tile"][:uf]
                    self.u_tok_meta[:uf] = z["u_tok_meta"][:uf]
                else:
                    self.u_tok_pub[:uf] = z["u_tok_pub"][:uf]
                self.u_priv_ex[:uf] = z["u_priv_ex"][:uf]
                self.u_events[:uf] = z["u_events"][:uf]
                self.u_ev_lens[:uf] = z["u_ev_lens"][:uf]
                self.u_ch_desc[:uf] = z["u_ch_desc"][:uf]
                self.u_ret[:uf] = z["u_ret"][:uf]
                self.u_rk4[:uf] = z["u_rk4"][:uf]
                if self.has_tok_ext:
                    assert self.u_tok_ext is not None
                    self.u_tok_ext[:uf] = z["u_tok_ext"][:uf]
                if self.has_cand_feat:
                    assert self.u_ch_cf is not None
                    self.u_ch_cf[:uf] = z["u_ch_cf"][:uf]
                if self.has_multi_utility:
                    assert self.u_u4_act is not None
                    if has_saved_u_u4:
                        self.u_u4_act[:uf] = np.asarray(z["u_u4_act"][:uf], dtype=np.float32)
                    else:
                        self.u_u4_act[:uf] = u4_f32[None, :]
                u_rk0 = self.u_rk4[:uf, 0, :]
                u_valid = np.all(np.isfinite(u_rk0), axis=-1) & (
                    np.abs(u_rk0.sum(axis=-1) - np.float32(1.0)) < np.float32(1e-3)
                )
                if bool(np.any(u_valid)):
                    if has_saved_u_u4 and self.u_u4_act is not None:
                        new_u_ret = np.sum(u_rk0 * self.u_u4_act[:uf], axis=-1).astype(np.float32)
                    else:
                        new_u_ret = np.asarray(u_rk0 @ u4_f32, dtype=np.float32)
                    changed_u = u_valid & (
                        ~np.isclose(self.u_ret[:uf], new_u_ret, rtol=0.0, atol=1e-6)
                    )
                    if bool(np.any(changed_u)):
                        repriced_u = int(np.count_nonzero(changed_u))
                        self.u_ret[:uf] = np.where(u_valid, new_u_ret, self.u_ret[:uf]).astype(
                            np.float32, copy=False
                        )
            if repriced_v > 0 or repriced_u > 0:
                print(
                    f"[TV-RING] Repriced {repriced_v}/{vf} train and {repriced_u}/{uf} calib "
                    f"returns from rk4[:, 0, :] @ u4={u4_f32.tolist()} on load of {path}.",
                    flush=True,
                )
            self.v_fill = vf
            self.v_ptr = int(meta[1]) % self.cap
            self.v_committed_total = int(meta[2])
            self.u_fill = uf
            self.u_ptr = int(meta[4]) % self.unif_cap
            if self.u_ptr < self.u_fill < self.unif_cap:
                self.u_ptr = self.u_fill
            self.u_committed_total = int(meta[5])
            self.verified_total = int(meta[6])
            if self._block_size == 64:
                self._v_dirty_blocks.clear()
                if (
                    "v_blk_order" in z.files
                    and z["v_blk_order"].shape == (self._n_v_blocks,)
                    and "v_blk_state" in z.files
                    and z["v_blk_state"].size >= 2
                ):
                    self._v_blk_order = np.asarray(z["v_blk_order"], dtype=np.int32).copy()
                    self._v_blk_cursor = int(z["v_blk_state"][0]) % self._n_v_blocks
                    self._v_blk_off = int(z["v_blk_state"][1]) % 64
                    self._v_blk_is_shuffled = not bool(
                        np.array_equal(
                            self._v_blk_order, np.arange(self._n_v_blocks, dtype=np.int32)
                        )
                    )
                else:
                    self._v_blk_order = np.arange(self._n_v_blocks, dtype=np.int32)
                    self._v_blk_cursor = (self.v_ptr // 64) % self._n_v_blocks
                    self._v_blk_off = self.v_ptr % 64
                    self._v_blk_is_shuffled = False
                    n_full_blks = vf // 64
                    if n_full_blks >= 2:
                        perm_b = self._slot_rng.permutation(n_full_blks)
                        n_shuf = n_full_blks * 64

                        def _shuf_v_arr(arr: np.ndarray) -> None:
                            tail = arr.shape[1:]
                            arr[:n_shuf] = (
                                arr[:n_shuf]
                                .reshape((n_full_blks, 64) + tail)[perm_b]
                                .reshape((n_shuf,) + tail)
                            )

                        if self.packed_tok_pub:
                            assert self.v_tok_tile is not None and self.v_tok_meta is not None
                            _shuf_v_arr(self.v_tok_tile)
                            _shuf_v_arr(self.v_tok_meta)
                        else:
                            _shuf_v_arr(self.v_tok_pub)
                        for v_arr in (
                            self.v_priv_ex,
                            self.v_events,
                            self.v_ev_lens,
                            self.v_ch_desc,
                            self.v_ret,
                            self.v_rk4,
                        ):
                            _shuf_v_arr(v_arr)
                        if self.has_tok_ext and self.v_tok_ext is not None:
                            _shuf_v_arr(self.v_tok_ext)
                        if self.has_cand_feat and self.v_ch_cf is not None:
                            _shuf_v_arr(self.v_ch_cf)
                        if self.has_multi_utility and self.v_u4_act is not None:
                            _shuf_v_arr(self.v_u4_act)
                        if vf >= self.cap:
                            self._v_blk_order = self._slot_rng.permutation(self._n_v_blocks).astype(
                                np.int32
                            )
                            self._v_blk_cursor = 0
                            self._v_blk_off = 0
            self._dev_cache = None
            self._v_dirty_count = vf
            self._v_dirty_start = 0
            return True
