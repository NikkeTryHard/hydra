"""Leaf evaluation and cleanup helpers for Stage-2 rollout waves."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from hydra3_v8.eval_search.host_waves import (
    _slice_flat_boot_views,
    _slice_flat_pub_vpub_views,
)
from hydra3_v8.eval_search.planning import _pick_s2_bucket, _prefetch_d2h


class _RolloutLeafMixin:
    def _scatter_leaf(self, st: dict[str, Any], leaf_u: np.ndarray, lat_f: np.ndarray) -> None:
        if st.get("is_ragged"):
            pair_g = st["pair_g_global"]
            pair_cs = st["pair_cand_slots"]
            n_p = int(pair_g.size)
            if n_p > 0:
                self.u_leaf[pair_g, :, pair_cs] = leaf_u.reshape(n_p, self.k_worlds)
                self.leaf_latched[pair_g, :, pair_cs] = lat_f.reshape(n_p, self.k_worlds)
            return
        sub_idx = st["sub_idx"]
        m_loc = int(st["m_sh"])
        cands = st["cands"]
        cand_slots = st["cand_slots"]
        leaf_3d = leaf_u.reshape(int(sub_idx.size), m_loc, self.k_worlds)
        lat_3d = lat_f.reshape(int(sub_idx.size), m_loc, self.k_worlds)
        v_li, v_si = np.nonzero(cands >= 0)
        if v_li.size > 0:
            self.u_leaf[sub_idx[v_li], :, cand_slots[v_li, v_si]] = leaf_3d[v_li, v_si, :]
            self.leaf_latched[sub_idx[v_li], :, cand_slots[v_li, v_si]] = lat_3d[v_li, v_si, :]

    def _launch_vpub_cleanup_or_eval(self, slot_id: int, st: dict[str, Any]) -> bool:
        import jax

        """Non-blocking Path C4 / SOL-Fix #4 cleanup ply or final V_pub leaf launch."""
        n_lanes = int(st["n_lanes"])
        cleanup_ply = int(st.get("cleanup_ply", 0))
        if (
            cleanup_ply < 3
            and self._step_wave_supports_skip_hero is not False
            and (self.count_nonhero_fn is None or int(self.count_nonhero_fn(slot_id)) > 0)
        ):
            sv_c = self.sp.get_slot_views(slot_id)
            act_c = np.asarray(sv_c["active"][:n_lanes]) > 0
            r_seat_c = np.asarray(sv_c["root_seat"][:n_lanes], dtype=np.int32)
            a_seat_c = np.asarray(sv_c["actor_seat"][:n_lanes], dtype=np.int32)
            nonhero_idx = np.flatnonzero(act_c & (a_seat_c != r_seat_c)).astype(np.int32)
            if nonhero_idx.size > 0:
                if self.kw_style_map is not None:
                    lane_style_c = self.kw_style_map[nonhero_idx % self.k_worlds]
                    all_params_c = [self.actor_params, *self.style_actor_params]
                    sub_specs_c: list[tuple[np.ndarray, int, Any, np.ndarray | None]] = []
                    for s_id_c, p_obj_c in enumerate(all_params_c):
                        sub_c = nonhero_idx[lane_style_c == s_id_c]
                        if sub_c.size == 0:
                            continue
                        b_cs = _pick_s2_bucket(int(sub_c.size), self.s2_buckets)
                        sub_specs_c.append((sub_c, b_cs, p_obj_c, None))
                    st["phase"] = "cleanup"
                    st["cleanup_nonhero_idx"] = nonhero_idx
                    st["fut"] = self._launch_multi_actor_jobs(slot_id, sub_specs_c)
                    return True
                sub_opp_p = st.get("subwave_opp_params", self.actor_params)
                b_c = _pick_s2_bucket(int(nonhero_idx.size), self.s2_buckets)
                fut_c = self._launch_single_style_actor(
                    slot_id,
                    b_c,
                    sub_opp_p,
                    nonhero_idx,
                    ban_rii=None,
                )
                st["phase"] = "cleanup"
                st["cleanup_nonhero_idx"] = nonhero_idx
                st["fut"] = ("indexed", (nonhero_idx, fut_c))
                return True

        sv_f = self.sp.get_slot_views(slot_id)
        open_f = np.asarray(sv_f["active"][:n_lanes]) > 0
        open_idx = np.flatnonzero(open_f).astype(np.int32)
        if open_idx.size == 0:
            leaf_u = np.asarray(sv_f["leaf_util"][:n_lanes], dtype=np.float32).copy()
            lat_f = (np.asarray(sv_f["latched"][:n_lanes]) > 0).copy()
            self._scatter_leaf(st, leaf_u, lat_f)
            return False

        b_vp = _pick_s2_bucket(int(open_idx.size), self.s2_buckets)
        vpub_flat_fn = self.stage2_vpub_flat_jits.get(b_vp)
        if vpub_flat_fn is not None and self.has_pack_pub_idx:
            flat_vp = np.asarray(self.sp.pack_slot_flat_pub_indexed_u32(slot_id, open_idx, b_vp))
            vp_spec = self._stage2_pub_split_specs.get(b_vp)
            if vp_spec is not None:
                assert self.bf16_dtype is not None
                vp_views = _slice_flat_pub_vpub_views(flat_vp, vp_spec, self.bf16_dtype)

                def _run_vp_split() -> Any:
                    dev_vp = jax.device_put(vp_views, self.sharding)
                    fut = vpub_flat_fn(self.vpub_params, *dev_vp)
                    _prefetch_d2h(fut)
                    return fut

                vpub_fut = self._submit_or_run(_run_vp_split)
            else:

                def _run_vp_flat() -> Any:
                    fut = vpub_flat_fn(self.vpub_params, jax.device_put(flat_vp, self.sharding))
                    _prefetch_d2h(fut)
                    return fut

                vpub_fut = self._submit_or_run(_run_vp_flat)
        elif self.stage2_vpub_fn is not None:
            n_o = int(open_idx.size)
            pad_idx = (
                np.concatenate([open_idx, np.zeros((b_vp - n_o,), dtype=np.int32)])
                if n_o < b_vp
                else open_idx
            )
            vp_raw: tuple[np.ndarray, ...] = (
                np.asarray(sv_f["tok_pub_u16"])[pad_idx],
                np.asarray(sv_f["events_u32"])[pad_idx],
                np.asarray(sv_f["event_lens"], dtype=np.int32)[pad_idx],
            )
            if "tok_ext_u16" in sv_f:
                vp_raw = vp_raw + (np.asarray(sv_f["tok_ext_u16"])[pad_idx],)
            stage2_vpub_fn_loc = self.stage2_vpub_fn

            def _run_vp_sv() -> Any:
                vp_dev = jax.device_put(vp_raw, self.sharding)
                fut = stage2_vpub_fn_loc(self.vpub_params, *vp_dev)
                _prefetch_d2h(fut)
                return fut

            vpub_fut = self._submit_or_run(_run_vp_sv)
        else:
            raise RuntimeError(
                "open_leaf_mode='vpub_actor' requires stage2_vpub_flat_jits or stage2_vpub_fn"
            )
        # Defer host metadata copies until after async vpub H2D+TPU is already submitted.
        r_seat_vp = np.asarray(sv_f["root_seat"], dtype=np.int32)[open_idx]
        a_seat_vp = np.asarray(sv_f["actor_seat"], dtype=np.int32)[open_idx]
        rel_seat_vp = ((r_seat_vp - a_seat_vp) & 3).astype(np.int32)
        leaf_u = np.asarray(sv_f["leaf_util"][:n_lanes], dtype=np.float32).copy()
        lat_f = (np.asarray(sv_f["latched"][:n_lanes]) > 0).copy()
        st["phase"] = "vpub"
        st["fut"] = vpub_fut
        st["boot_open_idx"] = open_idx
        st["vpub_rel_seat"] = rel_seat_vp
        st["leaf_u"] = leaf_u
        st["open_f"] = open_f.copy()
        st["lat_f"] = lat_f
        return True

    def _finish_to_boot_or_write(self, slot_id: int, st: dict[str, Any]) -> bool:
        import jax

        n_lanes = int(st["n_lanes"])
        sv_f = self.sp.get_slot_views(slot_id)
        open_f = np.asarray(sv_f["active"][:n_lanes]) > 0
        # 100% latched at depth D: skip leaf evaluation completely (0.00 ms).
        if not bool(np.any(open_f)):
            leaf_u = np.asarray(sv_f["leaf_util"][:n_lanes], dtype=np.float32).copy()
            lat_f = (np.asarray(sv_f["latched"][:n_lanes]) > 0).copy()
            self._scatter_leaf(st, leaf_u, lat_f)
            return False
        if self.open_leaf_mode == "vgrp_only":
            leaf_u = np.asarray(sv_f["leaf_util"][:n_lanes], dtype=np.float32).copy()
            lat_f = (np.asarray(sv_f["latched"][:n_lanes]) > 0).copy()
            if self.vgrp_oracle is None:
                raise RuntimeError(
                    "open_leaf_mode='vgrp_only' requires vgrp_oracle (--vgrp-ckpt); "
                    "refusing to silently return 0.0 on open leaves."
                )
            eval_vgrp_fn = getattr(self.sp, "eval_open_leaves_vgrp", None)
            eval_slot_vgrp_fn = getattr(self.sp, "eval_slot_vgrp_u32", None)
            if eval_vgrp_fn is not None:
                eval_vgrp_fn(slot_id, payoff=self.payoff)
                leaf_u = np.asarray(
                    self.sp.get_slot_views(slot_id)["leaf_util"][:n_lanes], dtype=np.float32
                ).copy()
            elif eval_slot_vgrp_fn is not None:
                v_out = eval_slot_vgrp_fn(slot_id, payoff=self.payoff)
                leaf_u = np.where(open_f, np.asarray(v_out, dtype=np.float32)[:n_lanes], leaf_u)
            elif hasattr(self.vgrp_oracle, "eval_state_bytes") and hasattr(
                self.sp, "get_state_bytes"
            ):
                r_seats = np.asarray(sv_f["root_seat"][:n_lanes], dtype=np.int32)
                for lane_i in np.flatnonzero(open_f).tolist():
                    sb_l = self.sp.get_state_bytes(slot_id, lane_i)
                    ev_l = self.vgrp_oracle.eval_state_bytes(sb_l, payoff=self.payoff)
                    leaf_u[lane_i] = float(ev_l["util"][int(r_seats[lane_i]) & 3])
            else:
                raise RuntimeError(
                    "open_leaf_mode='vgrp_only' requires BeliefSearchPool.eval_open_leaves_vgrp "
                    "or vgrp_oracle.eval_state_bytes + get_state_bytes."
                )
            self._scatter_leaf(st, leaf_u, lat_f)
            return False

        if self.open_leaf_mode == "vpub_actor":
            st["cleanup_ply"] = 0
            return self._launch_vpub_cleanup_or_eval(slot_id, st)

        if self.stage2_boot_fn is None and not self.stage2_boot_flat_jits:
            raise RuntimeError(
                f"open_leaf_mode={self.open_leaf_mode!r} requires PrivQ boot evaluator"
            )
        self.sp.encode_open_leaves_priv(slot_id)
        orig_bucket = int(st["bucket"])
        open_idx = np.flatnonzero(open_f).astype(np.int32)
        b_boot = (
            _pick_s2_bucket(int(open_idx.size), self.s2_buckets)
            if self.compact_active_lanes
            else orig_bucket
        )
        use_compacted_boot = self.compact_active_lanes and (b_boot < orig_bucket)

        def _make_flat_boot_runner(
            boot_flat_fn_loc: Callable[..., Any], b_loc: int, flat_b_np: np.ndarray
        ) -> Callable[[], Any]:
            b_spec = self._stage2_boot_split_specs.get(b_loc)
            if b_spec is not None:
                assert self.bf16_dtype is not None
                b_views = _slice_flat_boot_views(flat_b_np, b_spec, self.bf16_dtype)

                def _run_boot_split() -> Any:
                    dev_b = jax.device_put(b_views, self.sharding)
                    fut = boot_flat_fn_loc(self.privq_boot_params, *dev_b)
                    _prefetch_d2h(fut)
                    return fut

                return _run_boot_split

            def _run_boot_flat() -> Any:
                fut = boot_flat_fn_loc(
                    self.privq_boot_params, jax.device_put(flat_b_np, self.sharding)
                )
                _prefetch_d2h(fut)
                return fut

            return _run_boot_flat

        boot_open_idx: np.ndarray | None = None
        boot_fut: Any = None
        if use_compacted_boot:
            boot_flat_fn = self.stage2_boot_flat_jits.get(b_boot)
            if boot_flat_fn is not None and self.has_pack_boot_idx:
                flat_b = np.asarray(
                    self.sp.pack_slot_flat_boot_indexed_u32(slot_id, open_idx, b_boot)
                )
                boot_fut = self._submit_or_run(_make_flat_boot_runner(boot_flat_fn, b_boot, flat_b))
                boot_open_idx = open_idx
            elif boot_flat_fn is None:
                assert self.stage2_boot_fn is not None
                sv_f = self.sp.get_slot_views(slot_id)
                n_o = int(open_idx.size)
                pad_idx = (
                    np.concatenate([open_idx, np.zeros((b_boot - n_o,), dtype=np.int32)])
                    if n_o < b_boot
                    else open_idx
                )
                rel_hero = (
                    np.asarray(sv_f["root_seat"], dtype=np.int32)[pad_idx]
                    - np.asarray(sv_f["actor_seat"], dtype=np.int32)[pad_idx]
                ) & 3
                boot_raw_c: tuple[np.ndarray, ...] = (
                    np.asarray(sv_f["tok_pub_u16"])[pad_idx],
                    np.asarray(sv_f["priv_extra_u16"])[pad_idx],
                    np.asarray(sv_f["events_u32"])[pad_idx],
                    np.asarray(sv_f["event_lens"], dtype=np.int32)[pad_idx],
                    rel_hero,
                )
                if "tok_ext_u16" in sv_f:
                    boot_raw_c = boot_raw_c + (np.asarray(sv_f["tok_ext_u16"])[pad_idx],)
                stage2_boot_fn_c = self.stage2_boot_fn

                def _run_boot_sv_c() -> Any:
                    boot_dev_c = jax.device_put(boot_raw_c, self.sharding)
                    fut = stage2_boot_fn_c(self.privq_boot_params, *boot_dev_c)
                    _prefetch_d2h(fut)
                    return fut

                boot_fut = self._submit_or_run(_run_boot_sv_c)
                boot_open_idx = open_idx
            else:
                use_compacted_boot = False
        if not use_compacted_boot:
            boot_flat_fn = self.stage2_boot_flat_jits.get(orig_bucket)
            if boot_flat_fn is not None and self.has_pack_boot:
                flat_b = np.asarray(self.sp.pack_slot_flat_boot_u32(slot_id, orig_bucket))
                boot_fut = self._submit_or_run(
                    _make_flat_boot_runner(boot_flat_fn, orig_bucket, flat_b)
                )
            else:
                assert self.stage2_boot_fn is not None
                sv_f = self.sp.get_slot_views(slot_id)
                rel_hero = (
                    np.asarray(sv_f["root_seat"][:orig_bucket], dtype=np.int32)
                    - np.asarray(sv_f["actor_seat"][:orig_bucket], dtype=np.int32)
                ) & 3
                boot_raw_f: tuple[np.ndarray, ...] = (
                    np.asarray(sv_f["tok_pub_u16"][:orig_bucket]),
                    np.asarray(sv_f["priv_extra_u16"][:orig_bucket]),
                    np.asarray(sv_f["events_u32"][:orig_bucket]),
                    np.asarray(sv_f["event_lens"][:orig_bucket], dtype=np.int32),
                    rel_hero,
                )
                if "tok_ext_u16" in sv_f:
                    boot_raw_f = boot_raw_f + (np.asarray(sv_f["tok_ext_u16"][:orig_bucket]),)
                stage2_boot_fn_f = self.stage2_boot_fn

                def _run_boot_sv_f() -> Any:
                    boot_dev_f = jax.device_put(boot_raw_f, self.sharding)
                    fut = stage2_boot_fn_f(self.privq_boot_params, *boot_dev_f)
                    _prefetch_d2h(fut)
                    return fut

                boot_fut = self._submit_or_run(_run_boot_sv_f)
        # Defer host metadata copies until after async boot H2D+TPU is already submitted.
        leaf_u = np.asarray(sv_f["leaf_util"][:n_lanes], dtype=np.float32).copy()
        lat_f = (np.asarray(sv_f["latched"][:n_lanes]) > 0).copy()
        st["phase"] = "boot"
        st["fut"] = boot_fut
        st["boot_open_idx"] = boot_open_idx
        st["leaf_u"] = leaf_u
        st["open_f"] = open_f.copy()
        st["lat_f"] = lat_f
        return True
