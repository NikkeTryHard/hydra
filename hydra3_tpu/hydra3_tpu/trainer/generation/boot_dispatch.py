from __future__ import annotations

import os
from typing import Any

import jax
import numpy as np

from ..boot_capability_helpers import _put_boot_packet
from ..league_metrics_helpers import _put_one, _put_part_league_step, _put_raw_step, _put_tuple
from ..packets import BootRawPacket
from .capture_inputs import capture_step_entry
from .state import GenerationState


def configure_boot_dispatch(self, ctx: GenerationState) -> None:
    def _dispatch_boot_beh_lp(boot_job: tuple[str, Any, Any]) -> jax.Array:
        """VR-1C: H2D + TPU dispatch of post-horizon behavior log-probs (strict FIFO on h2d_exec)."""

        mode_b, payload_b, extra_b = boot_job
        if mode_b == "boot_flat_selfplay":
            assert ctx.flat_selfplay_fn is not None and ctx.actor_inf is not None
            bf16_d, tail_d = _put_tuple(payload_b, self._sharding)
            ctx.rng_key, _, lp_d = ctx.flat_selfplay_fn(
                ctx.actor_inf, bf16_d, tail_d, ctx.rng_key, self._temp_one_d
            )
            return lp_d
        if mode_b == "boot_3opp":
            flat_3_pay_b, strag_res_3 = payload_b
            comb_b, (opp0_inf, opp1_inf, opp2_inf) = extra_b
            assert ctx.actor_inf is not None
            strag_dev_3 = tuple(
                (
                    opp_s_inf,
                    *_put_tuple(
                        (fs_arr, np.int32(wo), np.int32(ns)),
                        self._sharding,
                        is_cpu=ctx.is_cpu_dev,
                    ),
                )
                for opp_s_inf, fs_arr, wo, ns in strag_res_3
            )
            if ctx.use_split_flat_3opp:
                assert ctx.flat_rollout_3opp_split_fn is not None
                bf16_d, tail_d = _put_tuple(flat_3_pay_b, self._sharding, is_cpu=ctx.is_cpu_dev)
                ctx.rng_key, both_ch_d, both_lp_d = ctx.flat_rollout_3opp_split_fn(
                    ctx.actor_inf,
                    opp0_inf,
                    opp1_inf,
                    opp2_inf,
                    bf16_d,
                    tail_d,
                    ctx.rng_key,
                    self._temp_one_d,
                )
            else:
                assert ctx.flat_rollout_3opp_fn is not None
                flat_3_d = _put_one(flat_3_pay_b, self._sharding, is_cpu=ctx.is_cpu_dev)
                ctx.rng_key, both_ch_d, both_lp_d = ctx.flat_rollout_3opp_fn(
                    ctx.actor_inf,
                    opp0_inf,
                    opp1_inf,
                    opp2_inf,
                    flat_3_d,
                    ctx.rng_key,
                    self._temp_one_d,
                )
            if strag_dev_3:
                assert ctx.strag_scatter_fn is not None
                for opp_s_inf, flat_s_d, wo_d, ns_d in strag_dev_3:
                    ctx.rng_key, both_ch_d, both_lp_d = ctx.strag_scatter_fn(
                        opp_s_inf,
                        flat_s_d,
                        both_ch_d,
                        both_lp_d,
                        wo_d,
                        ns_d,
                        ctx.rng_key,
                        self._temp_one_d,
                    )
            cs_d = _put_one(comb_b, self._sharding, is_cpu=ctx.is_cpu_dev)
            return self._gather_boot_lp(both_lp_d, cs_d)
        if mode_b == "boot_multi":
            flat_1, strag_res_m = payload_b
            comb_b, opp_dom_inf = extra_b
            assert ctx.strag_scatter_fn is not None and ctx.actor_inf is not None
            strag_dev_m = tuple(
                (
                    opp_s_inf,
                    *_put_tuple(
                        (fs_arr, np.int32(wo), np.int32(ns)),
                        self._sharding,
                        is_cpu=ctx.is_cpu_dev,
                    ),
                )
                for opp_s_inf, fs_arr, wo, ns in strag_res_m
            )
            if ctx.use_split_flat_1opp:
                assert ctx.flat_rollout_split_fn is not None
                bf16_d, tail_d = _put_tuple(flat_1, self._sharding, is_cpu=ctx.is_cpu_dev)
                ctx.rng_key, both_ch_d, both_lp_d = ctx.flat_rollout_split_fn(
                    ctx.actor_inf, opp_dom_inf, bf16_d, tail_d, ctx.rng_key, self._temp_one_d
                )
            else:
                assert ctx.flat_rollout_fn is not None
                flat_1_d = _put_one(flat_1, self._sharding, is_cpu=ctx.is_cpu_dev)
                ctx.rng_key, both_ch_d, both_lp_d = ctx.flat_rollout_fn(
                    ctx.actor_inf, opp_dom_inf, flat_1_d, ctx.rng_key, self._temp_one_d
                )
            for opp_s_inf, flat_s_d, wo_d, ns_d in strag_dev_m:
                ctx.rng_key, both_ch_d, both_lp_d = ctx.strag_scatter_fn(
                    opp_s_inf,
                    flat_s_d,
                    both_ch_d,
                    both_lp_d,
                    wo_d,
                    ns_d,
                    ctx.rng_key,
                    self._temp_one_d,
                )
            cs_d = _put_one(comb_b, self._sharding, is_cpu=ctx.is_cpu_dev)
            return self._gather_boot_lp(both_lp_d, cs_d)
        if mode_b == "boot_multi_ovf":
            v_c_h, slot_masks_h = payload_b
            a_ro_c = extra_b
            raw_pkt = _put_raw_step(v_c_h, self._sharding, dummy_belief_dev=ctx.dummy_belief_dev)
            ch_acc: jax.Array | None = None
            lp_acc: jax.Array | None = None
            for idx_s, (opp_ro_k, mask_h) in enumerate(slot_masks_h):
                m_k = _put_one(mask_h, self._sharding, is_cpu=ctx.is_cpu_dev)
                ctx.rng_key, ch_k, lp_k, _ = self._rollout_step_league_full_w8(
                    a_ro_c, opp_ro_k, raw_pkt, ctx.rng_key, m_k
                )
                if idx_s == 0 or ch_acc is None or lp_acc is None:
                    ch_acc, lp_acc = ch_k, lp_k
                else:
                    ch_acc, lp_acc = self._ovf_merge_slot(m_k, ch_k, lp_k, ch_acc, lp_acc)
            assert lp_acc is not None
            return lp_acc
        if mode_b == "boot_flat_part":
            comb_slot, opp_inf_c = extra_b
            assert ctx.actor_inf is not None
            if ctx.use_split_flat_1opp:
                assert ctx.flat_rollout_split_fn is not None
                bf16_d, tail_d, cs_d = _put_tuple(
                    (payload_b[0], payload_b[1], comb_slot),
                    self._sharding,
                    is_cpu=ctx.is_cpu_dev,
                )
                ctx.rng_key, _, both_lp_d = ctx.flat_rollout_split_fn(
                    ctx.actor_inf, opp_inf_c, bf16_d, tail_d, ctx.rng_key, self._temp_one_d
                )
            else:
                assert ctx.flat_rollout_fn is not None
                flat_d, cs_d = _put_tuple(
                    (payload_b, comb_slot), self._sharding, is_cpu=ctx.is_cpu_dev
                )
                ctx.rng_key, _, both_lp_d = ctx.flat_rollout_fn(
                    ctx.actor_inf, opp_inf_c, flat_d, ctx.rng_key, self._temp_one_d
                )
            return self._gather_boot_lp(both_lp_d, cs_d)
        if mode_b == "boot_part":
            part_h, v_c_h = payload_b
            a_ro_c, opp_ro_c = extra_b
            part_pkt = _put_part_league_step(
                part_h,
                v_c_h,
                self._sharding,
                unused_tail_dev=ctx.part_unused_tail,
                dummy_belief_dev=ctx.dummy_belief_dev,
            )
            nk_bp, _, lp_d, _ = self._rollout_step_league_part_compact(
                a_ro_c, opp_ro_c, part_pkt, ctx._rk_for_legacy()
            )
            ctx.rng_key = ctx._rk_from_legacy(nk_bp)
            return lp_d
        if mode_b == "boot_full_league":
            v_c_h, is_frz_h = payload_b
            a_ro_c, opp_ro_c = extra_b
            raw_pkt = _put_raw_step(v_c_h, self._sharding, dummy_belief_dev=ctx.dummy_belief_dev)
            frz_d = _put_one(is_frz_h, self._sharding, is_cpu=ctx.is_cpu_dev)
            ctx.rng_key, _, lp_d, _ = self._rollout_step_league_full_w8(
                a_ro_c, opp_ro_c, raw_pkt, ctx.rng_key, frz_d
            )
            return lp_d
        a_ro_c = extra_b
        raw_pkt = _put_raw_step(payload_b, self._sharding, dummy_belief_dev=ctx.dummy_belief_dev)
        nk_bs, _, lp_d, _ = self._rollout_step_w8(a_ro_c, raw_pkt, ctx._rk_for_legacy())
        ctx.rng_key = ctx._rk_from_legacy(nk_bs)
        return lp_d

    ctx._dispatch_boot_beh_lp = _dispatch_boot_beh_lp

    def _h2d_and_dispatch_boot(
        v_c: dict[str, Any], boot_job: tuple[str, Any, Any]
    ) -> BootRawPacket:
        boot_lp_d = ctx._dispatch_boot_beh_lp(boot_job)
        return _put_boot_packet(
            v_c, self._sharding, boot_beh_lp=boot_lp_d, packed_tok_pub=self._packed_tok_pub
        )

    ctx._h2d_and_dispatch_boot = _h2d_and_dispatch_boot

    def _eval_boot_beh_lp(cohort_idx: int, v_c: dict[str, Any]) -> jax.Array:
        """Synchronous fallback for VR-1C boot behavior log-probs when async H2D is inactive."""
        return ctx._dispatch_boot_beh_lp(ctx._prep_boot_host(cohort_idx, v_c))

    ctx._eval_boot_beh_lp = _eval_boot_beh_lp

    def _capture_and_step(cohort_idx, ch_local_np, tick_tc):
        return capture_step_entry(self, ctx, cohort_idx, ch_local_np, tick_tc)

    ctx._capture_and_step = _capture_and_step
    ctx.set_spin_fn = getattr(ctx.pool, "set_rollout_spin_us", None)
    ctx.rollout_spin_us = 0
    if ctx.set_spin_fn is not None and int(getattr(ctx.pool, "num_threads", 1)) > 1:
        ctx.spin_env = os.environ.get("HYDRA3_ROLLOUT_SPIN_US", "").strip()
        if ctx.spin_env:
            ctx.rollout_spin_us = max(0, int(ctx.spin_env))
        else:
            ctx.rollout_spin_us = 0 if ctx.is_cpu_dev else 700
    ctx.rollout_ok = False
