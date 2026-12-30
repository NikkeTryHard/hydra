"""Stage-2 search shortlist planning, flat JIT caching, and wave execution."""

from __future__ import annotations

from collections import deque
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ...config import TOK_EXT_COLS_V73
from ...eval_tpu import _call_slices_fn, _flat_slice_span, _flat_slice_start
from ...model import forward_model
from ..infer_params import BootValInferParams, _as_params_dict
from ..league_metrics_helpers import _put_one, _put_tuple
from ..raw_unpack_split import (
    _prefetch_d2h,
    _unpack_flat_slice_actor_u32,
    _unpack_flat_slice_actor_v73_u32,
)
from ..raw_views import RolloutInferParams


def run_opd_stage2_search(
    self: Any,
    rl_cfg: Any,
    mext: Any,
    sp: Any,
    actor_ema_infer: RolloutInferParams,
    privq_boot_infer: BootValInferParams,
    kept_roots: list[tuple[Any, ...]],
    sb_all: list[bytes],
    old_k: np.ndarray,
    desc_k: np.ndarray,
    lc_k: np.ndarray,
    dealin_all: np.ndarray,
    worlds_all: np.ndarray,
    wvalid_all: np.ndarray,
    q0_pad: np.ndarray,
    q_bar_h: Any,
    cb_h: Any,
    opp_rii_h: Any,
    esc_mask: np.ndarray,
    g_cnt: int,
    base_seed: int,
    m_sh_cfg: int,
    def_frac: float,
    k_worlds: int,
    depth: int,
    sh_mask_pad: np.ndarray,
) -> np.ndarray:
    m_sh = m_sh_cfg
    q_bar_np = np.asarray(q_bar_h[:g_cnt], dtype=np.float32)
    cb_np = np.asarray(cb_h[:g_cnt], dtype=np.bool_)
    opp_rii_np = np.asarray(opp_rii_h[:g_cnt], dtype=np.bool_)
    def_anchor_slots = max(1, round(def_frac * m_sh)) if (def_frac > 0.0 and m_sh >= 2) else 0
    u_leaf_pad = q0_pad.copy()
    esc_ids = np.flatnonzero(esc_mask)
    s2_cap = int(sp.batch_size)
    lpr = max(1, k_worlds * m_sh)
    g_wave2 = max(1, s2_cap // lpr)
    if s2_cap >= 512:
        b_list = [b for b in (512, 1024, 2048) if b <= s2_cap]
        if s2_cap not in b_list:
            b_list.append(s2_cap)
        s2_buckets: tuple[int, ...] = tuple(b_list)
    else:
        s2_buckets = (s2_cap,)

    def _pick_opd_s2_bucket(n_lanes_req: int) -> int:
        for b_sz in s2_buckets:
            if b_sz >= n_lanes_req:
                return b_sz
        return s2_cap

    fps_s2 = getattr(mext, "flat_part_slices", None)
    fbs_s2 = getattr(mext, "flat_boot_slices", None)
    has_pack_pub = hasattr(sp, "pack_slot_flat_pub_u32")
    has_pack_boot = hasattr(sp, "pack_slot_flat_boot_u32")
    acfg_loc = self.actor_cfg
    qcfg_loc = self.privq_cfg
    ro_ops_loc = self.rollout_kernel_ops
    u4_loc = self.u4

    if fps_s2 is not None:
        wire_v_s2 = self._wire_version
        is_v73_s2 = self._has_tok_ext
        for b_sz in s2_buckets:
            if b_sz < 16 or b_sz in self._opd_stage2_actor_flat_jits:
                continue
            s2_flat_slices = _call_slices_fn(fps_s2, b_sz, 0, wire_version=wire_v_s2)

            def _make_opd_s2_actor_flat(b_loc: int, sl_loc: dict[str, Any]) -> Any:
                @jax.jit
                def _opd_s2_actor_flat(
                    actor_inf: RolloutInferParams,
                    flat_u32: jax.Array,
                ) -> jax.Array:
                    t_u16, ev_u, el_i, db_i, lc_i = _unpack_flat_slice_actor_u32(
                        flat_u32, b_loc, sl_loc, wire_version=wire_v_s2
                    )
                    ext_u, cf_u = (
                        _unpack_flat_slice_actor_v73_u32(flat_u32, b_loc, sl_loc)
                        if is_v73_s2
                        else (None, None)
                    )
                    lc_s = jnp.maximum(lc_i, jnp.int32(1))
                    out = forward_model(
                        _as_params_dict(actor_inf),
                        acfg_loc,
                        lax.bitcast_convert_type(t_u16, jnp.bfloat16),
                        tokens_ext_bf16=(
                            lax.bitcast_convert_type(ext_u, jnp.bfloat16)
                            if ext_u is not None
                            else None
                        ),
                        events_u32=ev_u,
                        event_lens=el_i,
                        desc_bk=db_i,
                        cand_feat_bf16=(
                            lax.bitcast_convert_type(cf_u, jnp.bfloat16)
                            if cf_u is not None
                            else None
                        ),
                        legal_counts=lc_s,
                        return_dense_bk=True,
                        skip_value_head=True,
                        skip_belief_heads=True,
                        kernel_ops=ro_ops_loc,
                    )
                    assert out.action_logits is not None
                    valid = jnp.arange(32, dtype=jnp.int32)[None, :] < lc_s[:, None]
                    return jnp.argmax(
                        jnp.where(valid, out.action_logits.astype(jnp.float32), -1.0e30),
                        axis=-1,
                    ).astype(jnp.int32)

                return _opd_s2_actor_flat

            self._opd_stage2_actor_flat_jits[b_sz] = _make_opd_s2_actor_flat(b_sz, s2_flat_slices)

    if fbs_s2 is not None and has_pack_boot:
        wire_v_b2 = self._wire_version
        max_ev_b2 = self._max_events
        for b_sz in s2_buckets:
            if b_sz < 16 or b_sz in self._opd_stage2_boot_flat_jits:
                continue
            boot_sl = _call_slices_fn(fbs_s2, b_sz, wire_version=wire_v_b2)
            s_tp = _flat_slice_start(boot_sl, "tok_pub_u16")
            s_pe = _flat_slice_start(boot_sl, "priv_extra_u16")
            n_ext_b = (b_sz * 39 * TOK_EXT_COLS_V73) // 2
            s_ext_b = (
                _flat_slice_start(boot_sl, "tok_ext_u16")
                if _flat_slice_span(boot_sl, "tok_ext_u16") >= n_ext_b
                else -1
            )
            s_ev = _flat_slice_start(boot_sl, "ev_u32")
            s_mt = _flat_slice_start(boot_sl, "meta_i32")

            def _make_opd_s2_boot_flat(
                b_loc: int, tp_s: int, pe_s: int, ext_s: int, ev_s: int, mt_s: int
            ) -> Any:
                @jax.jit
                def _opd_s2_boot_flat(
                    qboot_inf: BootValInferParams,
                    flat_u32: jax.Array,
                ) -> jax.Array:
                    tok_u16 = lax.bitcast_convert_type(
                        flat_u32[tp_s : tp_s + (b_loc * 39 * 128) // 2], jnp.uint16
                    ).reshape(b_loc, 39, 128)
                    priv_u16 = lax.bitcast_convert_type(
                        flat_u32[pe_s : pe_s + (b_loc * 39 * 16) // 2], jnp.uint16
                    ).reshape(b_loc, 39, 16)
                    ext_bf: jax.Array | None = None
                    if ext_s >= 0:
                        ext_bf = lax.bitcast_convert_type(
                            flat_u32[ext_s : ext_s + (b_loc * 39 * TOK_EXT_COLS_V73) // 2],
                            jnp.bfloat16,
                        ).reshape(b_loc, 39, TOK_EXT_COLS_V73)
                    ev_u = flat_u32[ev_s : ev_s + b_loc * max_ev_b2].reshape(b_loc, max_ev_b2)
                    meta_i = lax.bitcast_convert_type(flat_u32[mt_s : mt_s + 2 * b_loc], jnp.int32)
                    el_i = meta_i[0:b_loc]
                    rh_i = meta_i[b_loc : 2 * b_loc]
                    out = forward_model(
                        _as_params_dict(qboot_inf),
                        qcfg_loc,
                        lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
                        tokens_priv_extra_bf16=lax.bitcast_convert_type(priv_u16, jnp.bfloat16),
                        tokens_ext_bf16=ext_bf,
                        events_u32=ev_u,
                        event_lens=el_i,
                        skip_belief_heads=True,
                        kernel_ops=ro_ops_loc,
                    )
                    assert out.rank4_logits is not None
                    rp = jax.nn.softmax(out.rank4_logits.astype(jnp.float32), axis=-1)
                    idx = jnp.arange(b_loc, dtype=jnp.int32)
                    return jnp.einsum("nr,r->n", rp[idx, rh_i & 3], u4_loc)

                return _opd_s2_boot_flat

            self._opd_stage2_boot_flat_jits[b_sz] = _make_opd_s2_boot_flat(
                b_sz, s_tp, s_pe, s_ext_b, s_ev, s_mt
            )

    # Plan balanced bucketed sub-waves enabling per-tick 2-slot async ping-pong.
    raw_chunks = [esc_ids[off : off + g_wave2] for off in range(0, int(esc_ids.size), g_wave2)]
    planned_subs: list[tuple[np.ndarray, int]] = []
    for ch_arr in raw_chunks:
        gs_c = int(ch_arr.size)
        b_single = _pick_opd_s2_bucket(gs_c * lpr)
        if gs_c >= 2 and s2_cap >= 1024:
            mid_c = (gs_c + 1) // 2
            b_hi = _pick_opd_s2_bucket(mid_c * lpr)
            b_lo = _pick_opd_s2_bucket((gs_c - mid_c) * lpr)
            if (b_hi + b_lo) <= b_single:
                planned_subs.append((ch_arr[:mid_c], b_hi))
                planned_subs.append((ch_arr[mid_c:], b_lo))
                continue
        planned_subs.append((ch_arr, b_single))

    wave_specs: list[tuple[int, np.ndarray, int, np.ndarray, np.ndarray, list[bytes]]] = []
    wave_off_acc = 0
    for sub, bucket_sub in planned_subs:
        gs = int(sub.size)
        cands = np.full((gs, m_sh), -1, dtype=np.int32)
        cand_slots = np.zeros((gs, m_sh), dtype=np.int32)
        sb_sub = [sb_all[int(i)] for i in sub]
        for li, ri in enumerate(sub):
            lc_i = int(lc_k[ri])
            ok = np.arange(32) < lc_i
            if np.any(ok & (~cb_np[ri])):
                ok = ok & (~cb_np[ri])
            n_target = min(m_sh, int(np.sum(ok)))
            sc = np.where(ok, q_bar_np[ri] + rl_cfg.opd_tau * old_k[ri], -1.0e30)
            picks = [int(np.argmax(np.where(ok, old_k[ri], -1.0e30)))]
            if (
                def_anchor_slots > 0
                and len(picks) < n_target
                and (bool(opp_rii_np[ri]) or float(np.max(dealin_all[ri])) > 1.0e-6)
            ):
                disc_cands: list[tuple[float, float, int]] = []
                for idx in np.flatnonzero(ok):
                    idx_i = int(idx)
                    k_act = int(desc_k[ri, idx_i, 1])
                    face_i = int(desc_k[ri, idx_i, 3])
                    # P2-05 FIX: exclude KIND_RIICHI_DISCARD (3) from defensive fold shortlist.
                    if k_act in (1, 2) and 0 <= face_i < 34:
                        disc_cands.append((float(dealin_all[ri, face_i]), -float(sc[idx_i]), idx_i))
                disc_cands.sort()
                for _p_di, _neg_sc, idx_i in disc_cands[:def_anchor_slots]:
                    if len(picks) >= n_target:
                        break
                    if idx_i not in picks:
                        picks.append(idx_i)
            for idx in np.argsort(-sc):
                if len(picks) >= n_target:
                    break
                if ok[int(idx)] and int(idx) not in picks:
                    picks.append(int(idx))
            act_ids_row = kept_roots[int(ri)][8]
            for si, pk in enumerate(picks):
                sh_mask_pad[ri, pk] = True
                cand_slots[li, si] = pk
                cands[li, si] = int(act_ids_row[pk])
        wave_specs.append((wave_off_acc, sub, bucket_sub, cands, cand_slots, sb_sub))
        wave_off_acc += gs

    def _scatter_leaf_s2(st: dict[str, Any], leaf_u: np.ndarray) -> None:
        sub_r = st["sub"]
        cands_r = st["cands"]
        cand_slots_r = st["cand_slots"]
        leaf_3d = leaf_u.reshape(int(sub_r.size), m_sh, k_worlds)
        v_li, v_si = np.nonzero(cands_r >= 0)
        if v_li.size > 0:
            u_leaf_pad[sub_r[v_li], :, cand_slots_r[v_li, v_si]] = leaf_3d[v_li, v_si, :]

    def _launch_s2_actor(slot_id: int, bucket: int) -> jax.Array:
        flat_fn = self._opd_stage2_actor_flat_jits.get(bucket)
        if flat_fn is not None and has_pack_pub:
            flat_u32 = sp.pack_slot_flat_pub_u32(slot_id, bucket)
            fut = flat_fn(actor_ema_infer, _put_one(np.asarray(flat_u32), self._sharding))
        else:
            sv = sp.get_slot_views(slot_id)
            if flat_fn is not None and bucket == s2_cap and "flat_pub_u32" in sv:
                fut = flat_fn(
                    actor_ema_infer,
                    _put_one(np.asarray(sv["flat_pub_u32"]), self._sharding),
                )
            else:
                s2_act_raw: tuple[Any, ...] = (
                    np.asarray(sv["tok_pub_u16"][:bucket]),
                    np.asarray(sv["events_u32"][:bucket]),
                    np.asarray(sv["event_lens"][:bucket], dtype=np.int32),
                    np.asarray(sv["desc_bk"][:bucket]),
                    np.maximum(np.asarray(sv["legal_counts"][:bucket], dtype=np.int32), 1),
                )
                if self._has_tok_ext and ("tok_ext_u16" in sv):
                    s2_act_raw = s2_act_raw + (np.asarray(sv["tok_ext_u16"][:bucket]),)
                    if self._has_cand_feat and ("cand_feat_u16" in sv):
                        s2_act_raw = s2_act_raw + (np.asarray(sv["cand_feat_u16"][:bucket]),)
                fut = self._opd_stage2_actor_fn(
                    actor_ema_infer,
                    *_put_tuple(s2_act_raw, self._sharding),
                )
        _prefetch_d2h(fut)
        return fut

    def _finish_s2_to_boot_or_write(slot_id: int, st: dict[str, Any]) -> bool:
        n_lanes = int(st["n_lanes"])
        sv_f = sp.get_slot_views(slot_id)
        leaf_u = np.asarray(sv_f["leaf_util"][:n_lanes], dtype=np.float32).copy()
        open_f = (np.asarray(sv_f["active"][:n_lanes]) > 0).copy()
        if not bool(np.any(open_f)):
            _scatter_leaf_s2(st, leaf_u)
            return False
        sp.encode_open_leaves_priv(slot_id)
        bucket = int(st["bucket"])
        boot_flat_fn = self._opd_stage2_boot_flat_jits.get(bucket)
        if boot_flat_fn is not None and has_pack_boot:
            flat_b = sp.pack_slot_flat_boot_u32(slot_id, bucket)
            boot_fut = boot_flat_fn(privq_boot_infer, _put_one(np.asarray(flat_b), self._sharding))
        else:
            sv_f = sp.get_slot_views(slot_id)
            rel_hero_s2 = (
                np.asarray(sv_f["root_seat"][:bucket], dtype=np.int32)
                - np.asarray(sv_f["actor_seat"][:bucket], dtype=np.int32)
            ) & 3
            s2_boot_raw: tuple[Any, ...] = (
                np.asarray(sv_f["tok_pub_u16"][:bucket]),
                np.asarray(sv_f["priv_extra_u16"][:bucket]),
                np.asarray(sv_f["events_u32"][:bucket]),
                np.asarray(sv_f["event_lens"][:bucket], dtype=np.int32),
                rel_hero_s2,
            )
            if self._has_tok_ext and ("tok_ext_u16" in sv_f):
                s2_boot_raw = s2_boot_raw + (np.asarray(sv_f["tok_ext_u16"][:bucket]),)
            boot_fut = self._opd_stage2_boot_fn(
                privq_boot_infer,
                *_put_tuple(s2_boot_raw, self._sharding),
            )
        _prefetch_d2h(boot_fut)
        st["phase"] = "boot"
        st["fut"] = boot_fut
        st["leaf_u"] = leaf_u
        st["open_f"] = open_f
        return True

    pending_s2: deque[tuple[int, np.ndarray, int, np.ndarray, np.ndarray, list[bytes]]] = deque(
        wave_specs
    )
    active_s2: list[dict[str, Any] | None] = [None, None]
    in_flight_s2: deque[int] = deque()

    def _start_s2_wave(
        slot_id: int,
        spec: tuple[int, np.ndarray, int, np.ndarray, np.ndarray, list[bytes]],
    ) -> dict[str, Any] | None:
        w_off, w_sub, w_bucket, w_cands, w_cand_slots, w_sbs = spec
        n_active = int(
            sp.load_stage2_wave(
                slot_id,
                w_sbs,
                worlds_all[w_sub],
                w_cands,
                world_valid=wvalid_all[w_sub],
                wave_seed=(base_seed + w_off * 1315423911) & ((1 << 64) - 1),
                payoff=self.u4_np,
            )
        )
        n_lanes = int(w_sub.size) * m_sh * k_worlds
        st: dict[str, Any] = {
            "sub": w_sub,
            "bucket": w_bucket,
            "cands": w_cands,
            "cand_slots": w_cand_slots,
            "n_lanes": n_lanes,
            "ply": 0,
            "phase": "actor",
            "fut": None,
            "leaf_u": None,
            "open_f": None,
        }
        if n_active == 0:
            if _finish_s2_to_boot_or_write(slot_id, st):
                return st
            return None
        st["fut"] = _launch_s2_actor(slot_id, w_bucket)
        return st

    def _refill_s2_slots() -> None:
        while len(in_flight_s2) < 2 and pending_s2:
            free_s = 0 if active_s2[0] is None else 1
            assert active_s2[free_s] is None
            st_n = _start_s2_wave(free_s, pending_s2.popleft())
            if st_n is not None:
                active_s2[free_s] = st_n
                in_flight_s2.append(free_s)

    _refill_s2_slots()
    while in_flight_s2:
        slot_id = in_flight_s2.popleft()
        st = active_s2[slot_id]
        assert st is not None
        if st["phase"] == "actor":
            n_lanes = int(st["n_lanes"])
            acts_full = np.asarray(jax.device_get(st["fut"]), dtype=np.int32)
            st["fut"] = None
            n_active = int(
                sp.step_wave(
                    slot_id,
                    acts_full[:n_lanes],
                    actions_are_cand_idx=True,
                    payoff=self.u4_np,
                )
            )
            st["ply"] = int(st["ply"]) + 1
            if int(st["ply"]) < depth and n_active > 0:
                st["fut"] = _launch_s2_actor(slot_id, int(st["bucket"]))
                in_flight_s2.append(slot_id)
            elif _finish_s2_to_boot_or_write(slot_id, st):
                in_flight_s2.append(slot_id)
            else:
                active_s2[slot_id] = None
                _refill_s2_slots()
        else:
            boot_full = np.asarray(jax.device_get(st["fut"]), dtype=np.float32)
            st["fut"] = None
            leaf_u = np.where(st["open_f"], boot_full[: int(st["n_lanes"])], st["leaf_u"])
            _scatter_leaf_s2(st, leaf_u)
            active_s2[slot_id] = None
            _refill_s2_slots()

    return u_leaf_pad
