from __future__ import annotations

import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ...config import CAND_FEAT_COLS_V73, PRIV_EXTRA_COLS, TOK_EXT_COLS_V73
from ...single_interv import TableExplorationState
from ..league_metrics_helpers import _put_one
from ..packets import RolloutRawStep, TrainState
from .state import WarmupEnv


def _prime_league_overflow(
    self: Any,
    state: TrainState,
    env: WarmupEnv,
    timings: dict[str, float],
) -> None:
    Bc = env.Bc
    actor_ro = env.actor_ro
    flat_rollout_on = env.flat_rollout_on
    has_cand_feat = env.has_cand_feat
    has_tok_ext = env.has_tok_ext
    max_ev = env.max_ev
    sh = env.sh
    skip_bt_wu = env.skip_bt_wu
    use_league = env.use_league
    use_si_wu = env.use_si_wu

    if use_league:
        t_ovf_p0 = time.perf_counter()
        z_bool_d = _put_one(np.zeros((Bc,), dtype=np.bool_), sh)
        z_ch_d = _put_one(np.zeros((Bc,), dtype=np.int32), sh)
        z_lp_d = _put_one(np.zeros((Bc, 32), dtype=np.float32), sh)
        z_m_ch, z_m_lp = self._ovf_merge_slot(z_bool_d, z_ch_d, z_lp_d, z_ch_d, z_lp_d)
        jax.block_until_ready((z_m_ch, z_m_lp))
        del z_m_ch, z_m_lp
        if flat_rollout_on and (self._flat_league_total_rows > Bc):
            z_pad = self._ovf_pad_lp(z_lp_d)
            jax.block_until_ready(z_pad)
            del z_pad
        z_raw_pkt = RolloutRawStep(
            tok_pub_pad128_u16=_put_one(np.zeros((Bc, 39, 128), dtype=np.uint16), sh),
            priv_extra_u16=_put_one(np.zeros((Bc, 39, PRIV_EXTRA_COLS), dtype=np.uint16), sh),
            events_u32=_put_one(np.zeros((Bc, max_ev), dtype=np.uint32), sh),
            event_lens=_put_one(np.zeros((Bc,), dtype=np.int32), sh),
            desc_bk=_put_one(np.zeros((Bc, 32, 16), dtype=np.int8), sh),
            legal_counts=_put_one(np.ones((Bc,), dtype=np.int32), sh),
            b1_cd1_u8=(
                self._dummy_belief_dev[0]
                if skip_bt_wu
                else _put_one(np.zeros((Bc, 4, 37), dtype=np.uint8), sh)
            ),
            b2_wait_u32=(
                self._dummy_belief_dev[1]
                if skip_bt_wu
                else _put_one(np.zeros((Bc, 3, 2), dtype=np.uint32), sh)
            ),
            b2_danger_u32=(
                self._dummy_belief_dev[2]
                if skip_bt_wu
                else _put_one(np.zeros((Bc, 3, 2), dtype=np.uint32), sh)
            ),
            actor_seat=_put_one(np.zeros((Bc,), dtype=np.int32), sh),
            tok_ext_u16=(
                _put_one(np.zeros((Bc, 39, TOK_EXT_COLS_V73), dtype=np.uint16), sh)
                if has_tok_ext
                else None
            ),
            cand_feat_u16=(
                _put_one(np.zeros((Bc, 32, CAND_FEAT_COLS_V73), dtype=np.uint16), sh)
                if has_cand_feat
                else None
            ),
        )
        rk_ovf_d = (
            jax.device_put(
                jax.random.key_data(state.rng_key)
                if jnp.issubdtype(state.rng_key.dtype, jax.dtypes.prng_key)
                else state.rng_key,
                sh,
            )
            if flat_rollout_on
            else jax.device_put(state.rng_key, sh)
        )
        ovf_out = self._rollout_step_league_full_w8(
            actor_ro, actor_ro, z_raw_pkt, rk_ovf_d, z_bool_d
        )
        jax.block_until_ready(ovf_out)
        del ovf_out
        if use_si_wu and self._rollout_step_league_full_w8_si is not None:
            z_si_st = TableExplorationState(
                a_cum=_put_one(np.zeros((Bc,), dtype=np.float32), sh),
                log_b_cum=_put_one(np.zeros((Bc,), dtype=np.float32), sh),
                a_start=_put_one(np.zeros((Bc,), dtype=np.float32), sh),
                log_b_seg=_put_one(np.zeros((Bc,), dtype=np.float32), sh),
                cat_k=_put_one(np.zeros((Bc, 4), dtype=np.int32), sh),
                intervened=z_bool_d,
                seg_spent_at_start=z_bool_d,
            )
            ovf_si_out = self._rollout_step_league_full_w8_si(
                actor_ro,
                actor_ro,
                z_raw_pkt,
                rk_ovf_d,
                z_bool_d,
                z_bool_d,
                z_si_st,
                z_bool_d,
                z_bool_d,
            )
            jax.block_until_ready(ovf_si_out)
            del ovf_si_out, z_si_st
        del z_raw_pkt, z_bool_d, z_ch_d, z_lp_d, rk_ovf_d
        timings["prime_ovf_dispatch_s"] = time.perf_counter() - t_ovf_p0
