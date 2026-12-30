"""Opponent device staging, JIT launch, and warmup methods for `_OpponentAdapter`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax
import numpy as np

from hydra3_tpu.config import (
    CAND_FEAT_COLS_V73,
    TOK_EXT_COLS_V73,
    wire_has_cand_feat,
    wire_has_tok_ext,
)
from hydra3_tpu.ext.hydra711_net import (
    V71_ACTION_WIDTH,
    V71_MAX_LEGAL_CANDS,
    V71_SEQ_LEN,
    V71_TOKEN_WIDTH,
)
from hydra3_tpu.ext.mortal_net import (
    MORTAL_ACT_SPACE,
    MORTAL_IN_CH,
    MORTAL_PACKED_BIN_WORDS,
    MORTAL_PACKED_CONT_CH,
    MORTAL_SEQ_LEN,
)


class _OpponentStageMixin:
    """Device staging and launch methods for `_OpponentAdapter`."""

    def stage_to_device(self, prep: dict[str, Any], is_cpu: bool) -> Any:
        """Stage opponent host arrays to TPU HBM (safe to execute in background thread)."""
        if int(prep.get("n_opp", 0)) <= 0:
            return None

        ot = self.opp_type
        if ot == "mortal0308":
            if "opp_obs_bin" in prep and self.mortal_jit_packed is not None:
                host_tuple = (
                    self._prep_host_arr(prep["opp_obs_bin"], is_cpu, flatten=True),
                    self._prep_host_arr(prep["opp_obs_cont"], is_cpu, flatten=True),
                    self._prep_host_arr(prep["opp_mask46"], is_cpu),
                )
                return ("packed", jax.device_put(host_tuple, self.sharding))
            host_unpacked = (
                self._prep_host_arr(prep["opp_obs"], is_cpu),
                self._prep_host_arr(prep["opp_mask46"], is_cpu),
            )
            return ("unpacked", jax.device_put(host_unpacked, self.sharding))

        if ot == "epsilon760":
            n_main = int(prep.get("n_opp_main", prep.get("n_opp", 0)))
            n_strag = int(prep.get("n_opp_strag", 0))
            b2d_main = prep.get("opp_batch_2d")
            if isinstance(b2d_main, dict) and self.eps_jit_2d is not None:
                spec_main_2d = (
                    int(b2d_main["bsz"]),
                    int(b2d_main["max_ev"]),
                    int(b2d_main["max_tr"]),
                    int(b2d_main["max_act"]),
                )
                host_2d_main = (
                    self._prep_host_arr(b2d_main["eps_i32_2d"], is_cpu),
                    self._prep_host_arr(b2d_main["eps_f32_2d"], is_cpu),
                    self._prep_host_arr(b2d_main["eps_i16_2d"], is_cpu),
                )
                b2d_strag = prep.get("opp_batch_strag_2d")
                if isinstance(b2d_strag, dict) and n_strag > 0:
                    spec_strag_2d = (
                        int(b2d_strag["bsz"]),
                        int(b2d_strag["max_ev"]),
                        int(b2d_strag["max_tr"]),
                        int(b2d_strag["max_act"]),
                    )
                    host_2d_strag = (
                        self._prep_host_arr(b2d_strag["eps_i32_2d"], is_cpu),
                        self._prep_host_arr(b2d_strag["eps_f32_2d"], is_cpu),
                        self._prep_host_arr(b2d_strag["eps_i16_2d"], is_cpu),
                    )
                    dev_main, dev_strag = jax.device_put(
                        (host_2d_main, host_2d_strag), self.sharding
                    )
                    return (
                        "split_2d",
                        dev_main,
                        spec_main_2d,
                        n_main,
                        dev_strag,
                        spec_strag_2d,
                        n_strag,
                    )
                return ("single_2d", jax.device_put(host_2d_main, self.sharding), spec_main_2d)

            flat_main = prep.get("opp_batch_flat")
            if isinstance(flat_main, dict) and self.eps_jit_flat is not None:
                spec_main = (
                    int(flat_main["bsz"]),
                    int(flat_main["max_ev"]),
                    int(flat_main["max_tr"]),
                    int(flat_main["max_act"]),
                    bool(flat_main["rel_attr_only"]),
                )
                host_flat_main = (
                    self._prep_host_arr(flat_main["flat_i32"], is_cpu),
                    self._prep_host_arr(flat_main["flat_f32"], is_cpu),
                    self._prep_host_arr(flat_main["flat_i16"], is_cpu),
                )
                flat_strag = prep.get("opp_batch_strag_flat")
                if isinstance(flat_strag, dict) and n_strag > 0:
                    spec_strag = (
                        int(flat_strag["bsz"]),
                        int(flat_strag["max_ev"]),
                        int(flat_strag["max_tr"]),
                        int(flat_strag["max_act"]),
                        bool(flat_strag["rel_attr_only"]),
                    )
                    host_flat_strag = (
                        self._prep_host_arr(flat_strag["flat_i32"], is_cpu),
                        self._prep_host_arr(flat_strag["flat_f32"], is_cpu),
                        self._prep_host_arr(flat_strag["flat_i16"], is_cpu),
                    )
                    dev_main, dev_strag = jax.device_put(
                        (host_flat_main, host_flat_strag), self.sharding
                    )
                    return (
                        "split_flat",
                        dev_main,
                        spec_main,
                        n_main,
                        dev_strag,
                        spec_strag,
                        n_strag,
                    )
                return ("single_flat", jax.device_put(host_flat_main, self.sharding), spec_main)

            host_main = self._copy_dict_if_cpu(prep["opp_batch"], is_cpu)
            raw_strag = prep.get("opp_batch_strag")
            if raw_strag is not None and n_strag > 0:
                host_strag = self._copy_dict_if_cpu(raw_strag, is_cpu)
                dev_main, dev_strag = jax.device_put((host_main, host_strag), self.sharding)
                return ("split", dev_main, n_main, dev_strag, n_strag)
            return ("single", jax.device_put(host_main, self.sharding))

        if ot == "v71":
            b_opp = int(prep.get("b_opp", prep["opp_n_legal"].shape[0]))
            if (
                self.use_v71_cand_words
                and self.v71_jit_packed is not None
                and "v71_cand_words_u32" in prep
                and (b_opp % 16) == 0
            ):
                host_v71_packed = (
                    self._prep_host_arr(prep["opp_tokens"], is_cpu, flatten=True),
                    self._prep_host_arr(prep["v71_cand_words_u32"], is_cpu, flatten=True),
                    self._prep_host_arr(prep["opp_n_legal"], is_cpu),
                )
                return ("packed", jax.device_put(host_v71_packed, self.sharding))
            host_v71 = (
                self._prep_host_arr(prep["opp_tokens"], is_cpu, flatten=True),
                self._prep_host_arr(prep["opp_cands"], is_cpu, flatten=True),
                self._prep_host_arr(prep["opp_n_legal"], is_cpu),
            )
            return ("raw", jax.device_put(host_v71, self.sharding))

        host_v72: tuple[np.ndarray, ...] = (
            self._prep_host_arr(prep["opp_tok_pad128_u16"], is_cpu, flatten=True),
            self._prep_host_arr(prep["opp_events_u32"], is_cpu),
            self._prep_host_arr(prep["opp_event_lens"], is_cpu),
            self._prep_host_arr(prep["opp_desc_bk"], is_cpu),
            self._prep_host_arr(prep["opp_legal_counts"], is_cpu),
        )
        if wire_has_tok_ext(self.opp_wire_version) and ("opp_tok_ext_u16" in prep):
            host_v72 = host_v72 + (
                self._prep_host_arr(prep["opp_tok_ext_u16"], is_cpu, flatten=True),
            )
            if wire_has_cand_feat(self.opp_wire_version) and ("opp_cand_feat_u16" in prep):
                host_v72 = host_v72 + (
                    self._prep_host_arr(prep["opp_cand_feat_u16"], is_cpu, flatten=True),
                )
        return jax.device_put(host_v72, self.sharding)

    def launch_staged(self, staged: Any) -> Any:
        """Asynchronously enqueue opponent JIT compute from pre-staged device arrays."""
        if staged is None:
            return None

        ot = self.opp_type
        if ot == "mortal0308":
            mode, dev_tuple = staged
            if mode == "packed":
                assert self.mortal_jit_packed is not None
                obs_bin_d, obs_cont_d, mask46_d = dev_tuple
                return self.mortal_jit_packed(
                    self.params, self.vmem_weights, obs_bin_d, obs_cont_d, mask46_d
                )
            obs_d, mask46_d = dev_tuple
            return self._run_mortal_obs(obs_d, mask46_d)

        if ot == "epsilon760":
            if isinstance(staged, tuple) and len(staged) >= 2 and isinstance(staged[0], str):
                mode = staged[0]
                if mode == "split_2d":
                    assert self.eps_jit_2d is not None
                    _, dev_main, spec_main, n_main, dev_strag, spec_strag, n_strag = staged
                    act0 = self.eps_jit_2d(self.params, *dev_main, spec_main)
                    act1 = self.eps_jit_2d(self.params, *dev_strag, spec_strag)
                    return ("split", act0, n_main, act1, n_strag)
                if mode == "single_2d":
                    assert self.eps_jit_2d is not None
                    _, dev_main, spec_main = staged
                    return self.eps_jit_2d(self.params, *dev_main, spec_main)
                if mode == "split_flat":
                    assert self.eps_jit_flat is not None
                    _, dev_main, spec_main, n_main, dev_strag, spec_strag, n_strag = staged
                    act0 = self.eps_jit_flat(self.params, *dev_main, spec_main)
                    act1 = self.eps_jit_flat(self.params, *dev_strag, spec_strag)
                    return ("split", act0, n_main, act1, n_strag)
                if mode == "single_flat":
                    assert self.eps_jit_flat is not None
                    _, dev_main, spec_main = staged
                    return self.eps_jit_flat(self.params, *dev_main, spec_main)
                if mode == "split":
                    _, dev_main, n_main, dev_strag, n_strag = staged
                    act0 = self.jit_fn(self.params, dev_main)
                    act1 = self.jit_fn(self.params, dev_strag)
                    return ("split", act0, n_main, act1, n_strag)
                return self.jit_fn(self.params, staged[1])
            return self.jit_fn(self.params, staged)

        if ot == "v71":
            mode, dev_tuple = staged
            if mode == "packed":
                assert self.v71_jit_packed is not None
                tok_d, cw_d, n_leg_d = dev_tuple
                return self.v71_jit_packed(
                    self.params, self.vmem_weights, self.v71_scorer_weights, tok_d, cw_d, n_leg_d
                )
            tok_d, cands_d, n_leg_d = dev_tuple
            return self.jit_fn(
                self.params, self.vmem_weights, self.v71_scorer_weights, tok_d, cands_d, n_leg_d
            )

        return self.jit_fn(self.params, *staged)

    def put_and_launch(self, prep: dict[str, Any], is_cpu: bool) -> Any:
        return self.launch_staged(self.stage_to_device(prep, is_cpu))

    def launch_mortal_p2_async(self, p2: dict[str, Any], is_cpu: bool) -> jax.Array:
        if "obs_bin" in p2 and self.mortal_jit_packed is not None:
            host_p2 = (
                self._prep_host_arr(p2["obs_bin"], is_cpu, flatten=True),
                self._prep_host_arr(p2["obs_cont"], is_cpu, flatten=True),
                self._prep_host_arr(p2["mask46"], is_cpu),
            )
            obs_bin_d, obs_cont_d, m46_d = jax.device_put(host_p2, self.sharding)
            return self.mortal_jit_packed(
                self.params, self.vmem_weights, obs_bin_d, obs_cont_d, m46_d
            )

        obs = self._prep_host_arr(p2["obs"], is_cpu)
        m46 = self._prep_host_arr(p2["mask46"], is_cpu)
        obs_d, m46_d = jax.device_put((obs, m46), self.sharding)
        return self._run_mortal_obs(obs_d, m46_d)

    def launch_mortal_p2(self, p2: dict[str, Any], is_cpu: bool) -> np.ndarray:
        return np.asarray(jax.device_get(self.launch_mortal_p2_async(p2, is_cpu)), dtype=np.int32)

    def warmup_buckets(self, buckets: Sequence[int], p2_buckets: Sequence[int]) -> None:
        ot = self.opp_type
        use_packed = (
            ot == "mortal0308" and self.use_packed_mortal and self.mortal_jit_packed is not None
        )

        def _warmup_mortal_b(bi: int) -> None:
            if use_packed:
                assert self.mortal_jit_packed is not None
                obs_bin_d, obs_cont_d, m46_d = jax.device_put(
                    (
                        np.zeros((bi * MORTAL_SEQ_LEN * MORTAL_PACKED_BIN_WORDS,), dtype=np.uint32),
                        np.zeros((bi * MORTAL_SEQ_LEN * MORTAL_PACKED_CONT_CH,), dtype=np.float32),
                        np.ones((bi, MORTAL_ACT_SPACE), dtype=np.uint8),
                    ),
                    self.sharding,
                )
                self.mortal_jit_packed(
                    self.params, self.vmem_weights, obs_bin_d, obs_cont_d, m46_d
                ).block_until_ready()
            else:
                obs_d, m46_d = jax.device_put(
                    (
                        np.zeros((bi, MORTAL_SEQ_LEN, MORTAL_IN_CH), dtype=np.float32),
                        np.ones((bi, MORTAL_ACT_SPACE), dtype=np.uint8),
                    ),
                    self.sharding,
                )
                self._run_mortal_obs(obs_d, m46_d).block_until_ready()

        for b in buckets:
            bi = int(b)
            if ot == "mortal0308":
                _warmup_mortal_b(bi)
            elif ot == "v71":
                if self.use_v71_cand_words and self.v71_jit_packed is not None and (bi % 16) == 0:
                    tok_d, cw_d, n_leg_d = jax.device_put(
                        (
                            np.zeros((bi * V71_SEQ_LEN * V71_TOKEN_WIDTH,), dtype=np.uint16),
                            np.zeros((4 * bi * V71_MAX_LEGAL_CANDS,), dtype=np.uint32),
                            np.ones((bi,), dtype=np.int32),
                        ),
                        self.sharding,
                    )
                    self.v71_jit_packed(
                        self.params,
                        self.vmem_weights,
                        self.v71_scorer_weights,
                        tok_d,
                        cw_d,
                        n_leg_d,
                    ).block_until_ready()
                else:
                    tok_d, cands_d, n_leg_d = jax.device_put(
                        (
                            np.zeros((bi * V71_SEQ_LEN * V71_TOKEN_WIDTH,), dtype=np.uint16),
                            np.full(
                                (bi * V71_MAX_LEGAL_CANDS * V71_ACTION_WIDTH,), -1, dtype=np.int8
                            ),
                            np.ones((bi,), dtype=np.int32),
                        ),
                        self.sharding,
                    )
                    self.jit_fn(
                        self.params,
                        self.vmem_weights,
                        self.v71_scorer_weights,
                        tok_d,
                        cands_d,
                        n_leg_d,
                    ).block_until_ready()
            elif ot == "v72":
                opp_max_ev = self.opp_v72_cfg.max_events if self.opp_v72_cfg is not None else 72
                opp_w_raw: tuple[np.ndarray, ...] = (
                    np.zeros((bi * 39 * 128,), dtype=np.uint16),
                    np.zeros((bi, opp_max_ev), dtype=np.uint32),
                    np.zeros((bi,), dtype=np.int32),
                    np.full((bi, 32, 16), -1, dtype=np.int8),
                    np.ones((bi,), dtype=np.int32),
                )
                if wire_has_tok_ext(self.opp_wire_version):
                    opp_w_raw = opp_w_raw + (
                        np.zeros((bi * 39 * TOK_EXT_COLS_V73,), dtype=np.uint16),
                    )
                    if wire_has_cand_feat(self.opp_wire_version):
                        opp_w_raw = opp_w_raw + (
                            np.zeros((bi * 32 * CAND_FEAT_COLS_V73,), dtype=np.uint16),
                        )
                opp_w_dev = jax.device_put(opp_w_raw, self.sharding)
                self.jit_fn(self.params, *opp_w_dev).block_until_ready()
            # Note: epsilon760 warmup is performed on the first live prepared batch schema
            # because its exact bucket triple `(max_ev, max_tr, max_act)` is driven by C++.
        if ot == "mortal0308":
            for bp2 in p2_buckets:
                bi = int(bp2)
                if bi in buckets:
                    continue
                _warmup_mortal_b(bi)
