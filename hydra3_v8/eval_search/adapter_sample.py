"""Belief world sampling mixin for the TPU search adapter."""

from __future__ import annotations

from typing import Any

import numpy as np

from hydra3_v8.eval_search.numerics import _infonce_systematic_resample_np
from hydra3_v8.eval_search.planning import _resolve_defensive_count
from hydra3_v8.eval_search.shanten import (
    _apply_riichi_checks_to_worlds,
    _compute_b1_residual_bayes_ll,
    _extract_genbutsu_np,
    _sigmoid_np,
)
from hydra3_v8.eval_search.stage0 import (
    _apply_b2_logit_bias_probs_np,
    _stratified_k1_to_k2_perm,
)


class _AdapterSampleMixin:
    def sample_worlds(
        self, game_indices: np.ndarray, k_worlds: int, **kwargs: Any
    ) -> dict[str, np.ndarray]:
        slots = np.asarray(game_indices, dtype=np.int32).reshape(-1)
        g_cnt = int(slots.size)
        n_real = max(0, min(int(kwargs.get("n_real", g_cnt)), g_cnt))
        k2_w = int(kwargs.get("k2_worlds", k_worlds))
        k2_store = min(k_worlds, max(1, k2_w))
        store_all_worlds = bool(kwargs.get("store_all_worlds", False))
        k_store = k_worlds if store_all_worlds else k2_store
        use_oracle = bool(kwargs.get("oracle_belief", self.oracle_belief))
        def_count = (
            0
            if use_oracle
            else (
                max(0, min(k_worlds - 1, int(kwargs.get("defensive_count", 0))))
                if k_worlds >= 2
                else 0
            )
        )
        compute_dealin = bool(kwargs.get("compute_dealin", True))
        compute_ron_util = bool(kwargs.get("compute_ron_util", compute_dealin))
        encode_priv_extra = bool(kwargs.get("encode_priv_extra", True))
        b2_logit_bias = float(kwargs.get("b2_logit_bias", 0.0))
        sb_list, act_ids_32 = self.eval_pool.get_hero_state_bytes_and_actions(
            self.active_cohort, slots
        )
        act_ids_np = np.asarray(act_ids_32, dtype=np.int32)
        b1_p = kwargs.get("b1_probs")
        b2_w_logits = kwargs.get("b2_wait_logits")
        b2_w_probs = kwargs.get("b2_wait_probs")
        tok_pub = kwargs.get("tok_pub_128")
        enc_dev = kwargs.get("encoded")
        priv_out = np.zeros((g_cnt, k_worlds, 39, 16), dtype=np.uint16)
        wvalid_out = np.zeros((g_cnt, k_worlds), dtype=np.uint8)
        ll_out = np.zeros((g_cnt, k_worlds), dtype=np.float32)
        dealin_out = np.zeros((g_cnt, 34), dtype=np.float32)
        rud_out = np.zeros((g_cnt, 34), dtype=np.float32)
        rud5_out = np.zeros((g_cnt, 3), dtype=np.float32)
        explicit_seed = kwargs.get("seed")
        if explicit_seed is not None:
            base_s = int(explicit_seed) & ((1 << 64) - 1)
        else:
            self._call_seq += 1
            base_s = (self.seed ^ (self._call_seq * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1)
        nest_perm = None if use_oracle else _stratified_k1_to_k2_perm(k_worlds, k2_w, def_count)

        repair_batch_fn = getattr(self.mext, "repair_and_validate_riichi_worlds_batch", None)
        inject_batch_fn = getattr(self.mext, "inject_worlds_priv_extra_and_dealin_batch", None)
        sample_b1b2_batch_fn = getattr(self.mext, "sample_conserved_worlds_b1_b2_batch", None)
        extract_true_fn = getattr(self.mext, "extract_true_worlds_batch", None)

        use_bnet = (
            (not use_oracle)
            and self.bnet_sample_fn is not None
            and self.bnet_params is not None
            and enc_dev is not None
            and tok_pub is not None
        )
        if (
            (not use_oracle)
            and (not use_bnet)
            and self.infonce_score_fn is not None
            and self.k_prop <= k_worlds
        ):
            raise ValueError(
                f"InfoNCE rescorer requires k_prop > k_worlds "
                f"(got k_prop={self.k_prop}, k_worlds={k_worlds})"
            )
        use_infonce = (
            (not use_oracle)
            and (not use_bnet)
            and self.infonce_score_fn is not None
            and self.infonce_params is not None
            and self.k_prop > k_worlds
            and enc_dev is not None
        )
        infonce_ess_out: np.ndarray | None = None
        if n_real > 0:
            sb_real: list[bytes] = [bytes(sb_list[i]) for i in range(n_real)]
            if use_oracle:
                if extract_true_fn is None:
                    raise RuntimeError(
                        "--oracle-belief requires _mahcu_tpu_ext.extract_true_worlds_batch"
                    )
                tw = extract_true_fn(sb_real)
                w_true = np.asarray(tw["worlds_4x37"], dtype=np.uint8)
                if w_true.ndim == 3:
                    w_true = w_true[:, None, :, :]
                wv_true = np.asarray(tw["world_valid"], dtype=np.uint8)
                if wv_true.ndim == 1:
                    wv_true = wv_true[:, None]
                w_real = np.ascontiguousarray(
                    np.broadcast_to(w_true, (n_real, k_worlds, 4, 37)).copy(), dtype=np.uint8
                )
                wv_real = np.ascontiguousarray(
                    np.broadcast_to(wv_true, (n_real, k_worlds)).copy(), dtype=np.uint8
                )
                ll_real = np.zeros((n_real, k_worlds), dtype=np.float32)
            elif use_bnet:
                import jax

                assert self.bnet_sample_fn is not None and tok_pub is not None
                row_sums = np.zeros((g_cnt, 4), dtype=np.int32)
                col_sums = np.zeros((g_cnt, 37), dtype=np.int32)
                rii_masks = np.zeros((g_cnt,), dtype=np.int32)
                got_batch_meta = False
                if sample_b1b2_batch_fn is not None:
                    sw0_b = sample_b1b2_batch_fn(
                        self.sp,
                        sb_real,
                        K=0,
                        seed=base_s,
                    )
                    if "zone_sz" in sw0_b and "unseen_37" in sw0_b:
                        row_sums[:n_real] = np.asarray(sw0_b["zone_sz"], dtype=np.int32)
                        col_sums[:n_real] = np.asarray(sw0_b["unseen_37"], dtype=np.int32)
                        rii_masks[:n_real] = np.asarray(sw0_b["riichi_mask"], dtype=np.int32)
                        got_batch_meta = True
                if not got_batch_meta:
                    for i in range(n_real):
                        sw0 = self.mext.sample_conserved_worlds_b1_b2(
                            self.sp,
                            sb_real[i],
                            K=0,
                            seed=(base_s + i * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1),
                        )
                        row_sums[i] = np.asarray(sw0["zone_sz"], dtype=np.int32)
                        col_sums[i] = np.asarray(sw0["unseen_37"], dtype=np.int32)
                        rii_masks[i] = int(sw0["riichi_mask"])
                for i in range(n_real, g_cnt):
                    row_sums[i] = row_sums[n_real - 1]
                    col_sums[i] = col_sums[n_real - 1]
                    rii_masks[i] = rii_masks[n_real - 1]

                seed_u32 = np.uint32(base_s & 0xFFFFFFFF)
                enc_is_dev = isinstance(enc_dev, jax.Array)
                b2w_is_dev = isinstance(b2_w_logits, jax.Array)
                b2w_host = (
                    None
                    if b2w_is_dev
                    else (
                        np.zeros((g_cnt, 3, 34), dtype=np.float32)
                        if b2_w_logits is None
                        else np.ascontiguousarray(b2_w_logits, dtype=np.float32)
                    )
                )
                enc_host = None if enc_is_dev else np.ascontiguousarray(enc_dev)
                seed_d, tok_d, rs_d, cs_d, rii_d, enc_put, b2w_put = jax.device_put(
                    (
                        seed_u32,
                        np.ascontiguousarray(tok_pub),
                        row_sums,
                        col_sums,
                        rii_masks,
                        enc_host,
                        b2w_host,
                    ),
                    self.sharding,
                )
                enc_in = enc_dev if enc_is_dev else enc_put
                b2w_in = b2_w_logits if b2w_is_dev else b2w_put
                w_dev, ll_dev = self.bnet_sample_fn(
                    self.bnet_params,
                    seed_d,
                    enc_in,
                    tok_d,
                    rs_d,
                    cs_d,
                    b2w_in,
                    rii_d,
                )
                w_host, ll_host = jax.device_get((w_dev, ll_dev))
                w_all = np.asarray(w_host, dtype=np.uint8)
                ll_all = np.asarray(ll_host, dtype=np.float32)

                any_rii = bool(np.any(rii_masks[:n_real] != 0))
                gb_real = _extract_genbutsu_np(tok_pub[:n_real]) if any_rii else None

                if any_rii and repair_batch_fn is not None:
                    b1_rep = (
                        None
                        if b1_p is None
                        else np.ascontiguousarray(b1_p[:n_real], dtype=np.float32)
                    )
                    b2_rep = (
                        None
                        if b2_w_probs is None
                        else np.ascontiguousarray(b2_w_probs[:n_real], dtype=np.float32)
                    )
                    try:
                        rep = repair_batch_fn(
                            self.sp,
                            sb_real,
                            np.ascontiguousarray(w_all[:n_real], dtype=np.uint8),
                            genbutsu_3x34=(
                                None
                                if gb_real is None
                                else np.ascontiguousarray(gb_real, dtype=np.uint8)
                            ),
                            seed=base_s,
                            b1_probs=b1_rep,
                            b2_wait_probs=b2_rep,
                        )
                    except TypeError:
                        rep = repair_batch_fn(
                            self.sp,
                            sb_real,
                            np.ascontiguousarray(w_all[:n_real], dtype=np.uint8),
                            genbutsu_3x34=(
                                None
                                if gb_real is None
                                else np.ascontiguousarray(gb_real, dtype=np.uint8)
                            ),
                            seed=base_s,
                        )
                    w_real = np.ascontiguousarray(rep["worlds_4x37"], dtype=np.uint8)
                    wv_real = np.ascontiguousarray(rep["world_valid"], dtype=np.uint8)
                    fur_pen = np.asarray(rep["furiten_penalty"], dtype=np.float32)
                    ll_real = np.where(
                        wv_real > 0, np.clip(ll_all[:n_real] + fur_pen, -12.0, 12.0), 0.0
                    ).astype(np.float32)
                elif any_rii:
                    w_real = np.ascontiguousarray(w_all[:n_real], dtype=np.uint8)
                    wv_real = np.ones((n_real, k_worlds), dtype=np.uint8)
                    ll_real = np.array(ll_all[:n_real], dtype=np.float32, copy=True)
                    for i in range(n_real):
                        _apply_riichi_checks_to_worlds(
                            w_real[i],
                            wv_real[i],
                            ll_real[i],
                            int(rii_masks[i]),
                            None if gb_real is None else gb_real[i],
                            check_tenpai=True,
                        )
                        ll_real[i] = np.where(wv_real[i] > 0, np.clip(ll_real[i], -12.0, 12.0), 0.0)
                else:
                    w_real = np.ascontiguousarray(w_all[:n_real], dtype=np.uint8)
                    wv_real = np.ones((n_real, k_worlds), dtype=np.uint8)
                    ll_real = np.clip(ll_all[:n_real], -12.0, 12.0).astype(np.float32)
            else:
                k_samp = self.k_prop if use_infonce else k_worlds
                def_samp = (
                    (
                        0
                        if def_count == 0
                        else _resolve_defensive_count(
                            k_samp, float(def_count) / max(float(k_worlds), 1.0)
                        )
                    )
                    if use_infonce
                    else def_count
                )
                gb_real = None if tok_pub is None else _extract_genbutsu_np(tok_pub[:n_real])
                if sample_b1b2_batch_fn is not None:
                    b1_real = (
                        None
                        if b1_p is None
                        else np.ascontiguousarray(b1_p[:n_real], dtype=np.float32)
                    )
                    if b2_w_probs is not None:
                        b2_real: np.ndarray | None = np.ascontiguousarray(
                            b2_w_probs[:n_real], dtype=np.float32
                        )
                    elif b2_w_logits is not None:
                        b2_real = np.ascontiguousarray(
                            _sigmoid_np(b2_w_logits[:n_real]), dtype=np.float32
                        )
                    else:
                        b2_real = None
                    gb_u8 = (
                        None if gb_real is None else np.ascontiguousarray(gb_real, dtype=np.uint8)
                    )
                    try:
                        sw_b = sample_b1b2_batch_fn(
                            self.sp,
                            sb_real,
                            b1_real,
                            b2_real,
                            K=k_samp,
                            seed=base_s,
                            defensive_temp=self.defensive_temp,
                            defensive_count=def_samp,
                            genbutsu_3x34=gb_u8,
                            b2_logit_bias=b2_logit_bias,
                        )
                    except TypeError:
                        if b2_w_probs is None and b2_w_logits is not None and b2_logit_bias != 0.0:
                            b2_fb: np.ndarray | None = np.ascontiguousarray(
                                _sigmoid_np(
                                    np.asarray(b2_w_logits[:n_real], dtype=np.float32)
                                    + np.float32(b2_logit_bias)
                                ),
                                dtype=np.float32,
                            )
                        else:
                            b2_fb = _apply_b2_logit_bias_probs_np(b2_real, b2_logit_bias)
                        sw_b = sample_b1b2_batch_fn(
                            self.sp,
                            sb_real,
                            b1_real,
                            b2_fb,
                            K=k_samp,
                            seed=base_s,
                            defensive_temp=self.defensive_temp,
                            defensive_count=def_samp,
                            genbutsu_3x34=gb_u8,
                        )
                    w_real = np.ascontiguousarray(sw_b["worlds_4x37"], dtype=np.uint8)
                    wv_real = np.ascontiguousarray(sw_b["world_valid"], dtype=np.uint8)
                    ll_real = np.where(
                        wv_real > 0,
                        np.clip(np.asarray(sw_b["log_lik_delta"], dtype=np.float32), -12.0, 12.0),
                        0.0,
                    ).astype(np.float32)
                else:
                    w_real = np.zeros((n_real, k_samp, 4, 37), dtype=np.uint8)
                    wv_real = np.zeros((n_real, k_samp), dtype=np.uint8)
                    ll_real = np.zeros((n_real, k_samp), dtype=np.float32)
                    for i in range(n_real):
                        sb = sb_real[i]
                        r_seed = (base_s + i * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
                        b1_i = (
                            None
                            if b1_p is None
                            else np.ascontiguousarray(b1_p[i], dtype=np.float32)
                        )
                        if b2_w_probs is not None:
                            b2_i = _apply_b2_logit_bias_probs_np(
                                np.ascontiguousarray(b2_w_probs[i], dtype=np.float32), b2_logit_bias
                            )
                        elif b2_w_logits is not None:
                            b2_i = np.ascontiguousarray(
                                _sigmoid_np(
                                    np.asarray(b2_w_logits[i], dtype=np.float32)
                                    + np.float32(b2_logit_bias)
                                ),
                                dtype=np.float32,
                            )
                        else:
                            b2_i = None
                        sw = self.mext.sample_conserved_worlds_b1_b2(
                            self.sp,
                            sb,
                            b1_probs=b1_i,
                            b2_wait_probs=b2_i,
                            K=k_samp,
                            seed=r_seed,
                            defensive_temp=self.defensive_temp,
                            defensive_count=def_samp,
                        )
                        w_u8 = np.asarray(sw["worlds_4x37"], dtype=np.uint8)
                        wv_u8 = np.asarray(sw["world_valid"], dtype=np.uint8)
                        ll_i = _compute_b1_residual_bayes_ll(
                            w_u8,
                            wv_u8,
                            b1_i,
                            np.asarray(sw["zone_sz"], dtype=np.int32),
                            def_count=def_samp,
                            def_temp=self.defensive_temp,
                            riichi_mask=int(sw["riichi_mask"]),
                            genbutsu_3x34=None if gb_real is None else gb_real[i],
                        )
                        w_real[i] = w_u8
                        wv_real[i] = wv_u8
                        ll_real[i] = ll_i

                if use_infonce:
                    if self.infonce_use_physics:
                        phys_fn = getattr(self.mext, "compute_world_physics_batch", None)
                        if phys_fn is None:
                            raise RuntimeError(
                                "`_mahcu_tpu_ext.compute_world_physics_batch` missing in this "
                                "build (required by physics-augmented InfoNCE rescorer)."
                            )
                        phys_np = np.ascontiguousarray(
                            phys_fn(self.sp, sb_real, w_real, wv_real, True),
                            dtype=np.uint32,
                        )
                        scores_ic = self._score_worlds_infonce(
                            enc_dev, w_real, n_real, world_phys_u32=phys_np
                        )
                    else:
                        scores_ic = self._score_worlds_infonce(enc_dev, w_real, n_real)
                    w_real, wv_real, ll_real, infonce_ess_out = _infonce_systematic_resample_np(
                        w_real,
                        wv_real,
                        scores_ic,
                        k_worlds,
                        self.infonce_temp,
                        base_s ^ 0xA0761D6478BD642F,
                        unique_pps=self.infonce_unique_pps,
                        min_ess_frac=self.infonce_min_ess_frac,
                    )
                    if k_worlds > k2_w:
                        # Unbiased nested K1 -> K2 subsampling: shuffle valid worlds per root so
                        # `[:k2_w]` never truncates away tail/defensive worlds behind certainty-first
                        # Unique-PPS or systematic-resampling order while keeping Stage-1 invariant.
                        perm_rng = np.random.default_rng(
                            (base_s ^ 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
                        )
                        for r_i in range(n_real):
                            n_v_i = int(np.sum(wv_real[r_i] > 0))
                            if n_v_i > 1:
                                p_i = perm_rng.permutation(n_v_i)
                                w_real[r_i, :n_v_i] = w_real[r_i, p_i]
                                wv_real[r_i, :n_v_i] = wv_real[r_i, p_i]
                                ll_real[r_i, :n_v_i] = ll_real[r_i, p_i]
                    nest_perm = None

            if nest_perm is not None:
                w_real = np.ascontiguousarray(w_real[:, nest_perm], dtype=np.uint8)
                wv_real = np.ascontiguousarray(wv_real[:, nest_perm], dtype=np.uint8)
                ll_real = np.ascontiguousarray(ll_real[:, nest_perm], dtype=np.float32)

            wvalid_out[:n_real] = wv_real
            ll_out[:n_real] = ll_real
            if not encode_priv_extra and not compute_dealin and not compute_ron_util:
                for i in range(n_real):
                    self._last_worlds[int(slots[i])] = (
                        sb_real[i],
                        np.ascontiguousarray(w_real[i, :k_store], dtype=np.uint8),
                        np.ascontiguousarray(wv_real[i, :k_store], dtype=np.uint8),
                        act_ids_np[i].copy(),
                    )
            elif inject_batch_fn is not None:
                try:
                    inj_b = inject_batch_fn(
                        self.sp,
                        sb_real,
                        w_real,
                        wv_real,
                        seed=base_s ^ 0x517CC1B727220A95,
                        payoff=self.payoff,
                        compute_dealin=compute_dealin,
                        compute_ron_util=compute_ron_util,
                    )
                except TypeError:
                    inj_b = inject_batch_fn(
                        self.sp,
                        sb_real,
                        w_real,
                        wv_real,
                        seed=base_s ^ 0x517CC1B727220A95,
                        payoff=self.payoff,
                        compute_dealin=compute_dealin,
                    )
                priv_out[:n_real] = np.asarray(inj_b["priv_extra_u16"], dtype=np.uint16)
                dealin_out[:n_real] = np.asarray(inj_b["deal_in_prob"], dtype=np.float32)
                if "ron_util_delta" in inj_b:
                    rud_out[:n_real] = np.asarray(inj_b["ron_util_delta"], dtype=np.float32)
                if "ron_util_delta_red5" in inj_b:
                    rud5_out[:n_real] = np.asarray(inj_b["ron_util_delta_red5"], dtype=np.float32)
                for i in range(n_real):
                    self._last_worlds[int(slots[i])] = (
                        sb_real[i],
                        np.ascontiguousarray(w_real[i, :k_store], dtype=np.uint8),
                        np.ascontiguousarray(wv_real[i, :k_store], dtype=np.uint8),
                        act_ids_np[i].copy(),
                    )
            else:
                for i in range(n_real):
                    sb = sb_real[i]
                    r_seed = (base_s + i * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
                    w_u8 = np.ascontiguousarray(w_real[i], dtype=np.uint8)
                    wv_u8 = np.ascontiguousarray(wv_real[i], dtype=np.uint8)
                    inj = self.mext.inject_worlds_priv_extra_and_dealin(
                        self.sp,
                        sb,
                        w_u8,
                        wv_u8,
                        seed=r_seed ^ 0x517CC1B727220A95,
                        payoff=self.payoff,
                    )
                    priv_out[i] = np.asarray(inj["priv_extra_u16"], dtype=np.uint16)
                    dealin_out[i] = np.asarray(inj["deal_in_prob"], dtype=np.float32)
                    if "ron_util_delta" in inj:
                        rud_out[i] = np.asarray(inj["ron_util_delta"], dtype=np.float32)
                    if "ron_util_delta_red5" in inj:
                        rud5_out[i] = np.asarray(inj["ron_util_delta_red5"], dtype=np.float32)
                    self._last_worlds[int(slots[i])] = (
                        sb,
                        np.ascontiguousarray(w_u8[:k_store], dtype=np.uint8),
                        np.ascontiguousarray(wv_u8[:k_store], dtype=np.uint8),
                        act_ids_np[i].copy(),
                    )
            for i in range(n_real, g_cnt):
                priv_out[i] = priv_out[n_real - 1]
                wvalid_out[i] = wvalid_out[n_real - 1]
                ll_out[i] = ll_out[n_real - 1]
                dealin_out[i] = dealin_out[n_real - 1]
                rud_out[i] = rud_out[n_real - 1]
                rud5_out[i] = rud5_out[n_real - 1]
        ret_d: dict[str, np.ndarray] = {
            "priv_extra": priv_out,
            "log_lik_delta": ll_out,
            "world_valid": wvalid_out,
            "deal_in_prob": dealin_out,
            "ron_util_delta": rud_out,
            "ron_util_delta_red5": rud5_out,
        }
        if infonce_ess_out is not None:
            ret_d["infonce_ess_frac"] = infonce_ess_out
        return ret_d
