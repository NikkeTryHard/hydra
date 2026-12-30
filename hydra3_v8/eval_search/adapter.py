"""Native belief search adapter binding C++ pool and host kernels to the coordinator."""

from __future__ import annotations

import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from hydra3_v8.eval_search.adapter_rollout import _AdapterRolloutMixin
from hydra3_v8.eval_search.adapter_sample import _AdapterSampleMixin
from hydra3_v8.eval_search.constants import _DEFENSIVE_WORLD_TEMP, _INFONCE_G_BUCKETS
from hydra3_v8.eval_search.host_waves import (
    _AsyncStage2H2DPipeline,
    _FlatBootSplitSpec,
    _FlatPubSplitSpec,
)
from hydra3_v8.eval_search.planning import (
    _device_put_tuple,
    _pad_to_gwave,
    _pick_infonce_g_bucket,
    _prefetch_d2h,
    _resolve_s2_buckets,
)


class NativeBeliefSearchAdapter(_AdapterSampleMixin, _AdapterRolloutMixin):
    """Adapter binding `_mahcu_tpu_ext.BeliefSearchPool` + `ExtEvalPool` to `DesignCSearchCoordinator`."""

    def __init__(
        self,
        mext: Any,
        eval_pool: Any,
        search_pool_cpp: Any,
        *,
        stage2_actor_fn: Callable[..., Any],
        stage2_boot_fn: Callable[..., Any] | None = None,
        actor_params: Any,
        privq_boot_params: Any = None,
        payoff: np.ndarray,
        sharding: Any,
        s2_cap: int = 512,
        s2_buckets: tuple[int, ...] | None = None,
        stage2_actor_flat_fn: Callable[..., Any] | None = None,
        stage2_actor_flat_jits: dict[int, Callable[..., Any]] | None = None,
        stage2_boot_flat_jits: dict[int, Callable[..., Any]] | None = None,
        stage2_vpub_fn: Callable[..., Any] | None = None,
        stage2_vpub_flat_jits: dict[int, Callable[..., Any]] | None = None,
        stage2_pub_split_specs: dict[int, _FlatPubSplitSpec] | None = None,
        stage2_boot_split_specs: dict[int, _FlatBootSplitSpec] | None = None,
        vpub_params: Any = None,
        style_actor_params: list[Any] | None = None,
        rollout_style_mode: str = "root",
        rollout_style_all_seats: bool = False,
        seed: int = 91000,
        bnet_sample_fn: Callable[..., Any] | None = None,
        bnet_params: Any = None,
        infonce_score_fn: Callable[..., Any] | None = None,
        infonce_params: Any = None,
        k_prop: int = 0,
        infonce_temp: float = 1.0,
        infonce_unique_pps: bool = False,
        infonce_min_ess_frac: float = 0.0,
        infonce_use_physics: bool = False,
        defensive_temp: float = _DEFENSIVE_WORLD_TEMP,
        vgrp_oracle: Any = None,
        open_leaf_mode: str = "privq",
        oracle_belief: bool = False,
        compact_active_lanes: bool = True,
        is_cpu_platform: bool | None = None,
        async_h2d: bool | None = None,
    ) -> None:
        self.mext = mext
        self.eval_pool = eval_pool
        self.sp = search_pool_cpp
        self.stage2_actor_fn = stage2_actor_fn
        self.stage2_actor_flat_fn = stage2_actor_flat_fn
        self.stage2_actor_flat_jits: dict[int, Callable[..., Any]] = dict(
            stage2_actor_flat_jits or {}
        )
        self.stage2_boot_flat_jits: dict[int, Callable[..., Any]] = dict(
            stage2_boot_flat_jits or {}
        )
        self.stage2_boot_fn = stage2_boot_fn
        self.stage2_vpub_fn = stage2_vpub_fn
        self.stage2_vpub_flat_jits: dict[int, Callable[..., Any]] = dict(
            stage2_vpub_flat_jits or {}
        )
        self._stage2_pub_split_specs: dict[int, _FlatPubSplitSpec] = dict(
            stage2_pub_split_specs or {}
        )
        self._stage2_boot_split_specs: dict[int, _FlatBootSplitSpec] = dict(
            stage2_boot_split_specs or {}
        )
        self._bf16_np_dtype: np.dtype[Any] | None = None
        self.vpub_params = actor_params if vpub_params is None else vpub_params
        self.actor_params = actor_params
        self.style_actor_params: list[Any] = list(style_actor_params or [])
        self.rollout_style_mode: str = str(rollout_style_mode)
        self.rollout_style_all_seats: bool = bool(rollout_style_all_seats)
        self.privq_boot_params = privq_boot_params
        self.payoff = np.asarray(payoff, dtype=np.float32)
        self.sharding = sharding
        self.s2_cap = int(s2_cap)
        self.sp_batch_size = int(getattr(search_pool_cpp, "batch_size", max(512, self.s2_cap)))
        if (
            stage2_actor_flat_fn is not None
            and self.sp_batch_size not in self.stage2_actor_flat_jits
        ):
            self.stage2_actor_flat_jits[self.sp_batch_size] = stage2_actor_flat_fn
        if s2_buckets is None:
            self.s2_buckets = _resolve_s2_buckets(self.s2_cap)
        else:
            filt = sorted({int(x) for x in s2_buckets if 0 < int(x) <= self.sp_batch_size})
            self.s2_buckets = tuple(filt) if filt else (self.s2_cap,)
        self.seed = int(seed)
        self.bnet_sample_fn = bnet_sample_fn
        self.bnet_params = bnet_params
        self.infonce_score_fn = infonce_score_fn
        self.infonce_params = infonce_params
        self.k_prop = int(k_prop)
        self.infonce_temp = float(infonce_temp)
        self.infonce_unique_pps = bool(infonce_unique_pps)
        self.infonce_min_ess_frac = float(infonce_min_ess_frac)
        self.infonce_use_physics = bool(infonce_use_physics)
        self.defensive_temp = float(defensive_temp)
        self.vgrp_oracle = vgrp_oracle
        self.open_leaf_mode = str(open_leaf_mode)
        self.oracle_belief = bool(oracle_belief)
        self.compact_active_lanes = bool(compact_active_lanes)
        if is_cpu_platform is None:
            dev_set = getattr(sharding, "device_set", None)
            self._is_cpu_platform = bool(
                dev_set and all(getattr(d, "platform", "") == "cpu" for d in dev_set)
            )
        else:
            self._is_cpu_platform = bool(is_cpu_platform)
        self._load_wave_supports_active_bucket: bool | None = None
        self._step_wave_supports_skip_hero: bool | None = None
        self._zeros_ban_dev: dict[int, Any] = {}
        self._async_h2d: bool = (
            bool(async_h2d)
            if async_h2d is not None
            else ((not self._is_cpu_platform) and (sharding is not None))
        )
        self._h2d_exec: ThreadPoolExecutor | None = None
        self._prep_exec: ThreadPoolExecutor | None = None
        self.active_cohort: int = 0
        self._call_seq: int = 0
        self._last_worlds: dict[int, tuple[bytes, np.ndarray, np.ndarray, np.ndarray]] = {}

    def _get_bf16_np_dtype(self) -> np.dtype[Any]:
        if self._bf16_np_dtype is None:
            import jax.numpy as jnp

            self._bf16_np_dtype = np.dtype(jnp.bfloat16)
        return self._bf16_np_dtype

    def _get_h2d_exec(self) -> ThreadPoolExecutor:
        if self._h2d_exec is None:
            self._h2d_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="s2-h2d")
        return self._h2d_exec

    def _get_prep_exec(self) -> ThreadPoolExecutor:
        if self._prep_exec is None:
            self._prep_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="s2-prep")
        return self._prep_exec

    def close(self) -> None:
        ex = getattr(self, "_h2d_exec", None)
        if ex is not None:
            self._h2d_exec = None
            ex.shutdown(wait=True)
        pex = getattr(self, "_prep_exec", None)
        if pex is not None:
            self._prep_exec = None
            pex.shutdown(wait=True)

    def __del__(self) -> None:
        if not sys.is_finalizing():
            self.close()

    def _get_zeros_ban_dev(self, bucket: int) -> Any:
        """Return pre-allocated device-resident all-False `ban_rii` mask of length `bucket`."""
        arr = self._zeros_ban_dev.get(bucket)
        if arr is None:
            import jax

            arr = jax.device_put(np.zeros((bucket,), dtype=np.bool_), self.sharding)
            self._zeros_ban_dev[bucket] = arr
        return arr

    def _score_worlds_infonce(
        self,
        enc_dev: Any,
        worlds_prop: np.ndarray,
        n_real: int,
        world_phys_u32: np.ndarray | None = None,
    ) -> np.ndarray:
        """Score `[n_real, k_prop, 4, 37]` proposal worlds via static-bucketed InfoNCE JIT."""
        import jax

        assert self.infonce_score_fn is not None and self.infonce_params is not None
        k_p = int(worlds_prop.shape[1])
        scores_out = np.zeros((n_real, k_p), dtype=np.float32)
        if n_real <= 0:
            return scores_out
        use_phys = bool(self.infonce_use_physics)
        if use_phys:
            if world_phys_u32 is None:
                raise ValueError("world_phys_u32 must be provided when infonce_use_physics=True")
            if (
                world_phys_u32.ndim != 4
                or int(world_phys_u32.shape[0]) < n_real
                or world_phys_u32.shape[1:] != (k_p, 3, 4)
            ):
                raise ValueError(
                    f"Expected world_phys_u32 shape ({n_real}, {k_p}, 3, 4), "
                    f"got {world_phys_u32.shape}"
                )
        enc_is_dev = isinstance(enc_dev, jax.Array)
        enc_host_full = None if enc_is_dev else np.asarray(enc_dev)
        max_b = _INFONCE_G_BUCKETS[-1]
        chunks = [(off, min(n_real, off + max_b)) for off in range(0, n_real, max_b)]
        ic_exec = self._get_h2d_exec() if (self._async_h2d and len(chunks) > 1) else None
        ic_pipe = _AsyncStage2H2DPipeline(ic_exec)

        def _make_ic_runner(span: tuple[int, int]) -> Callable[[], Any]:
            off, end = span
            m_n = end - off
            b_ic = _pick_infonce_g_bucket(m_n)
            w_sub = np.ascontiguousarray(worlds_prop[off:end], dtype=np.uint8)
            w_pad = _pad_to_gwave(w_sub, b_ic)
            phys_pad: np.ndarray | None = None
            if use_phys:
                assert world_phys_u32 is not None
                phys_sub = np.ascontiguousarray(world_phys_u32[off:end], dtype=np.uint32)
                if m_n < b_ic:
                    phys_pad = np.zeros((b_ic, k_p, 3, 4), dtype=np.uint32)
                    phys_pad[:m_n] = phys_sub
                else:
                    phys_pad = phys_sub
            if enc_is_dev:
                if off == 0 and end == n_real and int(enc_dev.shape[0]) == b_ic:
                    e_pad = enc_dev
                else:
                    e_sub = enc_dev[off:end]
                    if m_n < b_ic:
                        import jax.numpy as jnp

                        e_pad = jnp.concatenate(
                            [e_sub, jnp.repeat(e_sub[:1], b_ic - m_n, axis=0)], axis=0
                        )
                    else:
                        e_pad = e_sub

                def _run_ic_dev() -> Any:
                    assert self.infonce_score_fn is not None and self.infonce_params is not None
                    if use_phys:
                        assert phys_pad is not None
                        w_d, p_d = _device_put_tuple((w_pad, phys_pad), self.sharding)
                        sc_d = self.infonce_score_fn(self.infonce_params, e_pad, w_d, p_d)
                    else:
                        (w_d,) = _device_put_tuple((w_pad,), self.sharding)
                        sc_d = self.infonce_score_fn(self.infonce_params, e_pad, w_d)
                    _prefetch_d2h(sc_d)
                    return sc_d

                return _run_ic_dev

            assert enc_host_full is not None
            e_pad_h = _pad_to_gwave(np.ascontiguousarray(enc_host_full[off:end]), b_ic)

            def _run_ic_host() -> Any:
                assert self.infonce_score_fn is not None and self.infonce_params is not None
                if use_phys:
                    assert phys_pad is not None
                    e_d, w_d, p_d = _device_put_tuple((e_pad_h, w_pad, phys_pad), self.sharding)
                    sc_d = self.infonce_score_fn(self.infonce_params, e_d, w_d, p_d)
                else:
                    e_d, w_d = _device_put_tuple((e_pad_h, w_pad), self.sharding)
                    sc_d = self.infonce_score_fn(self.infonce_params, e_d, w_d)
                _prefetch_d2h(sc_d)
                return sc_d

            return _run_ic_host

        def _drain_ic_chunk(span: tuple[int, int], sc_d: Any) -> None:
            off, end = span
            scores_out[off:end] = np.asarray(jax.device_get(sc_d), dtype=np.float32)[: end - off]

        ic_pipe.run_pipelined(chunks, _make_ic_runner, _drain_ic_chunk)
        return scores_out

    def eval_live_wall_le3(self, game_indices: np.ndarray, k_worlds: int) -> dict[str, np.ndarray]:
        """Evaluate exact C++ liveWall <= 3 Haitei / Keiten / Haitei-Zurashi solver."""
        lw3_fn = getattr(self.mext, "eval_live_wall_le3_batch", None)
        slots = np.asarray(game_indices, dtype=np.int32).reshape(-1)
        g_cnt = int(slots.size)
        if lw3_fn is None or g_cnt == 0:
            return {
                "is_active": np.zeros((g_cnt,), dtype=np.uint8),
                "action_util": np.zeros((g_cnt, k_worlds, 32), dtype=np.float32),
            }
        sb_list: list[bytes] = []
        w_sub = np.zeros((g_cnt, k_worlds, 4, 37), dtype=np.uint8)
        wv_sub = np.zeros((g_cnt, k_worlds), dtype=np.uint8)
        for li, gi in enumerate(slots):
            sb, w_u8, wv_u8, _ = self._last_worlds[int(gi)]
            sb_list.append(sb)
            if int(w_u8.shape[0]) == 1 and k_worlds > 1:
                w_sub[li] = np.broadcast_to(w_u8, (k_worlds, 4, 37))
                wv_sub[li] = np.broadcast_to(wv_u8, (k_worlds,))
            else:
                w_sub[li] = w_u8[:k_worlds]
                wv_sub[li] = wv_u8[:k_worlds]
        self._call_seq += 1
        return lw3_fn(
            self.sp,
            sb_list,
            w_sub,
            world_valid=wv_sub,
            seed=(self.seed ^ (self._call_seq * 0x2545F4914F6CDD1D)) & ((1 << 64) - 1),
            payoff=self.payoff,
        )

    def compute_dealin_batch(
        self,
        game_indices: np.ndarray,
        k_worlds: int,
        *,
        compute_ron_util: bool = True,
        seed: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Compute DealIn & optional Oorasu V_GRP Ron utility delta ONLY on escalated roots x K2."""
        slots = np.asarray(game_indices, dtype=np.int32).reshape(-1)
        g_cnt = int(slots.size)
        if g_cnt == 0:
            return {
                "deal_in_prob": np.zeros((0, 34), dtype=np.float32),
                "ron_util_delta": np.zeros((0, 34), dtype=np.float32),
                "ron_util_delta_red5": np.zeros((0, 3), dtype=np.float32),
            }
        sb_list: list[bytes] = []
        w_sub = np.zeros((g_cnt, k_worlds, 4, 37), dtype=np.uint8)
        wv_sub = np.zeros((g_cnt, k_worlds), dtype=np.uint8)
        for li, gi in enumerate(slots):
            sb, w_u8, wv_u8, _ = self._last_worlds[int(gi)]
            sb_list.append(sb)
            if int(w_u8.shape[0]) == 1 and k_worlds > 1:
                w_sub[li] = np.broadcast_to(w_u8, (k_worlds, 4, 37))
                wv_sub[li] = np.broadcast_to(wv_u8, (k_worlds,))
            else:
                w_sub[li] = w_u8[:k_worlds]
                wv_sub[li] = wv_u8[:k_worlds]
        if seed is not None:
            base_s = int(seed) & ((1 << 64) - 1)
        else:
            self._call_seq += 1
            base_s = (self.seed ^ (self._call_seq * 0x632BE59BD9B4E019)) & ((1 << 64) - 1)
        inject_batch_fn = getattr(self.mext, "inject_worlds_priv_extra_and_dealin_batch", None)
        if inject_batch_fn is not None:
            try:
                inj_b = inject_batch_fn(
                    self.sp,
                    sb_list,
                    w_sub,
                    wv_sub,
                    seed=base_s,
                    payoff=self.payoff,
                    compute_dealin=True,
                    compute_ron_util=bool(compute_ron_util),
                    encode_priv_extra=False,
                )
            except TypeError:
                try:
                    inj_b = inject_batch_fn(
                        self.sp,
                        sb_list,
                        w_sub,
                        wv_sub,
                        seed=base_s,
                        payoff=self.payoff,
                        compute_dealin=True,
                        compute_ron_util=bool(compute_ron_util),
                    )
                except TypeError:
                    inj_b = inject_batch_fn(
                        self.sp,
                        sb_list,
                        w_sub,
                        wv_sub,
                        seed=base_s,
                        payoff=self.payoff,
                        compute_dealin=True,
                    )
            return {
                "deal_in_prob": np.asarray(inj_b["deal_in_prob"], dtype=np.float32),
                "ron_util_delta": (
                    np.asarray(inj_b["ron_util_delta"], dtype=np.float32)
                    if "ron_util_delta" in inj_b
                    else np.zeros((g_cnt, 34), dtype=np.float32)
                ),
                "ron_util_delta_red5": (
                    np.asarray(inj_b["ron_util_delta_red5"], dtype=np.float32)
                    if "ron_util_delta_red5" in inj_b
                    else np.zeros((g_cnt, 3), dtype=np.float32)
                ),
            }
        dealin_out = np.zeros((g_cnt, 34), dtype=np.float32)
        rud_out = np.zeros((g_cnt, 34), dtype=np.float32)
        rud5_out = np.zeros((g_cnt, 3), dtype=np.float32)
        for i in range(g_cnt):
            r_seed = (base_s + i * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
            inj = self.mext.inject_worlds_priv_extra_and_dealin(
                self.sp,
                sb_list[i],
                w_sub[i],
                wv_sub[i],
                seed=r_seed,
                payoff=self.payoff,
            )
            dealin_out[i] = np.asarray(inj["deal_in_prob"], dtype=np.float32)
            if "ron_util_delta" in inj:
                rud_out[i] = np.asarray(inj["ron_util_delta"], dtype=np.float32)
            if "ron_util_delta_red5" in inj:
                rud5_out[i] = np.asarray(inj["ron_util_delta_red5"], dtype=np.float32)
        return {
            "deal_in_prob": dealin_out,
            "ron_util_delta": rud_out,
            "ron_util_delta_red5": rud5_out,
        }
