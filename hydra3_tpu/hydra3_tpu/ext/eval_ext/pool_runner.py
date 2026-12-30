"""Opponent adapter and native C++ `ExtEvalPool` factory."""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable
from typing import Any

import jax
import numpy as np

from hydra3_tpu.config import WIRE_VERSION_V72, V72ModelConfig
from hydra3_tpu.ext.eval_ext.config import ExtEvalConfig, ExtEvalPool
from hydra3_tpu.ext.eval_ext.opponent_load import _OpponentLoadMixin
from hydra3_tpu.ext.eval_ext.opponent_stage import _OpponentStageMixin
from hydra3_tpu.ext.mortal_net import MORTAL_SEQ_LEN


class _OpponentAdapter(_OpponentLoadMixin, _OpponentStageMixin):
    """Unified TPU-side opponent dispatcher for `mortal0308`, `epsilon760`, `v71`, `v72`."""

    def __init__(
        self,
        opp_type: str,
        opp_ckpt: str,
        opp_arch: str,
        opp_prec: str,
        rkops: dict[str, Any],
        device: jax.Device,
        *,
        use_packed_mortal: bool = True,
        use_pallas: bool | None = None,
        opp_wire_version: int = WIRE_VERSION_V72,
        opp_v72_cfg_override: V72ModelConfig | None = None,
    ) -> None:
        self.opp_type = opp_type
        self.opp_prec = opp_prec
        self.opp_wire_version = int(opp_wire_version)
        self.opp_v72_cfg: V72ModelConfig | None = opp_v72_cfg_override
        self.device = device
        self.sharding = jax.sharding.SingleDeviceSharding(device)
        self.use_packed_mortal = bool(use_packed_mortal)
        self.use_pallas = (
            (device.platform == "tpu")
            if use_pallas is None
            else (bool(use_pallas) and device.platform == "tpu")
        )
        self.params: Any = None
        self.jit_fn: Callable[..., jax.Array]
        self._load(opp_ckpt, opp_arch, rkops)

    def _run_mortal_obs(self, obs_d: jax.Array, mask46_d: jax.Array) -> jax.Array:
        is_nlc = obs_d.ndim == 3 and obs_d.shape[1] == MORTAL_SEQ_LEN
        fn = self.mortal_jit_nlc if is_nlc else self.mortal_jit_nchw
        assert fn is not None
        return fn(self.params, self.vmem_weights, obs_d, mask46_d)

    def _prep_host_arr(self, arr: np.ndarray, is_cpu: bool, *, flatten: bool = False) -> np.ndarray:
        src = np.array(arr, copy=True) if is_cpu else arr
        return src.reshape(-1) if flatten else src

    def _copy_dict_if_cpu(self, raw_b: dict[str, Any], is_cpu: bool) -> dict[str, Any]:
        if not is_cpu:
            return raw_b
        return {
            k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v)
            for k, v in raw_b.items()
        }


def create_ext_eval_pool(cfg: ExtEvalConfig, *, is_cpu: bool = False) -> ExtEvalPool:
    """Instantiate the native nanobind `ExtEvalPool` from `_mahcu_tpu_ext`."""
    try:
        mext = importlib.import_module("_mahcu_tpu_ext")
    except ImportError as exc:
        raise ImportError(
            "Native `_mahcu_tpu_ext` extension not found; build `hydra3_tpu/cpp` first."
        ) from exc
    pool_cls = getattr(mext, "ExtEvalPool", None)
    if pool_cls is None:
        raise AttributeError(
            "`_mahcu_tpu_ext.ExtEvalPool` is not bound yet; wire `ExtEvalPool` in "
            "`hydra3_tpu/cpp/mahcu_tpu_nb.cpp` matching the protocol in `eval_ext_tpu.py`."
        )
    del is_cpu
    opp_norm = str(cfg.opp_type).strip().lower()
    req_threads = int(cfg.num_threads)
    if req_threads <= 0:
        n_cpus = os.cpu_count() or 0
        if n_cpus > 0:
            if opp_norm == "mortal0308":
                # ExtWorkPool uses clean 256-iter spin + atomic::wait with no preemption cliff,
                # and Mortal sh==3 tree search is cache-latency-bound where Zen-4 2-way SMT
                # excels: 34 threads on 44-vCPU Colab v6e-1 leaves 10 vCPUs free for PJRT H2D
                # and concurrent Pass-2 encoding.
                req_threads = min(n_cpus, 34, max(4, n_cpus - 8))
            elif opp_norm == "epsilon760":
                # Epsilon-760 host SP + 2D packing benefits from Zen-4 SMT while preserving 16
                # free vCPUs on 44-vCPU Colab v6e-1 for PJRT 2-stage H2D overlap.
                req_threads = min(n_cpus, 28, max(4, n_cpus - 12))
            else:
                # Lighter v71/v72 wire encoding: empirical 12-16 thread ExtWorkPool sweet
                # spot avoids barrier/cache-line contention on large multi-core hosts.
                req_threads = min(n_cpus, 16, max(4, n_cpus // 2))
    base_kw: dict[str, Any] = {
        "tables_dir": str(cfg.tables_dir),
        "batch_per_cohort": int(cfg.cohort_batch),
        "num_cohorts": 2,
        "num_threads": req_threads,
        "opp_type": str(cfg.opp_type),
    }
    wv_kw: dict[str, Any] = {
        "hero_wire_version": int(cfg.cand_wire_version),
        "opp_wire_version": int(cfg.opp_wire_version),
    }
    need_v73 = (
        int(cfg.cand_wire_version) != WIRE_VERSION_V72
        or int(cfg.opp_wire_version) != WIRE_VERSION_V72
    )
    if opp_norm == "mortal0308":
        try:
            return pool_cls(**base_kw, **wv_kw, packed_mortal=True)
        except TypeError:
            if not need_v73:
                try:
                    return pool_cls(**base_kw, packed_mortal=True)
                except TypeError:
                    pass
    if opp_norm == "epsilon760":
        try:
            return pool_cls(**base_kw, **wv_kw, epsilon_rel_attr=True)
        except TypeError:
            if not need_v73:
                try:
                    return pool_cls(**base_kw, epsilon_rel_attr=True)
                except TypeError:
                    pass
    try:
        return pool_cls(**base_kw, **wv_kw)
    except TypeError:
        if need_v73:
            raise
    return pool_cls(**base_kw)
