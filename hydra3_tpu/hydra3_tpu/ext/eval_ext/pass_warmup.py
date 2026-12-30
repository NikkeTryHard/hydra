"""Pass warmup methods for hero JITs, opponent buckets, and Epsilon shapes."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

import jax
import numpy as np

from hydra3_tpu.config import CAND_FEAT_COLS_V73, TOK_EXT_COLS_V73
from hydra3_tpu.ext.eval_ext.model_loaders import _pack_eps_dict_to_flat
from hydra3_tpu.ext.eval_ext.pool_runner import _OpponentAdapter
from hydra3_tpu.ext.eval_ext.tail_merge import _resolve_eps_warmup_plan


class _PassWarmupMixin:
    """Warmup methods for the pass runner."""

    def _warmup_hero_and_opp(self):
        if (not self.is_cpu) or self.cfg.warmup_on_cpu:
            if (self.hero_action_selector is None) and (
                id(self.pass_hero_jit) not in self.warmed_hero_jits
            ):
                for b in self.buckets:
                    bi = int(b)
                    hero_w_raw: tuple[np.ndarray, ...] = (
                        np.zeros((bi * 39 * 128,), dtype=np.uint16),
                        np.zeros((bi, self.hero_cfg.max_events), dtype=np.uint32),
                        np.zeros((bi,), dtype=np.int32),
                        np.full((bi, 32, 16), -1, dtype=np.int8),
                        np.ones((bi,), dtype=np.int32),
                    )
                    if self.hero_cfg.has_tok_ext:
                        hero_w_raw = hero_w_raw + (
                            np.zeros((bi * 39 * TOK_EXT_COLS_V73,), dtype=np.uint16),
                        )
                        if self.hero_cfg.has_cand_feat:
                            hero_w_raw = hero_w_raw + (
                                np.zeros((bi * 32 * CAND_FEAT_COLS_V73,), dtype=np.uint16),
                            )
                    hero_w_dev = jax.device_put(hero_w_raw, self.sh)
                    jax.block_until_ready(self.pass_hero_jit(self.pass_hero_inf, *hero_w_dev))
                self.warmed_hero_jits.add(id(self.pass_hero_jit))
            if not self.session.opp_warmed:
                self.opp_adapter.warmup_buckets(self.merged_opp_buckets, self.p2_buckets)
                self.session.opp_warmed = True

    def _warmup_eps_if_needed(self, initial_preps: list[dict[str, Any]]):
        sample_ob: dict[str, Any] | None = next(
            (p["opp_batch"] for p in initial_preps if isinstance(p.get("opp_batch"), dict)),
            None,
        )
        use_2d_eps_warmup = (
            any(isinstance(p.get("opp_batch_2d"), dict) for p in initial_preps)
            and isinstance(self.opp_adapter, _OpponentAdapter)
            and self.opp_adapter.eps_jit_2d is not None
        )
        use_flat_eps_warmup = (not use_2d_eps_warmup) and any(
            isinstance(p.get("opp_batch_flat"), dict) for p in initial_preps
        )
        if (
            (not self.session.eps_warmed)
            and self.opp_type == "epsilon760"
            and ((not self.is_cpu) or self.cfg.warmup_on_cpu)
            and self.opp_adapter_override is None
            and sample_ob is not None
        ):
            pack_eps_2d_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None
            if use_2d_eps_warmup:
                vmem_mod = importlib.import_module("hydra3_tpu.ext.epsilon_vmem")
                pack_eps_2d_fn = vmem_mod.pack_eps_dict_to_2d
            eps_warmup_buckets, eps_warmup_shapes = _resolve_eps_warmup_plan(
                self.pool_opp_buckets, force_max_bucket=self.eps_force_max_bucket
            )
            for bi in eps_warmup_buckets:
                for ev_m, tr_m, act_m in eps_warmup_shapes:
                    w_batch: dict[str, Any] = {}
                    for k, v in sample_ob.items():
                        if not isinstance(v, np.ndarray):
                            w_batch[k] = v
                            continue
                        shp = list(v.shape)
                        shp[0] = int(bi)
                        if k in ("event_cat", "event_scalar"):
                            shp[1] = ev_m
                        elif k == "rel_codes":
                            shp[1] = 39 + ev_m
                            shp[2] = 39 + ev_m
                        elif k == "rel_attr":
                            shp[1] = 39 + ev_m
                            shp[2] = 9
                        elif k in (
                            "trans_cat",
                            "trans_scalar",
                            "trans_code",
                            "trans_flags",
                            "discard_exact",
                        ):
                            shp[1] = tr_m
                        elif k in ("action_col", "action_exact", "prior"):
                            shp[1] = act_m
                        arr = np.zeros(tuple(shp), dtype=v.dtype)
                        if k == "n_events":
                            arr[:] = ev_m
                        elif k == "n_actions":
                            arr[:] = min(act_m, 14)
                        elif k == "rel_attr":
                            arr[:, 0, 2] = ev_m + 1
                        w_batch[k] = arr
                    w_prep: dict[str, Any] = {"n_opp": int(bi), "opp_batch": w_batch}
                    if pack_eps_2d_fn is not None:
                        w_prep["opp_batch_2d"] = pack_eps_2d_fn(w_batch)
                    elif use_flat_eps_warmup:
                        w_prep["opp_batch_flat"] = _pack_eps_dict_to_flat(w_batch)
                    out_w = self.opp_adapter.put_and_launch(w_prep, False)
                    if out_w is not None:
                        out_w.block_until_ready()
            self.session.eps_warmed = True
