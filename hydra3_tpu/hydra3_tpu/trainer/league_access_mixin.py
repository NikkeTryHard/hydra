"""League table access and cohort palette mixin."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..model import ParamsDict
from ..optim import (
    OptState,
    recover_gpa_primal_x,
)
from ..s3_symmetry import (
    project_s3_equiv_params,
)
from ..safetensors_io import (
    RETRO_RESIDUAL_KEYS,
    ensure_retro_residual_params,
    ensure_v73_wire_params,
    v73_wire_param_specs,
)
from .misc_helpers import (
    _reset_opt_first_moments,
)
from .packets import (
    TrainState,
)
from .raw_views import (
    RolloutInferParams,
    _build_rollout_infer_from_packed,
)


class _LeagueAccessMixin:
    def _ensure_on_device(self, params: ParamsDict) -> ParamsDict:
        """Skip `jax.device_put` (~3.1 ms) when every leaf is already committed on `self.device`."""
        sh = self._sharding
        dev = self.device
        for v in params.values():
            if isinstance(v, jax.Array):
                if v.committed and v.sharding == sh:
                    continue
                if v.committed:
                    devs = v.devices()
                    if len(devs) == 1 and next(iter(devs)) == dev:
                        continue
                return jax.device_put(params, dev)
            for leaf in jax.tree.leaves(v):
                if not isinstance(leaf, jax.Array):
                    return jax.device_put(params, dev)
                if leaf.committed and leaf.sharding == sh:
                    continue
                if leaf.committed:
                    devs = leaf.devices()
                    if len(devs) == 1 and next(iter(devs)) == dev:
                        continue
                return jax.device_put(params, dev)
        return params

    def _maybe_upgrade_v73_actor(self, params: ParamsDict) -> ParamsDict:
        """Auto zero-init upgrade a `wire_v6` or non-residual actor/league anchor in memory."""
        out = params
        if self._has_tok_ext:
            v73_keys = tuple(v73_wire_param_specs(self.actor_cfg).keys())
            if not all(k in out for k in v73_keys):
                upgraded = ensure_v73_wire_params(out, self.actor_cfg)
                out = {
                    k: (
                        jax.device_put(v, self._sharding) if (k in v73_keys and k not in out) else v
                    )
                    for k, v in upgraded.items()
                }
        if (
            self.actor_cfg.enable_event_gru
            and self.actor_cfg.retro_event_residual
            and not all(k in out for k in RETRO_RESIDUAL_KEYS)
        ):
            upgraded = ensure_retro_residual_params(out, self.actor_cfg)
            out = {
                k: (
                    jax.device_put(v, self._sharding)
                    if (k in RETRO_RESIDUAL_KEYS and k not in out)
                    else v
                )
                for k, v in upgraded.items()
            }
        return out

    def _get_opp_infer_for_slot(self, slot_idx: int, params: ParamsDict) -> RolloutInferParams:
        cached = self._opp_infer_pool_cache.get(slot_idx)
        if cached is not None and cached[0] is params:
            return cached[1]
        p = self._ensure_on_device(self._maybe_upgrade_v73_actor(params))
        ro_cached = self._opp_ro_pool_cache.get(slot_idx)
        if (
            self._can_pack_a
            and ro_cached is not None
            and ro_cached[0] is params
            and ro_cached[1] is not None
        ):
            s35 = None if self.actor_cfg.uses_per_tile_readout else self._pack_s35(p)
            inf = _build_rollout_infer_from_packed(p, self.actor_cfg, ro_cached[1], s35)
        else:
            inf = self._pack_actor_infer(p)
        self._opp_infer_pool_cache[slot_idx] = (params, inf)
        if inf.stacked_w is not None:
            self._opp_ro_pool_cache[slot_idx] = (
                params,
                inf.stacked_w,
                {**p, "_stacked_rollout_w": inf.stacked_w},
            )
        return inf

    def _get_opp_ro_for_slot(self, slot_idx: int, params: ParamsDict) -> ParamsDict:
        cached = self._opp_ro_pool_cache.get(slot_idx)
        if cached is not None and cached[0] is params and cached[2] is not None:
            return cached[2]
        p = self._ensure_on_device(self._maybe_upgrade_v73_actor(params))
        if self._pack_actor_ro is None:
            self._opp_ro_pool_cache[slot_idx] = (params, None, p)
            return p
        packed = (
            cached[1]
            if (cached is not None and cached[0] is params and cached[1] is not None)
            else self._pack_actor_ro(p)
        )
        ro_dict = {**p, "_stacked_rollout_w": packed}
        self._opp_ro_pool_cache[slot_idx] = (params, packed, ro_dict)
        return ro_dict

    def _get_opp_infer_any(self, slot_id: int, opp_list: list[ParamsDict]) -> RolloutInferParams:
        """Resolve `RolloutInferParams` for either live league slot `>= 0` or evicted sentinel `<= -2`."""
        s = int(slot_id)
        if s <= -2:
            ev_p, c_inf, c_ro = self._evicted_straggler_pool[s]
            if c_inf is not None:
                return c_inf
            p = self._ensure_on_device(self._maybe_upgrade_v73_actor(ev_p))
            if self._can_pack_a and c_ro is not None:
                s35 = None if self.actor_cfg.uses_per_tile_readout else self._pack_s35(p)
                inf = _build_rollout_infer_from_packed(p, self.actor_cfg, c_ro, s35)
            else:
                inf = self._pack_actor_infer(p)
                c_ro = inf.stacked_w
            self._evicted_straggler_pool[s] = (ev_p, inf, c_ro)
            return inf
        return self._get_opp_infer_for_slot(s, opp_list[s])

    def _get_opp_ro_any(self, slot_id: int, opp_list: list[ParamsDict]) -> ParamsDict:
        """Resolve rollout `ParamsDict` for either live league slot `>= 0` or evicted sentinel `<= -2`."""
        s = int(slot_id)
        if s <= -2:
            ev_p, c_inf, c_ro = self._evicted_straggler_pool[s]
            p = self._ensure_on_device(self._maybe_upgrade_v73_actor(ev_p))
            if self._pack_actor_ro is None:
                return p
            if c_ro is None:
                c_ro = self._pack_actor_ro(p)
                self._evicted_straggler_pool[s] = (ev_p, c_inf, c_ro)
            return {**p, "_stacked_rollout_w": c_ro}
        return self._get_opp_ro_for_slot(s, opp_list[s])

    def _gc_evicted_stragglers(self) -> None:
        """Free evicted straggler weights once zero live seats or pending quads reference them."""
        if not self._evicted_straggler_pool:
            return
        live_sent: set[int] = set()
        if self._seat_opp_slot is not None:
            for sos in self._seat_opp_slot:
                neg = sos[sos <= -2]
                if neg.size:
                    live_sent.update(int(x) for x in np.unique(neg).tolist())
        if self._crn_quad_pending_masks:
            for _hm4, sos4, _uc in self._crn_quad_pending_masks.values():
                neg = sos4[sos4 <= -2]
                if neg.size:
                    live_sent.update(int(x) for x in np.unique(neg).tolist())
        for k in list(self._evicted_straggler_pool.keys()):
            if k not in live_sent:
                self._evicted_straggler_pool.pop(k, None)

    def get_eval_actor(self, state: TrainState) -> ParamsDict:
        """Return decoupled slow eval EMA if active, else training `state.actor_ema`."""
        if self.rl_cfg.eval_ema_beta > 0.0 and self._actor_eval_ema is not None:
            return self._actor_eval_ema
        return state.actor_ema

    def get_gpa_primal_actor(self, state: TrainState) -> ParamsDict | None:
        """Recover re-projected Smooth GPA primal iterate `x` for checkpointing/eval, or None."""
        if (not self._use_actor_gpa) or (state.actor_opt.gpa_z is None):
            return None
        return recover_gpa_primal_x(
            state.actor,
            state.actor_opt.gpa_z,
            float(self.rl_cfg.actor_gpa_mu_y),
            self.actor_cfg,
            self.rl_cfg,
        )

    def _configure_pool_vr3(self, pool: Any) -> None:
        """Configure optional Wave-4 VR-3 C++ pool flags once per pool instance (mock-safe)."""
        pid = id(pool)
        if pid in self._configured_pool_ids:
            return
        self._configured_pool_ids.add(pid)
        rl_cfg = self.rl_cfg
        if bool(getattr(rl_cfg, "imag_deal_anti", False)) and hasattr(pool, "set_imag_deal_anti"):
            pool.set_imag_deal_anti(True)
        if bool(getattr(rl_cfg, "aivat_v28", False)) and hasattr(pool, "set_aivat_v28"):
            pool.set_aivat_v28(True, str(rl_cfg.aivat_vgrp_ckpt or rl_cfg.vgrp_ckpt or ""))
            if hasattr(pool, "set_aivat_u4"):
                pool.set_aivat_u4(self.u4_np)
        if self._use_draw_cv37 and hasattr(pool, "set_emit_draw_cv37"):
            pool_fa = getattr(pool, "privq_factorization_a", None)
            if callable(pool_fa):
                pool_fa = pool_fa()
            if pool_fa is not None and (not bool(pool_fa)):
                raise ValueError(
                    "DrawCV-37 requires MahCuTpuPool constructed with privq_factorization_a=True "
                    "(got pool.privq_factorization_a=False)"
                )
            pool.set_emit_draw_cv37(True)

    def set_eval_actor(self, params: ParamsDict, *, steps: int | None = None) -> None:
        """Initialize or restore decoupled slow eval EMA (separate buffer from `actor_ema`)."""
        p_in = project_s3_equiv_params(params) if self.actor_cfg.enable_s3_equiv else params
        self._actor_eval_ema = jax.tree.map(
            lambda x: jax.device_put(jnp.array(x, copy=True), self.device),
            p_in,
        )
        if steps is not None:
            self._eval_ema_steps = max(0, int(steps))

    def _resolve_kl_ref_params(
        self,
        state: TrainState,
        *,
        critic_only: bool = False,
        gen: int | None = None,
    ) -> ParamsDict:
        """Select active KL reference weights with zero extra TPU forward passes."""
        rl_cfg = self.rl_cfg
        if rl_cfg.kl_ref_frozen_bc:
            assert self._actor_kl_ref is not None
            return self._actor_kl_ref
        if rl_cfg.ref_reset_every > 0:
            if (self._actor_kl_ref is None) and (not critic_only):
                self._actor_kl_ref = jax.tree.map(jnp.copy, state.actor)
                if gen is not None:
                    self._last_kl_ref_gen = max(self._last_kl_ref_gen, int(gen) - 1)
            return self._actor_kl_ref if self._actor_kl_ref is not None else state.actor
        return state.actor_ema

    def _apply_periodic_kl_ref_reset(
        self,
        *,
        actor_p: ParamsDict,
        actor_opt: OptState,
        gen: int,
    ) -> OptState:
        """Snapshot current iterate `actor_p` into `_actor_kl_ref` and zero actor first moments."""
        self._actor_kl_ref = jax.tree.map(jnp.copy, actor_p)
        self._last_kl_ref_gen = int(gen)
        return _reset_opt_first_moments(actor_opt)

    def _should_sync_kl_ref(self, *, actor_stepped: bool, gen: int) -> bool:
        """Return True iff the KL reference weights & packed caches should refresh after `gen`."""
        rl_cfg = self.rl_cfg
        reset_every = int(rl_cfg.ref_reset_every)
        early_ev = int(getattr(rl_cfg, "ref_reset_early_every", 0))
        early_until = int(getattr(rl_cfg, "ref_reset_early_until_gen", 0))
        eff_reset_every = early_ev if (early_ev > 0 and gen <= early_until) else reset_every
        return bool(
            actor_stepped
            and (not rl_cfg.kl_ref_frozen_bc)
            and (reset_every <= 0 or (gen - self._last_kl_ref_gen) >= eff_reset_every)
        )

    @staticmethod
    def _edm2_key_for_sigma(sigma: float) -> str:
        scaled = float(sigma) * 100.0
        if abs(scaled - round(scaled)) < 1.0e-6:
            return f"edm2_{round(scaled):03d}"
        return f"edm2_{f'{float(sigma):.4f}'.rstrip('0').replace('.', '')}"

    def get_edm2_actors(self) -> dict[str, ParamsDict]:
        """Return dict mapping EDM2 profile names (e.g. 'edm2_005', 'edm2_010') to EMA params."""
        if (not self._enable_edm2_ema) or (self._actor_edm2_emas is None):
            return {}
        return {
            self._edm2_key_for_sigma(s): p for s, p in zip(self._edm2_sigmas, self._actor_edm2_emas)
        }

    def set_edm2_actors(
        self,
        actors: dict[str, ParamsDict] | list[ParamsDict] | tuple[ParamsDict, ...],
        *,
        step: int | None = None,
    ) -> None:
        """Initialize or restore dual EDM2 power-EMA buffers on device."""
        if isinstance(actors, dict):
            keys = [self._edm2_key_for_sigma(s) for s in self._edm2_sigmas]
            ordered = [actors[k] for k in keys if k in actors]
            if len(ordered) != 2:
                vals = list(actors.values())
                if len(vals) >= 2:
                    ordered = vals[:2]
                elif len(vals) == 1:
                    ordered = [vals[0], vals[0]]
                else:
                    return
        else:
            ordered = list(actors)[:2]
            if len(ordered) == 1:
                ordered = [ordered[0], ordered[0]]
            elif len(ordered) < 2:
                return
        if self.actor_cfg.enable_s3_equiv:
            ordered = [project_s3_equiv_params(p) for p in ordered]
        self._actor_edm2_emas = [
            jax.tree.map(
                lambda x: jax.device_put(jnp.array(x, copy=True), self.device),
                p,
            )
            for p in ordered
        ]
        if step is not None:
            self._edm2_step = max(0, int(step))

    def reset_edm2_emas(self, params: ParamsDict | None = None) -> None:
        """Reset EDM2 step counter to 0 and optionally re-seed both EMA buffers from `params`."""
        self._edm2_step = 0
        if params is None:
            self._actor_edm2_emas = None
        else:
            self.set_edm2_actors([params, params], step=0)

    def salt_host_rngs(self, seed: int) -> None:
        """Reseed host-side league and TV Bernoulli RNGs (e.g., salted by `start_gen` on resume)."""
        s = int(seed)
        self._league_rng = np.random.default_rng(s + 31337)
        if self._tv_ring is not None:
            self._tv_ring.rng = np.random.default_rng(s + 77)

    def on_league_evict(
        self,
        evict_idx: int,
        new_pool_len: int,
        evicted_params: ParamsDict | None = None,
    ) -> None:
        """T-L5 fix: preserve live evicted seats via negative sentinel `<= -2` until hanchan ends."""
        ei = int(evict_idx)
        if ei < 0:
            return
        n_rem = max(1, int(new_pool_len))
        self._seat_repl_hero_mask = None
        self._seat_repl_opp_slot = None
        self._seat_repl_minor_u8 = None
        self._seat_repl_sig = []
        if self._crn_quad_pending_masks:
            self._crn_quad_pending_masks = {
                q_key: val for q_key, val in self._crn_quad_pending_masks.items() if val[2] > 0
            }
        has_live_evicted = False
        if self._seat_opp_slot is not None:
            has_live_evicted = any(bool(np.any(sos == ei)) for sos in self._seat_opp_slot)
        if (not has_live_evicted) and self._crn_quad_pending_masks:
            has_live_evicted = any(
                bool(np.any(sos4 == ei))
                for (_hm4, sos4, _uc) in self._crn_quad_pending_masks.values()
            )

        sent_id: int | None = None
        if has_live_evicted and (evicted_params is not None):
            sent_id = self._next_evict_sentinel
            self._next_evict_sentinel -= 1
            c_inf_pair = self._opp_infer_pool_cache.get(ei)
            c_inf = (
                c_inf_pair[1]
                if (c_inf_pair is not None and c_inf_pair[0] is evicted_params)
                else None
            )
            c_ro_pair = self._opp_ro_pool_cache.get(ei)
            c_ro = (
                c_ro_pair[1] if (c_ro_pair is not None and c_ro_pair[0] is evicted_params) else None
            )
            self._evicted_straggler_pool[sent_id] = (evicted_params, c_inf, c_ro)

        def _remap_slot_arr(arr: np.ndarray) -> np.ndarray:
            out = arr.astype(np.int32, copy=True)
            gt_m = out > ei
            eq_m = out == ei
            if gt_m.any():
                out[gt_m] = out[gt_m] - 1
            if eq_m.any():
                if sent_id is not None:
                    out[eq_m] = sent_id
                else:
                    out[eq_m] = min(ei, n_rem - 1)
            live_m = out >= 0
            if live_m.any():
                out[live_m] = np.clip(out[live_m], 0, n_rem - 1)
            return out

        if self._seat_opp_slot is not None:
            for c in range(len(self._seat_opp_slot)):
                self._seat_opp_slot[c] = _remap_slot_arr(self._seat_opp_slot[c])
                if self._seat_hero_mask is not None and c < len(self._seat_hero_mask):
                    self._seat_hero_mask[c] = self._seat_opp_slot[c] == -1

        new_palettes: list[tuple[int, int, int]] = []
        new_pal_probs: list[tuple[float, float, float]] = []
        for idx_p, pal in enumerate(self._cohort_palette):
            remapped_p = [
                (s - 1 if s > ei else (-1 if s == ei else min(s, n_rem - 1))) for s in pal
            ]
            had_evicted = any(s < 0 for s in remapped_p)
            used_live = {s for s in remapped_p if s >= 0}
            fixed_p: list[int] = []
            for s in remapped_p:
                if s >= 0:
                    fixed_p.append(s)
                else:
                    cand = next((k for k in range(n_rem) if k not in used_live), min(ei, n_rem - 1))
                    used_live.add(cand)
                    fixed_p.append(cand)
            new_palettes.append((fixed_p[0], fixed_p[1], fixed_p[2]))
            if n_rem <= 1:
                new_pal_probs.append((1.0, 0.0, 0.0))
            elif had_evicted or idx_p >= len(self._cohort_palette_probs):
                new_pal_probs.append((1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0))
            else:
                new_pal_probs.append(self._cohort_palette_probs[idx_p])
        self._cohort_palette = new_palettes
        self._cohort_palette_probs = new_pal_probs
        self._cohort_cur_opp_slot = [int(p[0]) for p in self._cohort_palette]

        if self._crn_quad_pending_masks:
            self._crn_quad_pending_masks = {
                q_key: (hm4, _remap_slot_arr(sos4), used_cnt)
                for q_key, (hm4, sos4, used_cnt) in self._crn_quad_pending_masks.items()
            }
        self._opp_infer_pool_cache = {
            (k - 1 if k > ei else k): v
            for k, v in self._opp_infer_pool_cache.items()
            if k != ei and (k - 1 if k > ei else k) < n_rem
        }
        self._opp_ro_pool_cache = {
            (k - 1 if k > ei else k): v
            for k, v in self._opp_ro_pool_cache.items()
            if k != ei and (k - 1 if k > ei else k) < n_rem
        }
        self._opp_infer_cache = None
        self._opp_ro_cache = None
