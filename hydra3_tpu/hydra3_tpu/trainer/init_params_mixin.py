"""Model parameter initialization and upgrade mixin."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..decoupled_hlgauss_nap import (
    apply_nap_and_readout_cap_jax,
    apply_singular_clip_jax,
    extract_frob_norms_jax,
    safe_frob_norm_jax,
)
from ..model import ParamsDict
from ..s3_symmetry import (
    project_s3_equiv_params,
)
from .raw_views import (
    stamp_delta_u4,
)


class _InitParamsMixin:
    def set_init_event_gru_dw(self, actor_params: ParamsDict, *, force: bool = False) -> None:
        """Snapshot initial `actor.event_gru.dw1_w`/`dw2_w` for `dw1_cos_init`/`dw2_cos_init` telemetry."""
        if (not force) and (self._init_dw1_d is not None) and (self._init_dw2_d is not None):
            return
        if "event_gru.dw1_w" in actor_params:
            w1 = np.ascontiguousarray(
                np.asarray(jax.device_get(actor_params["event_gru.dw1_w"]), dtype=np.float32)
            )
            self._init_dw1_np = w1
            self._init_dw1_d = jax.device_put(jnp.asarray(w1, dtype=jnp.float32), self._sharding)
        if "event_gru.dw2_w" in actor_params:
            w2 = np.ascontiguousarray(
                np.asarray(jax.device_get(actor_params["event_gru.dw2_w"]), dtype=np.float32)
            )
            self._init_dw2_np = w2
            self._init_dw2_d = jax.device_put(jnp.asarray(w2, dtype=jnp.float32), self._sharding)

    def _clone_params_to_device(self, params: ParamsDict) -> ParamsDict:
        """Copy parameter dict onto `self._sharding` with independent non-donated device buffers."""
        return {
            k: jax.device_put(jnp.array(v, copy=True), self._sharding)
            for k, v in params.items()
            if not k.startswith("_")
        }

    def set_privq_init_params(self, privq_params: ParamsDict, *, force: bool = False) -> None:
        """Freeze an independent device copy of initial PrivQ weights for L2-Init regularization."""
        if (not force) and (self.privq_init_params is not None):
            return
        self.privq_init_params = self._clone_params_to_device(privq_params)

    def set_actor_init_params(self, actor_params: ParamsDict, *, force: bool = False) -> None:
        """Freeze an independent device copy of initial Actor weights for L2-Init regularization."""
        if (not force) and (self.actor_init_params is not None):
            return
        self.actor_init_params = self._clone_params_to_device(actor_params)

    def set_l2_init_params(
        self,
        *,
        privq_init: ParamsDict | None = None,
        actor_init: ParamsDict | None = None,
        force: bool = True,
    ) -> None:
        """Bridge hook used by train_tpu_v72.py to install/restore frozen L2-Init W_0 snapshots."""
        if privq_init is not None:
            self.set_privq_init_params(privq_init, force=force)
        if actor_init is not None:
            self.set_actor_init_params(actor_init, force=force)

    def set_nap_init_norms(
        self,
        *,
        actor_norms: Mapping[str, Any] | None = None,
        privq_norms: Mapping[str, Any] | None = None,
        force: bool = True,
    ) -> None:
        """Install or restore per-leaf float32 Frobenius norm targets for periodic NaP projection."""
        if actor_norms is not None and (force or self._actor_nap_init_norms is None):
            self._actor_nap_init_norms = {
                k: jax.device_put(jnp.asarray(float(v), dtype=jnp.float32), self._sharding)
                for k, v in actor_norms.items()
                if not str(k).startswith("_")
            }
        if privq_norms is not None and (force or self._privq_nap_init_norms is None):
            self._privq_nap_init_norms = {
                k: jax.device_put(jnp.asarray(float(v), dtype=jnp.float32), self._sharding)
                for k, v in privq_norms.items()
                if not str(k).startswith("_")
            }

    def _ensure_nap_init_norms(
        self, norms: dict[str, jax.Array] | None, cur_params: ParamsDict
    ) -> dict[str, jax.Array]:
        """Ensure per-leaf float32 Frobenius norm targets match `cur_params` keys on `self._sharding`."""
        if norms is None:
            raw = extract_frob_norms_jax(cur_params)
            return {
                k: jax.device_put(jnp.asarray(v, dtype=jnp.float32), self._sharding)
                for k, v in raw.items()
            }
        cur_keys = list(cur_params.keys())
        if len(norms) == len(cur_keys) and all(
            (k in norms)
            and isinstance(norms[k], jax.Array)
            and (norms[k].ndim == 0)
            and (norms[k].dtype == jnp.float32)
            and (norms[k].sharding == self._sharding)
            for k in cur_keys
        ):
            return norms
        out: dict[str, jax.Array] = {}
        for k, cur_v in cur_params.items():
            nv = norms.get(k)
            if nv is not None and jnp.asarray(nv).ndim == 0:
                out[k] = jax.device_put(jnp.asarray(nv, dtype=jnp.float32), self._sharding)
            else:
                out[k] = jax.device_put(
                    safe_frob_norm_jax(jnp.asarray(cur_v, dtype=jnp.float32)), self._sharding
                )
        return out

    def _nap_exclude_prefixes(self, *, is_privq: bool) -> tuple[str, ...]:
        """Return frozen subtree prefixes excluded from periodic NaP and SingularClip."""
        rl_cfg = self.rl_cfg
        if is_privq:
            if (
                (not bool(rl_cfg.use_q_boost))
                and float(rl_cfg.q_rk4_weight) <= 0.0
                and float(rl_cfg.q_mse_weight) <= 0.0
            ):
                return ("scorer.",)
            return ()
        skip_bh = (float(rl_cfg.b1_weight) <= 0.0) and (float(rl_cfg.b2_weight) <= 0.0)
        act_rk4_w = (
            float(rl_cfg.actor_rank4_weight)
            if float(getattr(rl_cfg, "actor_rank4_weight", -1.0)) >= 0.0
            else float(rl_cfg.rank4_weight)
        )
        act_hlg_w = (
            float(rl_cfg.actor_hlgauss_weight)
            if float(getattr(rl_cfg, "actor_hlgauss_weight", -1.0)) >= 0.0
            else float(rl_cfg.hlgauss_weight)
        )
        skip_vh = bool(rl_cfg.skip_actor_value_head or (act_rk4_w <= 0.0 and act_hlg_w <= 0.0))
        ex_list: list[str] = []
        if skip_bh:
            ex_list.append("belief.")
        if skip_vh:
            ex_list.append("critic.")
        return tuple(ex_list)

    def _get_nap_project_fn(self, *, is_privq: bool) -> Any:
        """Build cached donated JIT for periodic NaP 2D trunk projection (`readout_max_norm=None`)."""
        cached = self._nap_project_privq_fn if is_privq else self._nap_project_actor_fn
        if cached is not None:
            return cached
        rl_cfg = self.rl_cfg
        shrink_beta = float(rl_cfg.nap_shrink_beta)
        enable_s3 = bool(
            self.privq_cfg.enable_s3_equiv if is_privq else self.actor_cfg.enable_s3_equiv
        )
        ex_prefixes = self._nap_exclude_prefixes(is_privq=is_privq)

        def _post_s3_rescale(out_p: ParamsDict, init_n: dict[str, jax.Array]) -> ParamsDict:
            if not enable_s3:
                return out_p
            out_s3 = project_s3_equiv_params(out_p)
            if (
                ("belief." not in ex_prefixes)
                and ("belief.w_b1_red5" in out_s3)
                and ("belief.w_b1_red5" in init_n)
            ):
                w_r5 = out_s3["belief.w_b1_red5"]
                tn_r5 = jnp.asarray(init_n["belief.w_b1_red5"], dtype=jnp.float32)
                cur_n = safe_frob_norm_jax(w_r5)
                ok_r5 = (
                    jnp.isfinite(tn_r5)
                    & (tn_r5 > jnp.float32(1.0e-12))
                    & (cur_n > jnp.float32(1.0e-12))
                )
                scaled = (
                    w_r5.astype(jnp.float32) * (tn_r5 / jnp.where(ok_r5, cur_n, jnp.float32(1.0)))
                ).astype(w_r5.dtype)
                out_s3 = {**out_s3, "belief.w_b1_red5": jnp.where(ok_r5, scaled, w_r5)}
            return out_s3

        if shrink_beta > 0.0:

            @jax.jit(donate_argnums=(0,))
            def _nap_proj_sp(
                params: ParamsDict,
                init_norms: dict[str, jax.Array],
                rng_k: jax.Array,
            ) -> ParamsDict:
                out = apply_nap_and_readout_cap_jax(
                    params,
                    init_norms,
                    readout_max_norm=None,
                    exclude_prefixes=ex_prefixes,
                    shrink_beta=shrink_beta,
                    rng_key=rng_k,
                )
                return _post_s3_rescale(out, init_norms)

            fn: Any = _nap_proj_sp
        else:

            @jax.jit(donate_argnums=(0,))
            def _nap_proj_det(
                params: ParamsDict,
                init_norms: dict[str, jax.Array],
            ) -> ParamsDict:
                out = apply_nap_and_readout_cap_jax(
                    params,
                    init_norms,
                    readout_max_norm=None,
                    exclude_prefixes=ex_prefixes,
                    shrink_beta=0.0,
                    rng_key=None,
                )
                return _post_s3_rescale(out, init_norms)

            fn = _nap_proj_det

        if is_privq:
            self._nap_project_privq_fn = fn
        else:
            self._nap_project_actor_fn = fn
        return fn

    def _get_singular_clip_fn(self, *, is_privq: bool) -> Any:
        """Build cached donated JIT for periodic SVD SingularClip on 2D trunk matrices."""
        cached = self._singular_clip_privq_fn if is_privq else self._singular_clip_actor_fn
        if cached is not None:
            return cached
        c_max = float(self.rl_cfg.singular_clip_cmax)
        enable_s3 = bool(
            self.privq_cfg.enable_s3_equiv if is_privq else self.actor_cfg.enable_s3_equiv
        )
        ex_prefixes = self._nap_exclude_prefixes(is_privq=is_privq)

        @jax.jit(donate_argnums=(0,))
        def _sclip_proj(params: ParamsDict) -> ParamsDict:
            out = apply_singular_clip_jax(
                params,
                c_max=c_max,
                exclude_prefixes=ex_prefixes,
            )
            if enable_s3:
                out = project_s3_equiv_params(out)
            return out

        if is_privq:
            self._singular_clip_privq_fn = _sclip_proj
        else:
            self._singular_clip_actor_fn = _sclip_proj
        return _sclip_proj

    def _prepare_l2_init_params(
        self, init_params: ParamsDict | None, cur_params: ParamsDict
    ) -> ParamsDict:
        """Ensure frozen L2-Init reference matches `cur_params` keys on `self._sharding` (no donation alias)."""
        if init_params is None:
            return self._clone_params_to_device(cur_params)
        needs_rebuild = False
        for k, cur_v in cur_params.items():
            if k.startswith("_"):
                continue
            iv = init_params.get(k)
            if iv is None or (iv is cur_v) or (getattr(iv, "shape", None) != cur_v.shape):
                needs_rebuild = True
                break
            if not isinstance(iv, jax.Array) or (iv.sharding != self._sharding):
                needs_rebuild = True
                break
        if not needs_rebuild:
            return init_params
        out: ParamsDict = {}
        for k, cur_v in cur_params.items():
            if k.startswith("_"):
                continue
            iv = init_params.get(k)
            if iv is None or (iv is cur_v) or (getattr(iv, "shape", None) != cur_v.shape):
                out[k] = jax.device_put(jnp.array(cur_v, copy=True), self._sharding)
            elif isinstance(iv, jax.Array) and (iv.sharding == self._sharding):
                out[k] = iv
            else:
                out[k] = jax.device_put(jnp.array(iv, copy=True), self._sharding)
        return out

    def _stamp_multi_utility_views(
        self,
        v: dict[str, Any],
        seat_prof_id_g4: np.ndarray,
        *,
        actor_seat: np.ndarray | None = None,
        n_rows: int | None = None,
        stamp_priv: bool = True,
    ) -> None:
        """Stamp Hero `delta_u4` on `tok_pub[:, 38, 91:95]` and CTDE opp `du3` on `priv_extra[:, 35:38, 13:16]`."""
        if not self._use_multi_utility:
            return
        assert self._mu_delta_u4_u16 is not None and self._mu_ctde_du3_u16 is not None
        N = int(n_rows) if n_rows is not None else int(seat_prof_id_g4.shape[0])
        if N <= 0:
            return
        seats = (
            (np.asarray(actor_seat[:N], dtype=np.int32) & 3)
            if actor_seat is not None
            else (np.asarray(v["actor_seat"][:N], dtype=np.int32) & 3)
        )
        ar_n = np.arange(N, dtype=np.int32)
        prof_n4 = seat_prof_id_g4[:N]
        act_prof = prof_n4[ar_n, seats]
        du4_u16 = self._mu_delta_u4_u16[act_prof]
        tok_meta = v.get("tok_meta_u16")
        tok_p128 = v.get("tok_pub_pad128_u16")
        tok_p = v.get("tok_pub_u16")
        if tok_meta is not None:
            stamp_delta_u4(tok_meta, du4_u16, n_rows=N)
        if tok_p128 is not None:
            stamp_delta_u4(tok_p128, du4_u16, n_rows=N)
        if tok_p is not None and (tok_p128 is None or not np.shares_memory(tok_p, tok_p128)):
            stamp_delta_u4(tok_p, du4_u16, n_rows=N)
        if stamp_priv and self._ctde_priv_u4 and ("priv_extra_u16" in v):
            opp_seats = (seats[:, None] + np.array([1, 2, 3], dtype=np.int32)[None, :]) & 3
            opp_prof = prof_n4[ar_n[:, None], opp_seats]
            v["priv_extra_u16"][:N, 35:38, 13:16] = self._mu_ctde_du3_u16[opp_prof]
