"""Opponent model loading logic shared by `_OpponentAdapter`."""

from __future__ import annotations

import functools
import importlib
import inspect
from collections.abc import Callable
from typing import Any

import jax

from hydra3_tpu.ext.eval_ext.config import VALID_OPP_TYPES
from hydra3_tpu.ext.eval_ext.model_loaders import (
    _call_with_optional_precision,
    _extract_best_idx,
    _load_v72_infer_params,
    _make_v72_greedy_jit,
    _unpack_eps_flat,
)
from hydra3_tpu.ext.hydra711_net import (
    V71_ACTION_WIDTH,
    V71_MAX_LEGAL_CANDS,
    V71_SEQ_LEN,
    V71_TOKEN_WIDTH,
    hydra711_forward_batch,
    load_hydra711_params_and_config,
    pack_hydra711_params,
)
from hydra3_tpu.ext.hydra711_rollout_vmem import (
    V711_DEPTH,
    V711_FF,
    V711_HEADS,
    V711_WIDTH,
    Hydra711ScorerVmemWeights,
    Hydra711VmemWeights,
    pack_hydra711_scorer_vmem_weights,
    pack_hydra711_vmem_weights,
)


class _OpponentLoadMixin:
    """Model-loading methods for `_OpponentAdapter`."""

    def _load(self, opp_ckpt: str, opp_arch: str, rkops: dict[str, Any]) -> None:
        ot = self.opp_type
        self.vmem_weights: Any = None
        self.v71_scorer_weights: Hydra711ScorerVmemWeights | None = None
        self.v71_jit_packed: Callable[..., jax.Array] | None = None
        self.use_v71_cand_words: bool = False
        self.mortal_jit_nlc: Callable[..., jax.Array] | None = None
        self.mortal_jit_nchw: Callable[..., jax.Array] | None = None
        self.mortal_jit_packed: Callable[..., jax.Array] | None = None
        self.eps_jit_2d: Callable[..., jax.Array] | None = None
        self.eps_jit_flat: Callable[..., jax.Array] | None = None
        if ot == "v71":
            p_f32, v71_cfg = load_hydra711_params_and_config(opp_ckpt, precision="fp32")
            self.params = pack_hydra711_params(p_f32, self.opp_prec, device=self.device)
            prec = self.opp_prec
            v71_softcap = float(v71_cfg.logit_softcap)
            v71_rms_eps = float(v71_cfg.rms_eps)
            can_pallas_v71 = (
                self.use_pallas
                and prec == "bf16"
                and self.params.blk_qgkv_w.shape == (V711_DEPTH, 4 * V711_WIDTH, V711_WIDTH)
                and self.params.blk_ff0_w.shape == (V711_DEPTH, V711_FF, V711_WIDTH)
                and self.params.blk_q_norm.shape
                == (V711_DEPTH, V711_HEADS, V711_WIDTH // V711_HEADS)
            )
            if can_pallas_v71:
                self.vmem_weights = jax.device_put(
                    pack_hydra711_vmem_weights(self.params), self.sharding
                )
                self.v71_scorer_weights = jax.device_put(
                    pack_hydra711_scorer_vmem_weights(self.params), self.sharding
                )

            v71_net_mod = importlib.import_module("hydra3_tpu.ext.hydra711_net")
            v71_vmem_mod = importlib.import_module("hydra3_tpu.ext.hydra711_rollout_vmem")
            fwd_pallas: Callable[..., Any] | None = getattr(
                v71_net_mod, "hydra711_forward_pallas", None
            ) or getattr(v71_vmem_mod, "hydra711_forward_pallas", None)
            fwd_batch: Callable[..., Any] = hydra711_forward_batch
            fwd_active: Callable[..., Any] = (
                fwd_pallas if (can_pallas_v71 and fwd_pallas is not None) else fwd_batch
            )

            def _resolve_v71_sig(
                fn: Callable[..., Any],
            ) -> tuple[str | None, str | None, bool, bool, bool, bool, bool, bool, bool]:
                sig_params = inspect.signature(fn).parameters
                vm_kw = (
                    "packed_vmem_weights"
                    if "packed_vmem_weights" in sig_params
                    else ("vmem_weights" if "vmem_weights" in sig_params else None)
                )
                sc_kw = (
                    "packed_scorer_weights"
                    if "packed_scorer_weights" in sig_params
                    else ("scorer_weights" if "scorer_weights" in sig_params else None)
                )
                return (
                    vm_kw,
                    sc_kw,
                    "cand_words_u32" in sig_params,
                    "precision" in sig_params,
                    "use_pallas" in sig_params,
                    "cands" in sig_params,
                    "n_legal" in sig_params,
                    "logit_softcap" in sig_params,
                    "rms_eps" in sig_params,
                )

            (
                batch_vm_kw,
                batch_sc_kw,
                _,
                batch_has_prec,
                batch_has_pal,
                _,
                _,
                batch_has_softcap,
                batch_has_eps,
            ) = _resolve_v71_sig(fwd_batch)
            (
                act_vm_kw,
                act_sc_kw,
                act_has_cw,
                act_has_prec,
                act_has_pal,
                act_has_cands,
                act_has_n_leg,
                act_has_softcap,
                act_has_eps,
            ) = _resolve_v71_sig(fwd_active)
            use_pallas_flag = self.use_pallas
            self.use_v71_cand_words = can_pallas_v71 and act_has_cw

            @jax.jit
            def _v71_step(
                p: Any,
                vw: Hydra711VmemWeights | None,
                sw: Hydra711ScorerVmemWeights | None,
                tok: jax.Array,
                cands: jax.Array,
                n_leg: jax.Array,
            ) -> jax.Array:
                tok_3d = tok.reshape(-1, V71_SEQ_LEN, V71_TOKEN_WIDTH) if tok.ndim == 1 else tok
                cands_3d = (
                    cands.reshape(-1, V71_MAX_LEGAL_CANDS, V71_ACTION_WIDTH)
                    if cands.ndim == 1
                    else cands
                )
                kw: dict[str, Any] = {}
                if batch_has_prec:
                    kw["precision"] = prec
                if batch_has_pal:
                    kw["use_pallas"] = use_pallas_flag
                if batch_has_softcap:
                    kw["logit_softcap"] = v71_softcap
                if batch_has_eps:
                    kw["rms_eps"] = v71_rms_eps
                if batch_vm_kw is not None and vw is not None:
                    kw[batch_vm_kw] = vw
                if batch_sc_kw is not None and sw is not None:
                    kw[batch_sc_kw] = sw
                return _extract_best_idx(fwd_batch(p, tok_3d, cands_3d, n_leg, **kw))

            self.jit_fn = _v71_step

            if self.use_v71_cand_words:

                @jax.jit
                def _v71_step_packed(
                    p: Any,
                    vw: Hydra711VmemWeights | None,
                    sw: Hydra711ScorerVmemWeights | None,
                    tok: jax.Array,
                    cand_words_u32: jax.Array,
                    n_leg: jax.Array,
                ) -> jax.Array:
                    tok_3d = tok.reshape(-1, V71_SEQ_LEN, V71_TOKEN_WIDTH) if tok.ndim == 1 else tok
                    cw_3d = (
                        cand_words_u32.reshape(4, -1, V71_MAX_LEGAL_CANDS)
                        if cand_words_u32.ndim == 1
                        else cand_words_u32
                    )
                    kw: dict[str, Any] = {"cand_words_u32": cw_3d}
                    if act_has_prec:
                        kw["precision"] = prec
                    if act_has_pal:
                        kw["use_pallas"] = use_pallas_flag
                    if act_has_softcap:
                        kw["logit_softcap"] = v71_softcap
                    if act_has_eps:
                        kw["rms_eps"] = v71_rms_eps
                    if act_vm_kw is not None and vw is not None:
                        kw[act_vm_kw] = vw
                    if act_sc_kw is not None and sw is not None:
                        kw[act_sc_kw] = sw
                    if act_has_cands:
                        kw["cands"] = None
                    if act_has_n_leg:
                        kw["n_legal"] = n_leg
                    return _extract_best_idx(fwd_active(p, tok_3d, **kw))

                self.v71_jit_packed = _v71_step_packed
            return

        if ot == "v72":
            opp_cfg, opp_inf = _load_v72_infer_params(
                opp_ckpt,
                opp_arch,
                rkops,
                self.device,
                wire_version=self.opp_wire_version,
                cfg_override=self.opp_v72_cfg,
            )
            self.opp_v72_cfg = opp_cfg
            self.opp_wire_version = int(opp_cfg.wire_version)
            self.params = opp_inf
            self.jit_fn = _make_v72_greedy_jit(opp_cfg, rkops)
            return

        if ot == "mortal0308":
            mod = importlib.import_module("hydra3_tpu.ext.mortal_net")
            loader = getattr(mod, "load_mortal_v4_params", None) or getattr(
                mod, "load_mortal_params", None
            )
            synth_loader = getattr(mod, "make_synthetic_mortal_v4_params", None)
            fwd = getattr(mod, "mortal_v4_forward", None) or getattr(
                mod, "mortal_forward_batch", None
            )
            fwd_packed = getattr(mod, "mortal_v4_forward_packed", None)
            if loader is None or fwd is None:
                raise AttributeError(
                    "hydra3_tpu.ext.mortal_net must export load_mortal_v4_params and "
                    "mortal_v4_forward"
                )
            if opp_ckpt == "__synthetic__" and synth_loader is not None:
                p_raw = synth_loader()
            else:
                p_raw = _call_with_optional_precision(loader, opp_ckpt, precision=self.opp_prec)
            self.params = jax.device_put(p_raw, self.sharding)
            if self.use_pallas:
                try:
                    vmem_mod = importlib.import_module("hydra3_tpu.ext.mortal_b54_vmem")
                    pack_vmem = getattr(vmem_mod, "pack_mortal_b54_vmem_weights", None)
                    if pack_vmem is not None:
                        self.vmem_weights = jax.device_put(
                            pack_vmem(p_raw, precision=self.opp_prec), self.sharding
                        )
                except ImportError:
                    self.vmem_weights = None
            prec = self.opp_prec
            use_pallas = self.use_pallas
            fwd_sig = inspect.signature(fwd)
            has_nlc = "nlc" in fwd_sig.parameters
            has_vmem = "vmem_weights" in fwd_sig.parameters
            has_pallas = "use_pallas" in fwd_sig.parameters

            def _make_mortal_jit(nlc_flag: bool) -> Callable[..., jax.Array]:
                @jax.jit
                def _mortal_step(
                    p: Any,
                    vw: Any,
                    obs: jax.Array,
                    mask46: jax.Array,
                ) -> jax.Array:
                    kw: dict[str, Any] = {}
                    if "precision" in fwd_sig.parameters:
                        kw["precision"] = prec
                    if has_nlc:
                        kw["nlc"] = nlc_flag
                    if has_pallas:
                        kw["use_pallas"] = use_pallas
                    if has_vmem:
                        kw["vmem_weights"] = vw
                    return _extract_best_idx(fwd(p, obs, mask46, **kw))

                return _mortal_step

            self.mortal_jit_nlc = _make_mortal_jit(True)
            self.mortal_jit_nchw = _make_mortal_jit(False)
            if fwd_packed is not None:

                @jax.jit
                def _mortal_step_packed(
                    p: Any,
                    vw: Any,
                    obs_bin: jax.Array,
                    obs_cont: jax.Array,
                    mask46: jax.Array,
                ) -> jax.Array:
                    return _extract_best_idx(
                        fwd_packed(
                            p,
                            obs_bin,
                            obs_cont,
                            mask46,
                            precision=prec,
                            use_pallas=use_pallas,
                            vmem_weights=vw,
                        )
                    )

                self.mortal_jit_packed = _mortal_step_packed
            self.jit_fn = self.mortal_jit_nlc
            return

        if ot == "epsilon760":
            mod = importlib.import_module("hydra3_tpu.ext.epsilon_net")
            loader = getattr(mod, "load_epsilon_params", None) or getattr(
                mod, "load_epsilon_weights", None
            )
            fwd = getattr(mod, "epsilon_forward_batch", None) or getattr(
                mod, "epsilon_prism_forward", None
            )
            if loader is None or fwd is None:
                raise AttributeError(
                    "hydra3_tpu.ext.epsilon_net must export load_epsilon_params and "
                    "epsilon_forward_batch"
                )
            p_raw = _call_with_optional_precision(loader, opp_ckpt, precision=self.opp_prec)
            self.params = jax.device_put(p_raw, self.sharding)
            prec = self.opp_prec
            fwd_sig = inspect.signature(fwd)
            pos_params = [
                nm
                for nm, pr in fwd_sig.parameters.items()
                if pr.kind
                in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            takes_batch_dict = len(pos_params) <= 2

            use_pallas = self.use_pallas
            has_prec = "precision" in fwd_sig.parameters
            has_use_pallas = "use_pallas" in fwd_sig.parameters

            def _eps_kw() -> dict[str, Any]:
                kw: dict[str, Any] = {}
                if has_prec:
                    kw["precision"] = prec
                if has_use_pallas:
                    kw["use_pallas"] = use_pallas
                return kw

            def _eps_step_impl(p: Any, batch: Any) -> jax.Array:
                kw = _eps_kw()
                if takes_batch_dict or not isinstance(batch, dict):
                    return _extract_best_idx(fwd(p, batch, **kw))
                return _extract_best_idx(fwd(p, **batch, **kw))

            @functools.partial(jax.jit, static_argnums=(4,))
            def _eps_step_flat_impl(
                p: Any,
                flat_i32: jax.Array,
                flat_f32: jax.Array,
                flat_i16: jax.Array,
                spec: tuple[int, int, int, int, bool],
            ) -> jax.Array:
                batch = _unpack_eps_flat(flat_i32, flat_f32, flat_i16, spec)
                kw = _eps_kw()
                if takes_batch_dict:
                    return _extract_best_idx(fwd(p, batch, **kw))
                return _extract_best_idx(fwd(p, **batch, **kw))

            self.jit_fn = jax.jit(_eps_step_impl)
            self.eps_jit_flat = _eps_step_flat_impl
            if self.use_pallas:

                @functools.partial(jax.jit, static_argnums=(4,))
                def _eps_step_2d_impl(
                    p: Any,
                    i32_2d: jax.Array,
                    f32_2d: jax.Array,
                    i16_2d: jax.Array,
                    spec_2d: tuple[int, int, int, int],
                ) -> jax.Array:
                    bsz, max_ev, max_tr, max_act = spec_2d
                    batch_2d: dict[str, Any] = {
                        "eps_i32_2d": i32_2d,
                        "eps_f32_2d": f32_2d,
                        "eps_i16_2d": i16_2d,
                        "bsz": bsz,
                        "max_ev": max_ev,
                        "max_tr": max_tr,
                        "max_act": max_act,
                    }
                    return _extract_best_idx(fwd(p, batch_2d, **_eps_kw()))

                self.eps_jit_2d = _eps_step_2d_impl
            return

        raise ValueError(f"Unsupported opp_type={ot!r}; valid={sorted(VALID_OPP_TYPES)}")
