"""CRN counterfactual fork execution mixin."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..eval_tpu import (
    _call_slices_fn,
    _get_flat_part_slices_fn,
)
from ..model import ParamsDict
from .boot_capability_helpers import (
    _supports_compute_aivat,
    _supports_stop_at_kyoku,
)
from .crn_forks.cohort_runs import (
    run_single_cohort_forks,
    run_two_cohort_forks,
)
from .crn_forks.root_actions import (
    select_crn_root_actions,
)
from .crn_forks.runtime import (
    ForkRuntime,
)
from .infer_params import (
    BootValInferParams,
)
from .league_metrics_helpers import (
    _put_tuple,
)
from .raw_views import (
    RolloutInferParams,
)


class _RunCrnForksMethodMixin:
    def _run_crn_forks(
        self,
        actor_ema_ro: RolloutInferParams | ParamsDict,
        privq_ema_ro: RolloutInferParams | ParamsDict,
        pool: Any,
        gen: int,
        num_pairs: int,
        unif_mask_np: np.ndarray,
        ref_action_ids_np: np.ndarray | None = None,
        *,
        privq_ema_boot: BootValInferParams | ParamsDict | None = None,
        snap_indices_np: np.ndarray | None = None,
        pair_weights_np: np.ndarray | None = None,
        pre_root: dict[str, Any] | None = None,
        fork_prof_seat_np: np.ndarray | None = None,
    ) -> tuple[Any, ...]:
        """Wave-8.5C + Wave-9 2-Cohort Ping-Pong CRN Forks (flat 1D u32 H2D, D2H prefetch, zero idle gaps)."""
        Bc = self.rl_cfg.batch_per_cohort
        P = int(num_pairs)
        k_br = 3 if self.rl_cfg.fork_triangle_k3 else 2
        use_delta_p = bool(self.rl_cfg.fork_delta_p)
        use_stop_kyoku = bool(self.rl_cfg.fork_stop_at_kyoku) and _supports_stop_at_kyoku(pool)
        use_vgrp_fork = bool(
            use_stop_kyoku
            and (self.rl_cfg.use_vgrp or self.rl_cfg.vgrp_for_forks)
            and (self._vgrp_oracle is not None)
        )
        assert pool.num_cohorts >= 3
        rng = np.random.default_rng(self.seed + gen * 31337)
        n_rem = max(0, self.rl_cfg.fork_horizon - 1)
        eye4_np = np.eye(4, dtype=np.float32)

        actor_ema_inf = (
            actor_ema_ro
            if isinstance(actor_ema_ro, RolloutInferParams)
            else self._with_actor_infer(actor_ema_ro)
        )
        privq_ema_inf = (
            privq_ema_ro
            if isinstance(privq_ema_ro, RolloutInferParams)
            else self._with_privq_infer(privq_ema_ro)
        )
        if privq_ema_boot is not None:
            privq_boot_inf = (
                privq_ema_boot
                if isinstance(privq_ema_boot, BootValInferParams)
                else self._with_privq_boot_infer(privq_ema_boot)
            )
        else:
            assert isinstance(privq_ema_ro, dict)
            privq_boot_inf = self._with_privq_boot_infer(privq_ema_ro)

        if pre_root is None:
            pre_root = self._prepare_crn_fork_root(
                actor_ema_inf,
                privq_ema_inf,
                pool,
                gen,
                P,
                snap_indices_np=snap_indices_np,
                fork_prof_seat_np=fork_prof_seat_np,
            )

        use_2c: bool = bool(pre_root["use_2c"])
        P0: int = int(pre_root["P0"])
        P1: int = int(pre_root["P1"])
        B_f: int = int(pre_root["B_f"])
        is_native_pool: bool = bool(pre_root["is_native_pool"])
        cached_fviews: dict[int, dict[str, Any]] = pre_root["cached_fviews"]
        use_skip_compact_fork: bool = bool(pre_root["use_skip_compact_fork"])
        root_tok_p128: np.ndarray = pre_root["root_tok_p128"]
        root_priv_ex: np.ndarray = pre_root["root_priv_ex"]
        root_tok_ext: np.ndarray | None = pre_root.get("root_tok_ext")
        root_cand_feat: np.ndarray | None = pre_root.get("root_cand_feat")
        root_ev: np.ndarray = pre_root["root_ev"]
        root_el: np.ndarray = pre_root["root_el"]
        root_desc_bk: np.ndarray = pre_root["root_desc_bk"]
        root_lcs: np.ndarray = pre_root["root_lcs"]
        root_seat: np.ndarray = pre_root["root_seat"]
        aids_root: np.ndarray = pre_root["aids_root"]
        logits0 = np.asarray(pre_root["logits0_d"], dtype=np.float32)
        qvals0 = np.asarray(pre_root["qvals0_d"], dtype=np.float32)
        fork_prof_2: np.ndarray | None = pre_root.get("fork_prof_2")
        fork_prof_3: np.ndarray | None = pre_root.get("fork_prof_3")
        root_u4_np: np.ndarray | None = pre_root.get("root_u4_np")
        fork_prof_by_c: dict[int, np.ndarray | None] = {2: fork_prof_2, 3: fork_prof_3}
        fork_u4_lane_by_c: dict[int, np.ndarray | None] = {2: None, 3: None}
        if root_u4_np is not None:
            if use_2c:
                u4_2 = np.broadcast_to(self.u4_np[None, :], (Bc, 4)).copy()
                u4_2[: k_br * P0] = np.repeat(root_u4_np[:P0], k_br, axis=0)
                u4_3 = np.broadcast_to(self.u4_np[None, :], (Bc, 4)).copy()
                u4_3[: k_br * P1] = np.repeat(root_u4_np[P0:P], k_br, axis=0)
                fork_u4_lane_by_c[2] = u4_2
                fork_u4_lane_by_c[3] = u4_3
            else:
                u4_0 = np.broadcast_to(self.u4_np[None, :], (Bc, 4)).copy()
                u4_0[: k_br * P] = np.repeat(root_u4_np[:P], k_br, axis=0)
                fork_u4_lane_by_c[2] = u4_0

        fps_fn = _get_flat_part_slices_fn(pool)
        use_flat_fork_actor = (fps_fn is not None) and hasattr(pool, "pack_slice_actor_flat_u32")
        fork_actor_flat_fn = (
            self._get_fork_actor_step_flat_u32_fn(
                _call_slices_fn(fps_fn, B_f, 0, wire_version=self._wire_version), B_f
            )
            if (use_flat_fork_actor and fps_fn is not None)
            else None
        )

        use_ban_rii_dama = bool(
            self.rl_cfg.fork_prism_regime_splits
            and getattr(self.rl_cfg, "fork_ban_rii_dama", False)
        )
        has_comp_aivat = self._use_vr2 and _supports_compute_aivat(pool)
        fork_aivat_kw: dict[str, Any] = {"compute_aivat": False} if has_comp_aivat else {}

        rt = ForkRuntime(
            self,
            pool,
            Bc=Bc,
            k_br=k_br,
            use_delta_p=use_delta_p,
            use_stop_kyoku=use_stop_kyoku,
            n_rem=n_rem,
            eye4_np=eye4_np,
            is_native_pool=is_native_pool,
            cached_fviews=cached_fviews,
            use_skip_compact_fork=use_skip_compact_fork,
            fork_actor_flat_fn=fork_actor_flat_fn,
            actor_ema_inf=actor_ema_inf,
            privq_boot_inf=privq_boot_inf,
            fork_prof_by_c=fork_prof_by_c,
            fork_u4_lane_by_c=fork_u4_lane_by_c,
            use_ban_rii_dama=use_ban_rii_dama,
            fork_aivat_kw=fork_aivat_kw,
        )

        use_prism_splits = bool(self.rl_cfg.fork_prism_regime_splits)
        sel = select_crn_root_actions(
            self,
            logits0=logits0,
            qvals0=qvals0,
            root_lcs=root_lcs,
            aids_root=aids_root,
            root_desc_bk=root_desc_bk,
            root_tok_p128=root_tok_p128,
            root_cand_feat=root_cand_feat,
            unif_mask_np=unif_mask_np,
            P=P,
            k_br=k_br,
            use_prism_splits=use_prism_splits,
            rng=rng,
            ref_action_ids_np=ref_action_ids_np,
        )
        desc_ch = sel.desc_ch
        desc_alt = sel.desc_alt
        desc_alt2 = sel.desc_alt2
        valid_p = sel.valid_p
        valid_alt2 = sel.valid_alt2
        cf_ch = sel.cf_ch
        cf_alt = sel.cf_alt
        cf_alt2 = sel.cf_alt2

        if use_2c:
            dg_p, dp_01, dp_02, dp_12, dg_02, dg_12 = run_two_cohort_forks(
                rt,
                aid_ch=sel.aid_ch,
                aid_alt=sel.aid_alt,
                aid_alt2=sel.aid_alt2,
                dama_is_k0=sel.dama_is_k0,
                dama_is_k1=sel.dama_is_k1,
                dama_is_k2=sel.dama_is_k2,
                root_seat=root_seat,
                root_u4_np=root_u4_np,
                P0=P0,
                P1=P1,
                P=P,
                B_f=B_f,
                use_vgrp_fork=use_vgrp_fork,
            )
        else:
            dg_p, dp_01, dp_02, dp_12, dg_02, dg_12 = run_single_cohort_forks(
                rt,
                aid_ch=sel.aid_ch,
                aid_alt=sel.aid_alt,
                aid_alt2=sel.aid_alt2,
                dama_is_k0=sel.dama_is_k0,
                dama_is_k1=sel.dama_is_k1,
                dama_is_k2=sel.dama_is_k2,
                root_seat=root_seat,
                root_u4_np=root_u4_np,
                P=P,
                use_vgrp_fork=use_vgrp_fork,
            )

        # Single zero-bitcast transfer (u16 -> bf16 handled inside _fork_grad_fn!)
        base_np: tuple[Any, ...] = (
            root_tok_p128,
            root_priv_ex,
            root_ev,
            root_el,
            desc_ch,
            desc_alt,
            dg_p,
            valid_p,
            unif_mask_np,
        )
        has_v73_fork = root_tok_ext is not None
        if use_delta_p or (k_br == 3) or (pair_weights_np is not None) or has_v73_fork:
            full_np = base_np + (
                dp_01,
                pair_weights_np.astype(np.float32, copy=False)
                if pair_weights_np is not None
                else None,
                desc_alt2,
                dp_02,
                dp_12,
                dg_02,
                dg_12,
                valid_alt2,
            )
            if has_v73_fork:
                full_np = full_np + (root_tok_ext, cf_ch, cf_alt, cf_alt2)
            if root_u4_np is not None:
                full_np = full_np + (root_u4_np,)
            return _put_tuple(full_np, self._sharding)
        if root_u4_np is not None:
            return _put_tuple(base_np + (root_u4_np,), self._sharding)
        return _put_tuple(base_np, self._sharding)
