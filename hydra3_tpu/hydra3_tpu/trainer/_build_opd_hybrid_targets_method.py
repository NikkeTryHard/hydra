"""OPD hybrid target construction mixin."""

from __future__ import annotations

from typing import Any

import jax
import numpy as np

from ..eval_tpu import _try_import_mext
from ..model import ParamsDict
from .exposure_helpers import _resolve_opd_defensive_count
from .infer_params import BootValInferParams
from .league_metrics_helpers import _put_tuple
from .opd_targets import (
    collect_opd_roots,
    ensure_opd_actor_belief_fn,
    ensure_opd_bnet_sample_fn,
    ensure_opd_hard_mask_fn,
    ensure_opd_search_pool,
    ensure_opd_stage1_fn,
    ensure_opd_stage1_reduce_fn,
    ensure_opd_stage2_actor_fn,
    ensure_opd_stage2_boot_fn,
    ensure_opd_target_reduce_fn,
    finalize_opd_targets,
    rollout_opd_stage1,
    run_opd_stage2_search,
)
from .packets import OpdTargetsAll
from .raw_views import RolloutInferParams


class _BuildOpdTargetsMethodMixin:
    def _build_opd_hybrid_targets(
        self,
        captured_roots: list[tuple[Any, ...]],
        old_all: jax.Array,
        ema_all: jax.Array,
        privq_ema_infer: RolloutInferParams,
        actor_ema_infer: RolloutInferParams,
        privq_boot_infer: BootValInferParams,
        gen: int,
        n_grp_total: int,
        b_micro: int,
        *,
        actor_belief_params: ParamsDict | None = None,
        use_eq_anchor: bool = True,
    ) -> OpdTargetsAll:
        """Build belief-averaged Design-C 2-stage search targets for captured hard roots."""

        sigma_out = np.zeros((n_grp_total, b_micro, 32), dtype=np.float32)
        hard_out = np.zeros((n_grp_total, b_micro), dtype=np.bool_)
        surp_out = np.zeros((n_grp_total, b_micro), dtype=np.float32)
        jensen_out = np.zeros((n_grp_total, b_micro), dtype=np.float32)
        gamma_out = np.zeros((n_grp_total, b_micro), dtype=np.float32)
        if not captured_roots:
            return OpdTargetsAll(
                *_put_tuple((sigma_out, hard_out, surp_out, jensen_out, gamma_out), self._sharding)
            )

        rl_cfg = self.rl_cfg
        k_worlds = max(1, int(rl_cfg.opd_k_worlds))
        m_sh_cfg = max(1, min(32, int(rl_cfg.opd_shortlist_m)))
        pool_bs = max(
            2048 if self.device.platform == "tpu" else 16,
            k_worlds * m_sh_cfg,
        )
        def_frac = max(0.0, min(1.0, float(rl_cfg.opd_defensive_anchor_frac)))
        def_cnt = _resolve_opd_defensive_count(k_worlds, def_frac)
        mext = _try_import_mext()
        if mext is None or not hasattr(mext, "BeliefSearchPool"):
            raise RuntimeError(
                "opd_mode='hybrid_4ply' requires _mahcu_tpu_ext built with BeliefSearchPool."
            )
        ensure_opd_search_pool(self, mext, rl_cfg, pool_bs)
        ensure_opd_actor_belief_fn(self, actor_belief_params)
        ensure_opd_bnet_sample_fn(self, k_worlds, def_cnt)
        ensure_opd_stage1_fn(self, k_worlds)
        ensure_opd_stage2_actor_fn(self)
        ensure_opd_stage2_boot_fn(self)
        ensure_opd_hard_mask_fn(self, rl_cfg, n_grp_total, b_micro)
        ensure_opd_stage1_reduce_fn(self, rl_cfg)
        ensure_opd_target_reduce_fn(self, rl_cfg)

        collected = collect_opd_roots(
            self,
            captured_roots,
            old_all,
            ema_all,
            actor_belief_params,
            rl_cfg,
            mext,
            k_worlds,
            def_frac,
            def_cnt,
            use_eq_anchor,
            gen,
        )
        if collected is None:
            return OpdTargetsAll(
                *_put_tuple((sigma_out, hard_out, surp_out, jensen_out, gamma_out), self._sharding)
            )

        stage1 = rollout_opd_stage1(
            self,
            privq_ema_infer,
            collected.tok_k,
            collected.ev_k,
            collected.el_k,
            collected.desc_k,
            collected.lc_k,
            collected.priv_all,
            collected.tok_ext_k,
            collected.cand_feat_k,
            collected.old_k,
            collected.ll_delta_all,
            collected.wvalid_all,
            collected.wave_g,
            collected.g_cnt,
            collected.max_roots,
            k_worlds,
        )

        sh_mask_pad = np.zeros((collected.max_roots, 32), dtype=np.bool_)
        u_leaf_pad: np.ndarray | None = None
        if collected.depth > 0 and bool(np.any(stage1.esc_mask)):
            u_leaf_pad = run_opd_stage2_search(
                self,
                rl_cfg,
                mext,
                collected.sp,
                actor_ema_infer,
                privq_boot_infer,
                collected.kept_roots,
                collected.sb_all,
                collected.old_k,
                collected.desc_k,
                collected.lc_k,
                collected.dealin_all,
                collected.worlds_all,
                collected.wvalid_all,
                stage1.q0_pad,
                stage1.q_bar_h,
                stage1.cb_h,
                stage1.opp_rii_h,
                stage1.esc_mask,
                collected.g_cnt,
                collected.base_seed,
                m_sh_cfg,
                def_frac,
                k_worlds,
                collected.depth,
                sh_mask_pad,
            )

        return finalize_opd_targets(
            self,
            collected.kept_roots,
            collected.g_cnt,
            collected.max_roots,
            use_eq_anchor,
            collected.ema_k,
            stage1.old_p_d,
            stage1.lc_p_d,
            stage1.desc_p_d,
            stage1.q0_p_d,
            stage1.w_norm_d,
            stage1.ess_ratio_d,
            stage1.valid_frac_d,
            stage1.cb_mask_d,
            stage1.cert_top_d,
            sh_mask_pad,
            u_leaf_pad,
            sigma_out,
            hard_out,
            surp_out,
            jensen_out,
            gamma_out,
        )
