from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ...config import V72ModelConfig, V72RlConfig
from ...model import ParamsDict
from ...opd_buffer import OpdShardBuffer
from ...single_interv import (
    SingleIntervConfig,
    TableExplorationState,
    begin_rollout_segment,
    init_table_exploration_state,
    reset_completed_tables,
)
from ..constants_sampling import (
    SingleIntervRawAll,
    SingleIntervStepRec,
)
from ..infer_params import (
    BootValInferParams,
)
from ..raw_views import (
    RolloutInferParams,
)


def init_runtime_resources(
    self: Any,
    privq_cfg: V72ModelConfig,
    rl_cfg: V72RlConfig,
    *,
    opd_mode_norm: str,
    bnet_params: ParamsDict | None,
    tables_dir: str,
    ks_ckpt_str: str,
    B_micro_init: int,
) -> None:
    # Pre-stacked 6L rollout weight caches & slim 34/36-leaf infer caches
    self._actor_ro_cache: tuple[ParamsDict, Any] | None = None
    self._actor_infer_cache: tuple[ParamsDict, RolloutInferParams] | None = None
    self._privq_ro_cache: tuple[ParamsDict, Any] | None = None
    self._actor_ema_ro_cache: tuple[ParamsDict, Any] | None = None
    self._opp_ro_cache: tuple[ParamsDict, Any] | None = None
    self._actor_ema_infer_cache: tuple[ParamsDict, RolloutInferParams] | None = None
    self._opp_infer_cache: tuple[ParamsDict, RolloutInferParams] | None = None
    self._privq_infer_cache: tuple[ParamsDict, RolloutInferParams] | None = None
    self._privq_boot_infer_cache: tuple[ParamsDict, BootValInferParams] | None = None
    self._zero_privq_grads_cache: ParamsDict | None = None
    self._opd_mode: str = opd_mode_norm
    self._has_opd: bool = self._opd_mode != "off"
    self._q_beh_commit_floor: float = float(getattr(rl_cfg, "q_beh_commit_floor", 0.0))
    self._use_q_beh: bool = self._q_beh_commit_floor > 0.0
    self._si_cfg: SingleIntervConfig | None = rl_cfg.to_single_interv_config()
    self._use_single_interv: bool = self._si_cfg is not None
    if self._use_single_interv:
        self._si_state: list[TableExplorationState] = [
            jax.tree.map(
                lambda a: jax.device_put(a, self._sharding),
                init_table_exploration_state(rl_cfg.batch_per_cohort),
            )
            for _ in range(rl_cfg.num_cohorts)
        ]
        self._si_pending_term_done: list[np.ndarray] = [
            np.zeros((rl_cfg.batch_per_cohort,), dtype=np.bool_) for _ in range(rl_cfg.num_cohorts)
        ]
        self._si_heldout_mask_d: list[jax.Array] = [
            jax.device_put(
                (
                    self._tv_ring._heldout_mask_cohort(c).copy()
                    if self._tv_ring is not None
                    else np.zeros((rl_cfg.batch_per_cohort,), dtype=np.bool_)
                ),
                self._sharding,
            )
            for c in range(rl_cfg.num_cohorts)
        ]
        self._si_zeros_bc_bool_d: jax.Array | None = jax.device_put(
            np.zeros((rl_cfg.batch_per_cohort,), dtype=np.bool_), self._sharding
        )
        self._si_begin_segment_fn: Any = jax.jit(begin_rollout_segment)
        self._si_reset_tables_fn: Any = jax.jit(reset_completed_tables)
        self._si_update_chunk_cache: dict[int, Any] = {}
        self._si_chunk_starts_cache: dict[int, list[jax.Array]] = {}
        self._si_cohort_bufs: list[SingleIntervStepRec] = [
            self._alloc_si_cohort_buf() for _ in range(rl_cfg.num_cohorts)
        ]

        @jax.jit
        def _si_concat_cohorts_impl(
            cohort_bufs: tuple[SingleIntervStepRec, ...],
            seg_spent_c: tuple[jax.Array, ...],
        ) -> SingleIntervRawAll:
            return SingleIntervRawAll(
                log_d_after=jnp.concatenate([b.log_d_after for b in cohort_bufs], axis=0),
                log_alpha_seg_l=jnp.concatenate([b.log_alpha_seg_l for b in cohort_bufs], axis=0),
                w_prefix_before=jnp.concatenate([b.w_prefix_before for b in cohort_bufs], axis=0),
                gate_g01_u8=jnp.concatenate([b.gate_g01_u8 for b in cohort_bufs], axis=0),
                cat_id_i8=jnp.concatenate([b.cat_id_i8 for b in cohort_bufs], axis=0),
                elig_mask=jnp.concatenate([b.elig_mask for b in cohort_bufs], axis=0),
                trigger_now=jnp.concatenate([b.trigger_now for b in cohort_bufs], axis=0),
                seg_spent_init=jnp.stack(seg_spent_c, axis=0),
            )

        self._si_concat_cohorts_fn: Any = _si_concat_cohorts_impl
    else:
        self._si_state = []
        self._si_pending_term_done = []
        self._si_heldout_mask_d = []
        self._si_zeros_bc_bool_d = None
        self._si_begin_segment_fn = None
        self._si_reset_tables_fn = None
        self._si_update_chunk_cache = {}
        self._si_chunk_starts_cache = {}
        self._si_cohort_bufs = []
        self._si_concat_cohorts_fn = None
    self._use_qboost_4seat: bool = bool(
        privq_cfg.is_priv_qcritic
        and privq_cfg.enable_dist_q_rank4
        and privq_cfg.enable_qboost_4seat
    )
    self._use_reading_target: bool = (
        float(getattr(rl_cfg, "reading_target_weight", 0.0)) > 0.0
        or float(getattr(rl_cfg, "reading_target_end", -1.0)) > 0.0
    )
    self._use_cand_target: bool = float(getattr(rl_cfg, "cand_target_weight", 0.0)) > 0.0
    self._use_dynamic_reading_w: bool = bool(
        self._use_reading_target and (float(getattr(rl_cfg, "reading_target_end", -1.0)) >= 0.0)
    )
    self._use_privq_tql: bool = float(getattr(rl_cfg, "privq_tql_attn_ent_beta", 0.0)) > 0.0
    self._opd_buffer_dir: str = str(getattr(rl_cfg, "opd_buffer_dir", "") or "").strip()
    self._has_opd_buffer: bool = bool(self._opd_buffer_dir)
    self._opd_buffer: OpdShardBuffer | None = (
        OpdShardBuffer(
            self._opd_buffer_dir,
            max_passes=float(getattr(rl_cfg, "opd_buffer_max_passes", 5.5)),
            override_frac=float(getattr(rl_cfg, "opd_buffer_override_frac", 0.50)),
            seed=self.seed + 91873,
            wire_version=self._wire_version,
        )
        if self._has_opd_buffer
        else None
    )
    self._opd_buf_step_by_phase: dict[tuple[bool, bool], Any] = {}
    self._actor_opd_buf_step: Any | None = None
    self._make_actor_opd_buf_step_phase: Any | None = None
    self._tables_dir: str = str(tables_dir)
    self._bnet_params: ParamsDict | None = None
    self._bnet_cfg: Any | None = None
    if bnet_params is not None:
        from ...bnet_tpu import BNetV73Config

        enc_dim_b = int(bnet_params["bnet.enc_proj"].shape[1])
        if enc_dim_b != self.actor_cfg.width:
            raise ValueError(
                f"bnet_params enc_dim={enc_dim_b} != actor width={self.actor_cfg.width}"
            )
        d_model_b = int(bnet_params["bnet.enc_proj"].shape[0])
        n_layers_b = sum(1 for k in bnet_params if k.endswith(".wqkv"))
        ffn_dim_b = (
            int(bnet_params["bnet.l0.wdown"].shape[1]) if "bnet.l0.wdown" in bnet_params else 768
        )
        n_heads_b = (
            6
            if d_model_b % 6 == 0
            else (self.actor_cfg.heads if d_model_b % self.actor_cfg.heads == 0 else 1)
        )
        enable_sf_b = "bnet.sf_ws" in bnet_params
        sf_rank_b = int(bnet_params["bnet.sf_ws"].shape[0]) if enable_sf_b else 16
        wait_rank_b = int(bnet_params["bnet.wait.w_tile"].shape[0])
        wait_emb_b = int(bnet_params["bnet.wait.prev_emb"].shape[1])
        self._bnet_cfg = BNetV73Config(
            enc_dim=enc_dim_b,
            d_model=d_model_b,
            n_layers=n_layers_b,
            n_heads=n_heads_b,
            ffn_dim=ffn_dim_b,
            sf_rank=sf_rank_b,
            wait_rank=wait_rank_b,
            wait_emb_dim=wait_emb_b,
            enable_seat_face_res=enable_sf_b,
        )
        self._bnet_params = jax.device_put(bnet_params, self._sharding)
    elif self._opd_mode == "hybrid_4ply" and str(rl_cfg.bnet_ckpt).strip():
        from ...bnet_tpu import load_bnet_v73_safetensors

        bp_loaded, bcfg_loaded, _ = load_bnet_v73_safetensors(
            str(rl_cfg.bnet_ckpt).strip(), strict=True
        )
        if bcfg_loaded.enc_dim != self.actor_cfg.width:
            raise ValueError(
                f"B-Net enc_dim={bcfg_loaded.enc_dim} != actor width={self.actor_cfg.width} "
                f"({rl_cfg.bnet_ckpt})"
            )
        self._bnet_params = jax.device_put(bp_loaded, self._sharding)
        self._bnet_cfg = bcfg_loaded
    self._opd_search_pool: Any | None = None
    self._opd_actor_belief_fn: Any | None = None
    self._opd_bnet_sample_fn: Any | None = None
    self._opd_stage1_fn: Any | None = None
    self._opd_stage2_actor_fn: Any | None = None
    self._opd_stage2_actor_flat_jits: dict[int, Any] = {}
    self._opd_stage2_boot_flat_jits: dict[int, Any] = {}
    self._opd_stage2_boot_fn: Any | None = None
    self._opd_hard_mask_fn: Any | None = None
    self._opd_stage1_reduce_fn: Any | None = None
    self._opd_target_reduce_fn: Any | None = None
    self._opd_rng = np.random.default_rng(self.seed + 77177)
    self._ks_teacher_params: Any | None = None
    self._ks_teacher_cfg: Any | None = None
    self._ks_vmem_weights: Any | None = None
    self._ks_scorer_weights: Any | None = None
    self._ks_use_pallas: bool = False
    self._ks_teacher_full_fn: Any | None = None
    self._ks_teacher_compact_fn: Any | None = None
    self._ks_teacher_compact_sp_fn: Any | None = None
    if self._has_kickstart:
        from ...ext.hydra711_net import (
            Hydra711Config,
            init_synthetic_hydra711_params,
            load_hydra711_params_and_config,
            pack_hydra711_params,
            pack_hydra711_scorer_vmem_weights,
            pack_hydra711_vmem_weights,
        )
        from ...ext.hydra711_rollout_vmem import (
            V711_DEPTH,
            V711_FF,
            V711_HEADS,
            V711_WIDTH,
        )

        if ks_ckpt_str == "__synthetic__":
            ks_cfg = (
                Hydra711Config()
                if self.device.platform == "tpu"
                else Hydra711Config(width=64, depth=2, heads=4, ff=128)
            )
            ks_p_f32 = init_synthetic_hydra711_params(ks_cfg, seed=42, precision="fp32")
        else:
            ks_p_f32, ks_cfg = load_hydra711_params_and_config(ks_ckpt_str, precision="fp32")
        self._ks_teacher_cfg = ks_cfg
        self._ks_teacher_params = pack_hydra711_params(ks_p_f32, "bf16", device=self.device)
        can_pallas_h711 = bool(
            self.device.platform == "tpu"
            and (B_micro_init % 16 == 0)
            and self._ks_teacher_params.blk_qgkv_w.shape == (V711_DEPTH, 4 * V711_WIDTH, V711_WIDTH)
            and self._ks_teacher_params.blk_ff0_w.shape == (V711_DEPTH, V711_FF, V711_WIDTH)
            and self._ks_teacher_params.blk_q_norm.shape
            == (V711_DEPTH, V711_HEADS, V711_WIDTH // V711_HEADS)
        )
        self._ks_use_pallas = can_pallas_h711
        if can_pallas_h711:
            self._ks_vmem_weights = jax.device_put(
                pack_hydra711_vmem_weights(self._ks_teacher_params), self._sharding
            )
            self._ks_scorer_weights = jax.device_put(
                pack_hydra711_scorer_vmem_weights(self._ks_teacher_params), self._sharding
            )
