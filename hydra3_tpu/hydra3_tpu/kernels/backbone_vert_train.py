"""Wave-10 Pass-3.5+ SOL: Generalized Dual-512 Nx2L Fwd + Zero-Copy Single-512 Nx2L Bwd Backbone.

Combines Pass-3's live-XProf-proven Dual-512 FWD and BWD VPU wins with Pass-2's zero-spill,
low-HBM-traffic Single-512 BWD across ANY even `eff_depth >= 4` (`n_stages = eff_depth // 2`,
including looped transformers, untied per-execution norms, in-kernel `loop_emb` fusion,
Pinned-Prelude `LoopRes(ns <= 4)`, and zero-copy `tap_stage` for RLTT self-distillation):
1. `Nx2L` Dual-512 Ping-Pong FWD (`hydra_bvt_s{s}_fwd`, `m_tile = 1024 = 512A + 512B`):
   - Strictly base-pointer-disjoint Cohort A / Cohort B VMEM buffers & stage-boundary outputs
     `(r*_a, r*_b, lse_*_a, lse_*_b)` overlapping `MXU(A) || VPU(B)` <-> `MXU(B) || VPU(A)`.
   - Restored FP32 `xin_t_buf [W, 512]` with 4x hoisted `qh` & `gh` and optional FP32-fused
     in-kernel `loop_emb` addition, matching `rollout_mega_6l.py` bit-for-bit (`0.0` KL).
2. `Nx2L` Single-512 BWD (`hydra_bvt_s{s}_bwd`, `m_tile = 512`, `grid = (n_tiles_fwd, 2)`):
   - Zero-copy handoff from `Nx2L` Dual-512 FWD: `d_enc_sb` and `dr0_sb` reshape directly to
     `(n_tiles_fwd, 2, 512, W)` without HBM pad/slice/concat, while `(r*_a, r*_b, lse_*_a, lse_*_b)`
     stream from HBM via a 100%-overlapped 2-slot async DMA ping-pong ring.
   - Preserves ALL Pass-3 BWD VPU/VMEM wins inside 2-layer Single-512: restored FP32 `xin_t_buf`,
     in-place `dx` overwrite in `dln_t_buf`, hoisted `gh`, 16x-hoisted `qh`, register-accumulated
     `dg`/`dqar`/`dloop_emb`, 4x-hoisted BF16 `gq_bf`/`gk_bf` in `_p_qknb`, unified `act_t`/`ag_t`
     & `dact_t`/`dog_t`, and 2-slot pipelined head-pair attention BWD.
3. Zero-padded tail invariance (`align_sb = 8` for `B >= 24`, e.g., `n_sb = 688` at `B = 2048`):
   `n_sb` divides cleanly by both `8` (FWD) and `4` (BWD) -> zero outer pad/slice copies!
4. Preserves 100% public API compatibility (`StackedBackboneStage01Weights`,
   `stack_backbone_weights_stage01`, `unstack_backbone_dweights_stage01`,
   `make_backbone_vert_train_op`, `backbone_vert_train_prestacked`,
   `backbone_vert_train_prestacked_sb`, `backbone_vert_train`).
"""

from __future__ import annotations

from .arch.v6e.backbone._facade import setup as _setup

_setup(
    __name__,
    (
        "vert_common",
        "vert_norm_fwd",
        "vert_fwd_helpers",
        "vert_fwd",
        "vert_fwd_dispatch",
        "vert_bwd_ffn",
        "vert_bwd_attn",
        "vert_bwd_kernel2l",
        "vert_bwd_stage",
        "vert_make_bwd",
        "vert_ops",
    ),
    [
        "StackedBackboneStage01Weights",
        "backbone_vert_train",
        "backbone_vert_train_prestacked",
        "backbone_vert_train_prestacked_sb",
        "make_backbone_vert_train_op",
        "stack_backbone_weights_stage01",
        "unstack_backbone_dweights_stage01",
    ],
)
