from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .compiled_fns import CompileInputs


@dataclass
class CriticSetupResult:
    b_sub_sep: Any
    b_sub_tv: Any
    can_hoist_crit_eff: Any
    has_extra_grad_input: Any
    max_tv_passes: Any
    n_sub_sep: Any
    n_sub_tv: Any
    tql_idx_np: Any
    tv_bs: Any
    use_contig_tv: Any
    use_contig_tv_sep: Any
    use_privq_tql: Any
    use_s3_privq_replay: Any
    use_unified_tv: Any
    use_separate_tv: Any
    tv_b_sub: int


def build_critic_setup(
    inputs: CompileInputs, *, B_micro: Any, can_hoist_privq_bb: Any, rl_cfg: Any
) -> CriticSetupResult:
    # 5. Critic Minibatch Step: ONE Single backbone_vert_train Call Site!
    #    - Hoisted stack/unstack ONCE outside loop
    #    - Unified Replay + G1-TV inside lax.fori_loop(0, n_grp_mb + n_tv_eff)
    #    - Separate parallel-compilable _fork_grad_fn co-accumulated before MuonV72!

    has_tv_feature = inputs._has_tv_feature
    has_fork_feature = inputs._has_fork_feature
    tv_bs = inputs._tv_bs
    max_tv_passes = max(1, int(rl_cfg.tv_critic_passes))
    # Wave-8.5: Unified TV inside lax.fori_loop targets standard max_tv_passes == 1 by
    # hoisting ONE [B_micro, ...] TV batch fetch strictly OUTSIDE lax.fori_loop so
    # crit_slab NEVER enters any lax.cond (eliminates 166 GiB/gen copy.626/627/630/628!).
    # Multi-pass TV (max_tv_passes > 1) or regret_head=True routes cleanly to tv_separate_grad_fn.
    use_unified_tv = (
        has_tv_feature and (tv_bs == B_micro) and (max_tv_passes <= 1) and (not rl_cfg.regret_head)
    )
    use_separate_tv = has_tv_feature and (not use_unified_tv)
    has_extra_grad_input = has_fork_feature or use_separate_tv
    b_sub_tv = 512 if (B_micro >= 512 and (B_micro % 512 == 0)) else B_micro
    use_contig_tv = bool(
        (b_sub_tv >= 8)
        and (b_sub_tv % 8 == 0)
        and (B_micro % b_sub_tv == 0)
        and (inputs._tv_ring is not None)
        and (inputs._tv_ring._block_size == 64)
        and (inputs._tv_min_fill >= b_sub_tv)
        and (inputs._tv_ring.cap % b_sub_tv == 0)
    )
    n_sub_tv = (B_micro // b_sub_tv) if use_contig_tv else 0
    tv_b_sub = b_sub_tv if use_contig_tv else 0
    b_sub_sep = 512 if (tv_bs >= 512 and (tv_bs % 512 == 0)) else tv_bs
    use_contig_tv_sep = bool(
        (b_sub_sep >= 8)
        and (b_sub_sep % 8 == 0)
        and (tv_bs % b_sub_sep == 0)
        and (inputs._tv_ring is not None)
        and (inputs._tv_ring._block_size == 64)
        and (inputs._tv_min_fill >= b_sub_sep)
        and (inputs._tv_ring.cap % b_sub_sep == 0)
    )
    n_sub_sep = (tv_bs // b_sub_sep) if use_contig_tv_sep else 0

    use_privq_tql = inputs._use_privq_tql
    use_s3_privq_replay = bool(rl_cfg.s3_privq_replay)
    can_hoist_crit_eff = can_hoist_privq_bb and (not use_privq_tql)
    b_tql = min(B_micro, max(1, int(getattr(rl_cfg, "privq_tql_batch_size", 64))))
    tql_stride = max(1, B_micro // b_tql)
    tql_idx_np = np.arange(b_tql, dtype=np.int32) * np.int32(tql_stride)
    return CriticSetupResult(
        b_sub_sep=b_sub_sep,
        b_sub_tv=b_sub_tv,
        can_hoist_crit_eff=can_hoist_crit_eff,
        has_extra_grad_input=has_extra_grad_input,
        max_tv_passes=max_tv_passes,
        n_sub_sep=n_sub_sep,
        n_sub_tv=n_sub_tv,
        tql_idx_np=tql_idx_np,
        tv_bs=tv_bs,
        use_contig_tv=use_contig_tv,
        use_contig_tv_sep=use_contig_tv_sep,
        use_privq_tql=use_privq_tql,
        use_s3_privq_replay=use_s3_privq_replay,
        use_unified_tv=use_unified_tv,
        use_separate_tv=use_separate_tv,
        tv_b_sub=tv_b_sub,
    )
