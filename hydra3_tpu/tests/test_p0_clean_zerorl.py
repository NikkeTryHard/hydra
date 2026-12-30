"""Comprehensive CPU verification suite for Clean Pure Zero-RL v7.2-Clean TPU Engine.

Run strictly with JAX_PLATFORMS=cpu (no GPU/remote calls, < 30s total):
1. Exact B1 / max(N_unseen, 1) VJP + PG-vs-RL gradient cosine alignment (> 0.85).
2. Event-GRU kPubEvChi == 3 (both XLA & time-major + vmem source), 100x scratch init parity,
   scorer.w_out scale, --qboost-4seat compat, and enable_graph_bias=False guard.
3. 2C safe_clamped_st: bounded extreme-target logits + 100% inward saddle escape.
4. Optimizer: use_muon=False full Cautious-AdamW (bit-exact + SimBaV2 L2), Per-Head Pion(2,3)
   (w_qgkv row-sliced + w_o COLUMN-sliced) + Whole-Matrix Pion(3,2), Hyperball radius conservation,
   Region-B permanent NaN poisoning guard (0.0 diff on ALL params/moments/step), decoupled region_b_wd.
5. RL Math: Forward-KL EMAgnet exact (pi - p_ema) grad, dual_clip-matched DR exact 0.0 bias,
   kuba_baseline auto-disabled under DR, adv_spread_filter_q / float(B) norm, crn_group=4 exact LOO,
   H3GrpOracle loading real v7/v7.1/assets/grp_v71.bin.
6. 1/8 held-out TV leak zeroed in Online TD & Critic Replay, Flat-Pool Stratified Bernoulli G1-TV
   (0.00% leakage, horizon-independent length scaling), hanchan-boundary-only league seat stability
   (0 mid-hanchan scrambles, >= 25% 1v3), fork hero_mask + held-out exclusion, actor_accum_gens=2,
   decoupled eval_ema, TETHER EB cstar non-collapse, VRPO two-timescale LR & decay_clip.
7. eval_tpu.py timeout -1 guard, exact unbiased rank_rates, VR-1A indep_dir_seeds, start_gen pool salting.
8. Atomic safetensors __metadata__ + canary_logit_hash + opt_state + tv_ring_state.npz round-trip.
9. Offline TPU v6e 14m tier2 StableHLO hygiene (0 [2048,39,384], 0 scatter) for pion & adamw!
"""

from __future__ import annotations

try:
    from _p0_clean_zerorl_atomic_ckpt_and_14m_hlo import (
        test_8_atomic_safetensors_opt_state_tv_roundtrip,
        test_9_offline_tpu_v6e_14m_tier2_hlo_hygiene,
    )
    from _p0_clean_zerorl_optimizer_and_rl_math import (
        test_4_optimizer_adamw_pion_hyperball_nan_guard_wd,
        test_5_rl_math_fwd_kl_dual_clip_dr_kuba_crn_vgrp,
    )
    from _p0_clean_zerorl_perfmax_crit78_ema_and_hlo import (
        test_11_perfmax_crit78_vgrp_prng_ema_compact_and_hlo,
    )
    from _p0_clean_zerorl_prelaunch_resume_alerts_cli import (
        test_12_prelaunch_resume_wd_crn_alerts_and_cli,
    )
    from _p0_clean_zerorl_tv_league_fork_and_eval_seeds import (
        test_6_tv_leak_bernoulli_league_forks_accum_vrpo,
        test_7_eval_tpu_timeout_rank_rates_indep_seeds,
    )
    from _p0_clean_zerorl_unseen_norm_qboost_and_st_2c import (
        test_1_b1_unseen_norm_and_pg_alignment,
        test_2_event_gru_chi_init_qboost_graph_bias,
        test_3_safe_clamped_st_2c,
    )
    from _p0_clean_zerorl_v721_bucket1_tpu_core import test_13_v721_bucket1_tpu_core
    from _p0_clean_zerorl_wave3_l2init_huber_multiutil import (
        test_14_wave3_p0_l2init_huber_shor_multiutil_soup,
    )
    from _p0_clean_zerorl_wire128_zero_init_and_privq import (
        test_10_wire128_zero_init_compat_and_init_privq_from_actor,
    )
except ModuleNotFoundError:
    from tests._p0_clean_zerorl_atomic_ckpt_and_14m_hlo import (
        test_8_atomic_safetensors_opt_state_tv_roundtrip,
        test_9_offline_tpu_v6e_14m_tier2_hlo_hygiene,
    )
    from tests._p0_clean_zerorl_optimizer_and_rl_math import (
        test_4_optimizer_adamw_pion_hyperball_nan_guard_wd,
        test_5_rl_math_fwd_kl_dual_clip_dr_kuba_crn_vgrp,
    )
    from tests._p0_clean_zerorl_perfmax_crit78_ema_and_hlo import (
        test_11_perfmax_crit78_vgrp_prng_ema_compact_and_hlo,
    )
    from tests._p0_clean_zerorl_prelaunch_resume_alerts_cli import (
        test_12_prelaunch_resume_wd_crn_alerts_and_cli,
    )
    from tests._p0_clean_zerorl_tv_league_fork_and_eval_seeds import (
        test_6_tv_leak_bernoulli_league_forks_accum_vrpo,
        test_7_eval_tpu_timeout_rank_rates_indep_seeds,
    )
    from tests._p0_clean_zerorl_unseen_norm_qboost_and_st_2c import (
        test_1_b1_unseen_norm_and_pg_alignment,
        test_2_event_gru_chi_init_qboost_graph_bias,
        test_3_safe_clamped_st_2c,
    )
    from tests._p0_clean_zerorl_v721_bucket1_tpu_core import test_13_v721_bucket1_tpu_core
    from tests._p0_clean_zerorl_wave3_l2init_huber_multiutil import (
        test_14_wave3_p0_l2init_huber_shor_multiutil_soup,
    )
    from tests._p0_clean_zerorl_wire128_zero_init_and_privq import (
        test_10_wire128_zero_init_compat_and_init_privq_from_actor,
    )


if __name__ == "__main__":
    test_1_b1_unseen_norm_and_pg_alignment()
    test_2_event_gru_chi_init_qboost_graph_bias()
    test_3_safe_clamped_st_2c()
    test_4_optimizer_adamw_pion_hyperball_nan_guard_wd()
    test_5_rl_math_fwd_kl_dual_clip_dr_kuba_crn_vgrp()
    test_6_tv_leak_bernoulli_league_forks_accum_vrpo()
    test_7_eval_tpu_timeout_rank_rates_indep_seeds()
    test_8_atomic_safetensors_opt_state_tv_roundtrip()
    test_9_offline_tpu_v6e_14m_tier2_hlo_hygiene()
    test_10_wire128_zero_init_compat_and_init_privq_from_actor()
    test_11_perfmax_crit78_vgrp_prng_ema_compact_and_hlo()
    test_12_prelaunch_resume_wd_crn_alerts_and_cli()
    test_13_v721_bucket1_tpu_core()
    test_14_wave3_p0_l2init_huber_shor_multiutil_soup()
    print("ALL P0 CLEAN PURE ZERO-RL V7.2-CLEAN TPU TESTS PASSED!")
