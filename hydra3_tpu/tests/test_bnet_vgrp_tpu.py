from __future__ import annotations

try:
    from _bnet_vgrp_tpu_common import sys
    from _bnet_vgrp_tpu_perms_vgrp_and_bnet_forward import (
        test_bnet_v73_exact_conservation_and_hall_forbid,
        test_bnet_v73_forward_loss_grad_and_riichi_weight,
        test_bnet_v73_hard_riichi_wait_masking,
        test_bnet_v73_param_count_and_suit_blocks,
        test_h3grp2_binary_abi_and_safetensors_roundtrip,
        test_h3grp2_doubly_stochastic_and_repricing,
        test_h3grp2_perms_and_features,
        test_h3grp2_td0_and_terminal_convergence,
    )
    from _bnet_vgrp_tpu_sampler_safetensors_and_v2_markov import (
        test_bnet_v73_safetensors_metadata_and_gate2_helpers,
        test_bnet_v73_sampler_vs_log_prob_exact_parity,
        test_h3grp2_v2_markov_specs_grouped_split_and_5check_physics_gate,
    )
except ModuleNotFoundError:
    from tests._bnet_vgrp_tpu_common import sys
    from tests._bnet_vgrp_tpu_perms_vgrp_and_bnet_forward import (
        test_bnet_v73_exact_conservation_and_hall_forbid,
        test_bnet_v73_forward_loss_grad_and_riichi_weight,
        test_bnet_v73_hard_riichi_wait_masking,
        test_bnet_v73_param_count_and_suit_blocks,
        test_h3grp2_binary_abi_and_safetensors_roundtrip,
        test_h3grp2_doubly_stochastic_and_repricing,
        test_h3grp2_perms_and_features,
        test_h3grp2_td0_and_terminal_convergence,
    )
    from tests._bnet_vgrp_tpu_sampler_safetensors_and_v2_markov import (
        test_bnet_v73_safetensors_metadata_and_gate2_helpers,
        test_bnet_v73_sampler_vs_log_prob_exact_parity,
        test_h3grp2_v2_markov_specs_grouped_split_and_5check_physics_gate,
    )


__all__ = [
    "test_bnet_v73_exact_conservation_and_hall_forbid",
    "test_bnet_v73_forward_loss_grad_and_riichi_weight",
    "test_bnet_v73_hard_riichi_wait_masking",
    "test_bnet_v73_param_count_and_suit_blocks",
    "test_bnet_v73_safetensors_metadata_and_gate2_helpers",
    "test_bnet_v73_sampler_vs_log_prob_exact_parity",
    "test_h3grp2_binary_abi_and_safetensors_roundtrip",
    "test_h3grp2_doubly_stochastic_and_repricing",
    "test_h3grp2_perms_and_features",
    "test_h3grp2_td0_and_terminal_convergence",
    "test_h3grp2_v2_markov_specs_grouped_split_and_5check_physics_gate",
]


def main() -> int:
    tests = [
        test_h3grp2_perms_and_features,
        test_h3grp2_binary_abi_and_safetensors_roundtrip,
        test_h3grp2_doubly_stochastic_and_repricing,
        test_h3grp2_td0_and_terminal_convergence,
        test_h3grp2_v2_markov_specs_grouped_split_and_5check_physics_gate,
        test_bnet_v73_param_count_and_suit_blocks,
        test_bnet_v73_forward_loss_grad_and_riichi_weight,
        test_bnet_v73_exact_conservation_and_hall_forbid,
        test_bnet_v73_hard_riichi_wait_masking,
        test_bnet_v73_sampler_vs_log_prob_exact_parity,
        test_bnet_v73_safetensors_metadata_and_gate2_helpers,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    print(f"ALL {len(tests)}/{len(tests)} PASSED", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
