from __future__ import annotations

try:
    from _edit_scorer_vmem_allk_chosen_fp32_bf16 import (
        test_edit_scorer_all_k_vmem_exact_fp32_and_bf16_edge_cases,
        test_edit_scorer_all_k_vmem_production_batch_sizes,
        test_edit_scorer_chosen_vmem_fp32_bf16_and_batch_sizes,
    )
    from _edit_scorer_vmem_mosaic_and_cpp_host import (
        test_cpp_host_desc_bk_and_partition_parity,
        test_mosaic_tpu_v6e_lowering_and_invariants,
    )
except ModuleNotFoundError:
    from tests._edit_scorer_vmem_allk_chosen_fp32_bf16 import (
        test_edit_scorer_all_k_vmem_exact_fp32_and_bf16_edge_cases,
        test_edit_scorer_all_k_vmem_production_batch_sizes,
        test_edit_scorer_chosen_vmem_fp32_bf16_and_batch_sizes,
    )
    from tests._edit_scorer_vmem_mosaic_and_cpp_host import (
        test_cpp_host_desc_bk_and_partition_parity,
        test_mosaic_tpu_v6e_lowering_and_invariants,
    )


__all__ = [
    "test_cpp_host_desc_bk_and_partition_parity",
    "test_edit_scorer_all_k_vmem_exact_fp32_and_bf16_edge_cases",
    "test_edit_scorer_all_k_vmem_production_batch_sizes",
    "test_edit_scorer_chosen_vmem_fp32_bf16_and_batch_sizes",
    "test_mosaic_tpu_v6e_lowering_and_invariants",
]


if __name__ == "__main__":
    test_edit_scorer_all_k_vmem_exact_fp32_and_bf16_edge_cases()
    test_edit_scorer_all_k_vmem_production_batch_sizes()
    test_edit_scorer_chosen_vmem_fp32_bf16_and_batch_sizes()
    test_mosaic_tpu_v6e_lowering_and_invariants()
    test_cpp_host_desc_bk_and_partition_parity()
    print("ALL WAVE-8 OPTION-A EDITSCORER VMEM + C++ HOST POOL TESTS PASSED!")
