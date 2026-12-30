from __future__ import annotations

try:
    from _bc_tpu_v72_checkpoint_privq_and_ema import (
        test_bc_checkpoint_roundtrip_5m_clean_v6_and_5m_v7,
        test_compact_privq_parity_and_ema_warmup,
        test_init_privq_factorization_a_guard,
    )
    from _bc_tpu_v72_loss_masks_and_grad_accum import (
        test_bc_grad_accum_scan_matches_full_batch_grad,
        test_bc_loss_masks_padded_and_illegal_zero_nan,
    )
except ModuleNotFoundError:
    from tests._bc_tpu_v72_checkpoint_privq_and_ema import (
        test_bc_checkpoint_roundtrip_5m_clean_v6_and_5m_v7,
        test_compact_privq_parity_and_ema_warmup,
        test_init_privq_factorization_a_guard,
    )
    from tests._bc_tpu_v72_loss_masks_and_grad_accum import (
        test_bc_grad_accum_scan_matches_full_batch_grad,
        test_bc_loss_masks_padded_and_illegal_zero_nan,
    )


__all__ = [
    "test_bc_checkpoint_roundtrip_5m_clean_v6_and_5m_v7",
    "test_bc_grad_accum_scan_matches_full_batch_grad",
    "test_bc_loss_masks_padded_and_illegal_zero_nan",
    "test_compact_privq_parity_and_ema_warmup",
    "test_init_privq_factorization_a_guard",
]


if __name__ == "__main__":
    test_bc_loss_masks_padded_and_illegal_zero_nan()
    print("PASS test_bc_loss_masks_padded_and_illegal_zero_nan", flush=True)
    test_bc_grad_accum_scan_matches_full_batch_grad()
    print("PASS test_bc_grad_accum_scan_matches_full_batch_grad", flush=True)
    test_bc_checkpoint_roundtrip_5m_clean_v6_and_5m_v7()
    print("PASS test_bc_checkpoint_roundtrip_5m_clean_v6_and_5m_v7", flush=True)
    test_compact_privq_parity_and_ema_warmup()
    print("PASS test_compact_privq_parity_and_ema_warmup", flush=True)
    test_init_privq_factorization_a_guard()
    print("PASS test_init_privq_factorization_a_guard", flush=True)
