"""Fast CPU & offline TPU v6e MLIR verification for Wave-145C `TokPubPacked` VMEM stem.

Verifies all Wave-145C deliverables in `< 20s` total (no slow CPU Pallas `interpret=True` loops):
1. Pure-JAX unpacker `unpack_tok_pub_packed_jax` exhaustive 128-column domain checks:
   all bitfields `w0..w7`, `memset(0)` lane, exact 0-ULP turn-recency LUT (`0..31`) & step-recency
   LUT (`0..255`), `col63` `u * inv_du`, `col104` derived logic, `col108` 5-level suji danger,
   Sparse-16 Stage-2B Dama (`d0..d4`) + dense `col112_bf16[34]` (both, sparse-only, dense-only,
   >16 dense rows), always-zero cols `{109, 110, 111, 126, 127}`, `tok_meta` passthrough, and
   `s3_zero_suited_green` Trap #1 + `sanitize_tok_pub_s3_packed` Traps #2/#3.
2. Exact `permute_tok_pub_packed` 6-permutation `S_3` 0-ULP parity vs `permute_tok_pub(unpack(...))`
   (scalar & batched `perm_idx`, `dama_row_ids` remap, dense `col112` word-117 boundary, Traps #2/#3,
   `uint16` & `bfloat16` meta dtypes, group inverse & composition).
3. Offline `TPU v6 lite` `jax.export(..., platforms=("tpu",))` MLIR lowering for
   `stem_pack_3g_packed_vmem` FWD + BWD at `B=2048` and `B=512` (`W=256` `bg=24` and `W=512`
   `bg=24` FWD / `bg=12` BWD fallback): asserts `@tpu_custom_call`, both FWD & BWD kernels present,
   `0` `stablehlo.scatter`, `0` `stablehlo.gather`, and physical VMEM `<= 6.5 MiB / 92 MiB`.
4. Eager/CPU parity executing the unmodified Pallas FWD + BWD kernel bodies against `stem_pack_3g_vmem`
   and pure-JAX reference (`d_stem_w`, `d_pos_emb`, `d_gamma`, `d_eg`, `d_w_ext`, `bg=24` & `bg=12`,
   non-divisible `B=30`, `s3_zero_suited_green`), plus end-to-end `model.py` (`forward_model`,
   `backbone_forward`, `privq_tql_attn_entropy_probe`, `dispatch.make_kernel_ops`) `tokens_packed`
   vs unpacked `tok_pub` parity.
"""

from __future__ import annotations

try:
    from _stem_pack_3g_packed_common import time
    from _stem_pack_3g_packed_eager_kernel_and_model import test_4_eager_kernel_and_model_parity
    from _stem_pack_3g_packed_unpack_and_s3_permute import (
        test_1_unpack_exhaustive_domain,
        test_2_s3_permute_packed_parity,
    )
    from _stem_pack_3g_packed_vmem_budget_and_mlir import test_3_vmem_budget_and_tpu_v6e_mlir
except ModuleNotFoundError:
    from tests._stem_pack_3g_packed_common import time
    from tests._stem_pack_3g_packed_eager_kernel_and_model import (
        test_4_eager_kernel_and_model_parity,
    )
    from tests._stem_pack_3g_packed_unpack_and_s3_permute import (
        test_1_unpack_exhaustive_domain,
        test_2_s3_permute_packed_parity,
    )
    from tests._stem_pack_3g_packed_vmem_budget_and_mlir import test_3_vmem_budget_and_tpu_v6e_mlir


def main() -> None:
    t0 = time.perf_counter()
    test_1_unpack_exhaustive_domain()
    test_2_s3_permute_packed_parity()
    test_3_vmem_budget_and_tpu_v6e_mlir()
    test_4_eager_kernel_and_model_parity()
    print(
        f"[ALL PASS] Wave-145C test_stem_pack_3g_packed completed in {time.perf_counter() - t0:.2f}s"
    )


if __name__ == "__main__":
    main()
