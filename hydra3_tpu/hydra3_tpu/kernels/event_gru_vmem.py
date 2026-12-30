"""Kernel 2 (Pass-3 SOL): Zero-Spill Single-Cohort VMEM Event-GRU & K2_v3.

Pass-3 TPU v6e-1 Trillium SOL upgrades fixing all three live Pass-2 silicon regressions:
1. Full Single-Cohort `bt=256` MXU Execution (100% 256-row MXU fill, half `MATPUSH` cycles):
   - Reverts Pass-2's `half_bt=128/64` two-cohort split so every `h @ wh` and `dpreh @ wh_t`
     executes at full 256-row MXU height (`72` launches/tile instead of `144`), and maps
     rollout `B=192` (`B > 128, W <= 384`) to 1× `bt=256` tile (same `b_pad=256`, 100% MXU fill).
   - Preserves chunk-hoisted Dual-MXU Backward projections (`c2 @ wx || hprev @ wh` at
     `M = 4*bt = 1024`), separated `dh_z` / `dh_u` VMEM buffers, pre-transposed `wh_t` / `wx_t`,
     and `(32, 128)` VPU sub-tiling (peak `<= 25` VREGs, zero VREG spills, zero 3D reshapes).
2. Zero Per-Step `db4_acc` VMEM RAW Stalls:
   - Accumulates `(dbr, dbz, dbn, dbhn)` strictly in 4 `(8, 128)` registers across every
     `(32, 128)` sub-tile and all 8 steps of each chunk, issuing 1 VMEM RMW per chunk
     (`9` per tile instead of `576` back-to-back VMEM RMWs).
3. Auto-Pipelined Mosaic `BlockSpec` DMA for `out_ref` (Fwd) and `dout_ref` (Bwd):
   - Eliminates all 11 manual 24-game `make_async_copy` loops per tile while keeping explicit
     VMEM strictly `< 64 MiB` inside `vmem_limit_mib=92` (`~33 MiB` Fwd, `~61 MiB` Bwd).
   - Keeps overlapped HBM `make_async_copy` exclusively for the 10 small parameter gradient
     flushes at `bi == n_b - 1`.
4. Low-XLU, Zero-Spill Unpack & Paired 3-Game Scatter + Batched 24-Game `w_out_proj`:
   - Replaces 29-op 6-field unpack + `pk_tr_buf` VMEM roundtrip with a 3-op branchless
     disjoint-column bit-test `(((p >> shift_c) & mask_c) == target_c)` directly into pure-2D
     `oh128_buf` (zero 1D/3D reshapes).
   - Packs all 3 games (`40 + 40 + 40 + 8 = 128` rows) into ONE `(128, 128)` XLU transpose per
     triplet, bakes `inv_cnt` directly into `ab_buf` (eliminating all `inv_cnt` XLU transposes,
     `inv_buf`, and post-multiplies — 4× fewer scatter XLUs), evaluates scatter masks in
     9-VREG `[72, 128]` tiles (`<= 19` VREGs peak, zero spills), and batches `w_out_proj` /
     `dw_out_proj` across 24 games (`43 -> 11` GEMMs and `dwout_acc` RMWs per tile).
"""

from __future__ import annotations

from .arch.v6e.event_gru import _event_api as _impl

for _name in dir(_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_impl, _name)
del _name

__all__ = [
    _n
    for _n in (
        "compute_next_info",
        "event_gru_fused_vmem",
        "make_event_gru_fused_vmem_op",
        "make_event_gru_vmem_op",
        "make_event_gru_vmem_tb_op",
    )
    if _n in globals()
]


def __getattr__(name: str, _impl=_impl) -> object:
    return getattr(_impl, name)


def __dir__(_impl=_impl) -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))


del _impl
