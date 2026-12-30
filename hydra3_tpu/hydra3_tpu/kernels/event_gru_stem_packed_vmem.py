"""Wave-148D (Option 2C): Single-Kernel Fused Event-GRU + Bit-Packed Stem + RMSNorm + 3-Game Pack.

Eliminates 100% of the `[B, 40, W]` `eg_40` HBM round-trip between `event_gru_fused_vmem` and
`stem_pack_3g_packed_vmem` by fusing:
- Phase 1 (FWD) / Phase 3 (BWD): Dual-256 (`bt=512 = 256A + 256B`) Ping-Pong Event-GRU with
  Sliding-Window Reverse Conv Remat and exact `tile_max_len` early-exit.
- Phase 2 (FWD) / Phase 1 (BWD): 2-slot HBM-streamed 24-game (`8`-SB) loop combining Event-GRU
  3-game scatter (`t_chunks` early-exit), Wave-147A feature-major 4-game `TokPubPacked` unpacking,
  full-width `(960, 128)/(960, 256)` Stem + `w_out_proj` MXU GEMMs, RMSNorm, and contiguous
  3-game super-block (`r0_sb [n_sb, 128, W]`) packing directly in VMEM.

Exact `bt=512` vs 3-game SB boundary handling (`512 % 3 == 2`):
- FWD (`dimension_semantics=("arbitrary",)`): maintains a `40 KiB` (`carry_r0 [2, 40, W]` bf16)
  persistent VMEM carry buffer across tiles `bi = 0..n_b-1`, emitting contiguous 8-SB chunks
  for all 3 phases (`bi % 3 in {0, 1, 2}`), plus the final partial SB and `align_sb` tail zeros.
- BWD (`dimension_semantics=("arbitrary",)`): reads `dr0_sb [n_sb, 128, W]` directly from HBM
  in 2-slot ping-pong `dr0_stage [2, 9, 128, W]` (`8` SBs on `phase == 0`, `9` SBs on `phase != 0`,
  zero carry buffer), slicing each tile's exact owned game rows.

Target physical VMEM (`bt=512, T=72, W=256`):
- FWD Rollout `~26.2 MiB`, FWD Train `~35.2 MiB`, BWD `~52.2 MiB` (all well inside `92 MiB`).
"""

from __future__ import annotations

from .arch.v6e.event_gru import _stem_api as _impl

for _name in dir(_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_impl, _name)
del _name

__all__ = [
    _n
    for _n in (
        "estimate_event_gru_stem_packed_vmem_mib",
        "event_gru_stem_packed_vmem",
        "event_gru_stem_packed_vmem_op",
        "supports_event_gru_stem_packed",
    )
    if _n in globals()
]


def __getattr__(name: str, _impl=_impl) -> object:
    return getattr(_impl, name)


def __dir__(_impl=_impl) -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))


del _impl
