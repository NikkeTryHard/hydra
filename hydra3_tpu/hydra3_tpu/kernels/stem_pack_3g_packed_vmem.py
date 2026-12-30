"""Wave-147A: SOL Feature-Major Batched `TokPubPacked` VMEM Unpacker + Stem + RMSNorm + 3-Game Pack.

Replaces `[B, 39, 128]` BF16 (`9,984 B/lane`) H2D/HBM reads with bit-packed `(tok_tile_u32,
tok_meta_bf16)` (`[B, 384]` `uint32` + `[B, 5, 128]` `bfloat16`, `2,816 B/lane` = `3.55x` wire
compression) unpacked on-chip inside TPU `v6e` VMEM before the Stem GEMM.

Wave-147A XLU/MXU SOL architecture (vs Wave-145C per-game unpacker):
- Unpacks 4 games (`4 x 32 = 128` tile rows `0..31`) simultaneously in feature-major `(128, 128)`
  BF16 layout using 3 native `(8, 128)` `pltpu.roll` lane-rotates + 16 8-feature VREG slabs +
  1 single `(128, 128)` BF16 `tpu.transpose` per 4 games (`6` BF16 transposes for all 24 games).
- Unpacks rows `32..33` of ALL `bg <= 24` games simultaneously (`2 * bg <= 48 <= 128` lanes) using
  1 single `(128, 128)` `uint32` `tpu.transpose` of `S2` + 1 single `(128, 128)` BF16 `tpu.transpose`.
- Cuts total `(128, 128)` XLU transposes per 24-game tile (8 SBs) from `72` `u32` (`9.0`/SB) down
  to `1` `u32` + `7` `bf16` (`1.0`/SB = `9.0x` fewer transposes, `~16x` fewer XLU cycles).
- Guards Stage-2B Dama (`cols 112..119, 121..122` + dense `col112`) with runtime scalar `@pl.when`
  (`scf.if`, skipped on `~88%–97%` of real Mahjong games) and batches 4 games into 1 tiny
  `(16, 128) @ (128, 128)` MXU scatter (`0` MXU ops for rows `32..33` Dama), cutting static Dama
  MXU launches `4x`, worst-case Dama FLOPs `10x`, and real-game Dama FLOPs `~85x`.
- Preserves exact 0-ULP bit parity vs `mahcu_tpu_wire.hpp` / `mahcu_tpu_wire_packed.hpp`, ZERO
  dynamic gathers, ZERO `stablehlo.scatter`, ZERO 3D reshapes, ZERO shape-changing `u32<->bf16`
  bitcasts, and physical VMEM `<= 6.5 MiB / 92 MiB` across all production widths and variants.
"""

from __future__ import annotations

import sys
import types
from importlib import import_module as _import_module
from typing import Any as _Any

_SPEC = (
    ".arch.v6e.stem_pack.common|Any PACKED_FEAT_LUT_ROWS PACKED_LUT_ROWS TOK_META_ROWS "
    "TOK_TILE_U32_COLS _DERIVED_COLS _FEAT_WORD_SRC _PACKED_FEAT_LUT_U32_NP "
    "_PACKED_LUT_U32_NP _RECENCY_COL_TO_SLOT _RECENCY_COLS_ORDER _STEP_RECENCY_COL "
    "_STEP_RECENCY_SHIFT _TURN_RECENCY_W6 _TURN_RECENCY_W7 _VMEM_TARGET_MIB "
    "_W1_BINARY_COLS _W2_BINARY_COLS _build_packed_tables_np _collapse_4_sublanes "
    "_extract_w07_pair4g _load_slice_bg_pad8 _lp_kw _roll _row_valid_mask_64 _sum8 jax "
    "jnp lax math np unpack_tok_pub_packed_jax\n"
    ".arch.v6e.stem_pack.packed_unpack|_apply_dama_4g_to_feat_buf "
    "_apply_dama_tail_to_feat_buf _load_eg_sb_chunk _unpack_128_rows_to_feat_buf "
    "_unpack_and_pack_to_sb\n"
    ".arch.v6e.stem_pack.packed_fwd|_stem_pack_3g_packed_fwd_pallas "
    "make_tpu_compiler_params pl pltpu\n"
    ".arch.v6e.stem_pack.packed_bwd|_stem_pack_3g_packed_bwd_pallas\n"
    ".arch.v6e.stem_pack.packed_op|_log_bytes _phys_bytes _prep_stem_weights_and_tables "
    "_select_sb_per_tile _stem_pack_3g_packed_bwd _stem_pack_3g_packed_fwd "
    "_stem_pack_3g_packed_op SEQ_LEN estimate_stem_pack_3g_packed_vmem_mib partial\n"
    ".arch.v6e.stem_pack|V72ModelConfig _as_u16_tokens stem_pack_3g_packed_vmem "
    "stem_pack_3g_packed_vmem_op"
)
_EXPORTS: dict[str, str] = {}
for _entry in _SPEC.splitlines():
    _mod, _, _names = _entry.partition("|")
    _EXPORTS.update(dict.fromkeys(_names.split(), _mod))
_SUBMODULES: tuple[str, ...] = tuple(dict.fromkeys(_EXPORTS.values()))

_PUBLIC = (
    "PACKED_FEAT_LUT_ROWS",
    "PACKED_LUT_ROWS",
    "TOK_META_ROWS",
    "TOK_TILE_U32_COLS",
    "estimate_stem_pack_3g_packed_vmem_mib",
    "stem_pack_3g_packed_vmem",
    "stem_pack_3g_packed_vmem_op",
    "unpack_tok_pub_packed_jax",
)
__all__ = list(_PUBLIC)


def __getattr__(name: str) -> _Any:
    mod = _EXPORTS.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(_import_module(mod, __package__), name)


class _FacadeModule(types.ModuleType):
    _orig_sub_attrs: dict[str, list[tuple[types.ModuleType, _Any]]]

    def __setattr__(self, name: str, value: _Any) -> None:
        if (name.startswith("__") and name.endswith("__")) or name == "_orig_sub_attrs":
            super().__setattr__(name, value)
            return
        orig_map: dict[str, list[tuple[types.ModuleType, _Any]]] | None = self.__dict__.get(
            "_orig_sub_attrs"
        )
        if orig_map is None:
            orig_map = {}
            object.__setattr__(self, "_orig_sub_attrs", orig_map)
        record_orig = name not in orig_map
        # Phase 1: import ALL backing submodules before any setattr mutation.
        loaded = [_import_module(target, __package__) for target in _SUBMODULES]
        targets: list[tuple[types.ModuleType, str]] = []
        seen: set[tuple[int, str]] = set()
        for sub in loaded:
            key = (id(sub), name)
            if key in seen:
                continue
            seen.add(key)
            if name in sub.__dict__:
                targets.append((sub, name))
        # Phase 2: record pre-patch originals, then apply setattr or restore-and-pop.
        if record_orig:
            saved: list[tuple[types.ModuleType, _Any]] = [
                (sub, sub.__dict__[target_attr]) for sub, target_attr in targets
            ]
            if saved:
                orig_map[name] = saved
            for sub, target_attr in targets:
                setattr(sub, target_attr, value)
        else:
            existing = orig_map[name]
            if all(value is orig for _, orig in existing):
                for sub, orig in existing:
                    setattr(sub, name, orig)
                orig_map.pop(name, None)
            else:
                for sub, target_attr in targets:
                    setattr(sub, target_attr, value)
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        if (name.startswith("__") and name.endswith("__")) or name == "_orig_sub_attrs":
            super().__delattr__(name)
            return
        orig_map: dict[str, list[tuple[types.ModuleType, _Any]]] | None = self.__dict__.get(
            "_orig_sub_attrs"
        )
        saved = orig_map.pop(name, None) if orig_map is not None else None
        if name in self.__dict__ or saved is None:
            super().__delattr__(name)
        if saved is not None:
            for sub, orig in saved:
                setattr(sub, name, orig)


_facade_mod = sys.modules[__name__]
object.__setattr__(_facade_mod, "_orig_sub_attrs", {})
_facade_mod.__class__ = _FacadeModule


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
