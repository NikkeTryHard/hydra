from __future__ import annotations

# Core architectural constants (v72_config.hpp:12-28, v72_model.hpp:19-22)
SEQ_LEN: int = 39
PUBLIC_WIRE_WIDTH: int = 128
PRIV_EXTRA_COLS: int = 16
PRIV_WIRE_WIDTH: int = PUBLIC_WIRE_WIDTH + PRIV_EXTRA_COLS  # 144
LEGACY_V5_PUBLIC_WIRE_WIDTH: int = 112
LEGACY_V5_PRIV_WIRE_WIDTH: int = LEGACY_V5_PUBLIC_WIRE_WIDTH + PRIV_EXTRA_COLS  # 128
LEGACY_PUBLIC_WIRE_WIDTH: int = 96
LEGACY_PRIV_EXTRA_COLS: int = 8
LEGACY_PRIV_WIRE_WIDTH: int = LEGACY_PUBLIC_WIRE_WIDTH + LEGACY_PRIV_EXTRA_COLS  # 104
MAX_EVENTS: int = 72
WIRE_VERSION_V72: int = 6
WIRE_VERSION_V73: int = 7
WIRE_VERSION_V8: int = 8
MAX_EVENTS_V72: int = 72
MAX_EVENTS_V73: int = 96
MAX_EVENTS_V8: int = MAX_EVENTS_V72
TOK_EXT_COLS_V73: int = 16
TOK_EXT_COLS_V8: int = 16
CAND_FEAT_COLS_V73: int = 16


def wire_has_tok_ext(wire_version: int) -> bool:
    """Return True iff `wire_version` carries the 16-col `[39, 16]` `tok_ext` split-stem slab."""
    return int(wire_version) in (WIRE_VERSION_V73, WIRE_VERSION_V8)


def wire_has_cand_feat(wire_version: int) -> bool:
    """Return True iff `wire_version` carries v7.3 per-candidate `[32, 16]` `cand_feat`."""
    return int(wire_version) == WIRE_VERSION_V73


def default_max_events_for_wire(wire_version: int) -> int:
    """Return default Event-GRU sequence length (`96` for v7.3, `72` for v7.2 and v8)."""
    return MAX_EVENTS_V73 if int(wire_version) == WIRE_VERSION_V73 else MAX_EVENTS_V72
