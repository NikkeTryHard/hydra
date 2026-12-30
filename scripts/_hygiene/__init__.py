"""Internal modules for the Hydra3 code hygiene gate."""

from __future__ import annotations

from _hygiene.active_rails import (
    RUST_LEGACY_ABI_ALLOWLIST as RUST_LEGACY_ABI_ALLOWLIST,
)
from _hygiene.active_rails import (
    _collect_active_source_files as _collect_active_source_files,
)
from _hygiene.active_rails import (
    _has_legacy_segment as _has_legacy_segment,
)
from _hygiene.active_rails import (
    _is_legacy_rel as _is_legacy_rel,
)
from _hygiene.active_rails import (
    _py_imported_modules as _py_imported_modules,
)
from _hygiene.active_rails import (
    _read_allowlist as _read_allowlist,
)
from _hygiene.active_rails import (
    check_active_line_cap as check_active_line_cap,
)
from _hygiene.active_rails import (
    check_active_no_legacy as check_active_no_legacy,
)
from _hygiene.format_gate import (
    _collect_cpp_files as _collect_cpp_files,
)
from _hygiene.format_gate import (
    main as main,
)
from _hygiene.format_gate import (
    scan_banners as scan_banners,
)
from _hygiene.isolation import (
    GPU_ISOLATION_RULES as GPU_ISOLATION_RULES,
)
from _hygiene.isolation import (
    LEGACY_MAHCU_PARAM_EXEMPT as LEGACY_MAHCU_PARAM_EXEMPT,
)
from _hygiene.isolation import (
    TPU_ISOLATION_RULES as TPU_ISOLATION_RULES,
)
from _hygiene.isolation import (
    IsolationRule as IsolationRule,
)
from _hygiene.isolation import (
    check_gpu_isolation as check_gpu_isolation,
)
from _hygiene.isolation import (
    check_tpu_isolation as check_tpu_isolation,
)
from _hygiene.params import (
    ATTR_MACROS as ATTR_MACROS,
)
from _hygiene.params import (
    COMMENT_STR_RE as COMMENT_STR_RE,
)
from _hygiene.params import (
    CPP_HYGIENE_SUFFIXES as CPP_HYGIENE_SUFFIXES,
)
from _hygiene.params import (
    CPP_SUFFIXES as CPP_SUFFIXES,
)
from _hygiene.params import (
    DECL_AFTER_RE as DECL_AFTER_RE,
)
from _hygiene.params import (
    FP8_SPECS as FP8_SPECS,
)
from _hygiene.params import (
    GLOBAL_RE as GLOBAL_RE,
)
from _hygiene.params import (
    IDENT_RE as IDENT_RE,
)
from _hygiene.params import (
    INCLUDE_RE as INCLUDE_RE,
)
from _hygiene.params import (
    LAUNCH_RE as LAUNCH_RE,
)
from _hygiene.params import (
    NON_TYPE_WORDS as NON_TYPE_WORDS,
)
from _hygiene.params import (
    PRAGMA_RE as PRAGMA_RE,
)
from _hygiene.params import (
    PREFIX_RE as PREFIX_RE,
)
from _hygiene.params import (
    PY_IMPORT_LINE_RE as PY_IMPORT_LINE_RE,
)
from _hygiene.params import (
    RS_LEGACY_USE_RE as RS_LEGACY_USE_RE,
)
from _hygiene.params import (
    SKIP_ACTIVE_PREFIXES as SKIP_ACTIVE_PREFIXES,
)
from _hygiene.params import (
    SOURCE_SUFFIXES as SOURCE_SUFFIXES,
)
from _hygiene.params import (
    TCGEN05_RE as TCGEN05_RE,
)
from _hygiene.params import (
    WORD_CH as WORD_CH,
)
from _hygiene.params import (
    WS_RE as WS_RE,
)
from _hygiene.params import (
    _skip_ws as _skip_ws,
)
from _hygiene.params import (
    _strip_py_comments_and_strings as _strip_py_comments_and_strings,
)
from _hygiene.params import (
    bad_lines as bad_lines,
)
from _hygiene.params import (
    count_params as count_params,
)
from _hygiene.params import (
    find_signatures as find_signatures,
)
from _hygiene.params import (
    match_delim as match_delim,
)
from _hygiene.params import (
    strip_comments as strip_comments,
)

__all__ = [
    "ATTR_MACROS",
    "COMMENT_STR_RE",
    "CPP_HYGIENE_SUFFIXES",
    "CPP_SUFFIXES",
    "DECL_AFTER_RE",
    "FP8_SPECS",
    "GLOBAL_RE",
    "GPU_ISOLATION_RULES",
    "IDENT_RE",
    "INCLUDE_RE",
    "LAUNCH_RE",
    "LEGACY_MAHCU_PARAM_EXEMPT",
    "NON_TYPE_WORDS",
    "PRAGMA_RE",
    "PREFIX_RE",
    "PY_IMPORT_LINE_RE",
    "RS_LEGACY_USE_RE",
    "RUST_LEGACY_ABI_ALLOWLIST",
    "SKIP_ACTIVE_PREFIXES",
    "SOURCE_SUFFIXES",
    "TCGEN05_RE",
    "TPU_ISOLATION_RULES",
    "WORD_CH",
    "WS_RE",
    "IsolationRule",
    "_collect_active_source_files",
    "_collect_cpp_files",
    "_has_legacy_segment",
    "_is_legacy_rel",
    "_py_imported_modules",
    "_read_allowlist",
    "_skip_ws",
    "_strip_py_comments_and_strings",
    "bad_lines",
    "check_active_line_cap",
    "check_active_no_legacy",
    "check_gpu_isolation",
    "check_tpu_isolation",
    "count_params",
    "find_signatures",
    "main",
    "match_delim",
    "scan_banners",
    "strip_comments",
]
