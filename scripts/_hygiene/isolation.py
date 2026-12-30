"""GPU and TPU hardware isolation rules and checks."""

from __future__ import annotations

import re
from typing import NamedTuple

from _hygiene.params import (
    INCLUDE_RE,
    PY_IMPORT_LINE_RE,
    _strip_py_comments_and_strings,
)


class IsolationRule(NamedTuple):
    name: str
    prefixes: tuple[str, ...]
    exact: frozenset[str]
    inc_pat: re.Pattern[str]
    code_pat: re.Pattern[str] | None = None
    exclude_prefixes: tuple[str, ...] = ()
    exclude_exact: frozenset[str] = frozenset()


# Legacy MahCu pair grandfathered with >10 kernel/launch params (all other mahcu/cuda/ enforce <=10).
LEGACY_MAHCU_PARAM_EXEMPT = frozenset({"mahcu/cuda/packet.cu", "mahcu/cuda/packet.hpp"})


GPU_ISOLATION_RULES: tuple[IsolationRule, ...] = (
    IsolationRule(
        name="v71/common",
        prefixes=("hydra3_cpp/legacy/cuda/v71/common/",),
        exact=frozenset(),
        inc_pat=re.compile(
            r"v71/arch/|g4_opt|h100_opt|h100_ffn_evt|h100_tf32_gemm|h100_ptx|h100_env"
            r"|sm120a_mxfp8|mxfp8_sm120a"
        ),
        code_pat=re.compile(
            r"\b(?:is_h100|query_cur_is_hopper|HopperH100|BlackwellG4"
            r"|sm120a_mxfp8|mxfp8_sm120a"
            r"|try_launch_v71_[A-Za-z0-9_]*_h100(?:_[A-Za-z0-9_]*)?)\b"
            r"|\bg4_impl\s*::",
            re.ASCII,
        ),
    ),
    IsolationRule(
        name="v71/arch/g4",
        prefixes=("hydra3_cpp/legacy/cuda/v71/arch/g4/",),
        exact=frozenset(),
        inc_pat=re.compile(r"arch/h100|h100|sm120a_mxfp8|mxfp8_sm120a"),
        code_pat=re.compile(
            r"\b(?:is_h100|query_cur_is_hopper|HopperH100|sm120a_mxfp8|mxfp8_sm120a"
            r"|try_launch_v71_[A-Za-z0-9_]*_h100(?:_[A-Za-z0-9_]*)?"
            r"|query_cur_bwd_sm_count)\b",
            re.ASCII,
        ),
    ),
    IsolationRule(
        name="v71/arch/h100",
        prefixes=("hydra3_cpp/legacy/cuda/v71/arch/h100/",),
        exact=frozenset(),
        inc_pat=re.compile(r"arch/g4|g4_opt|sm120a_mxfp8|mxfp8_sm120a"),
        code_pat=re.compile(
            r"\bg4_impl\s*::"
            r"|\b(?:launch_v71_[A-Za-z0-9_]*_g4(?:_[A-Za-z0-9_]*)?|BlackwellG4"
            r"|sm120a_mxfp8|mxfp8_sm120a)\b",
            re.ASCII,
        ),
    ),
    IsolationRule(
        name="v71/arch/sm120a_mxfp8",
        prefixes=("hydra3_cpp/legacy/cuda/v71/arch/sm120a_mxfp8/",),
        exact=frozenset({"hydra3_cpp/include/hydra3/v71/arch/sm120a_mxfp8.cuh"}),
        inc_pat=re.compile(
            r"arch/g4|g4_opt|arch/h100|h100_opt|h100_tf32|h100_ffn_evt|h100_phase5|v72/arch/"
        ),
        code_pat=re.compile(
            r"\b(?:is_h100|query_cur_is_hopper|HopperH100|BlackwellG4)\b|\bg4_impl\s*::",
            re.ASCII,
        ),
    ),
    IsolationRule(
        name="v71/arch/h100 header",
        prefixes=(),
        exact=frozenset(
            {
                "hydra3_cpp/include/hydra3/v71/arch/h100_opt.cuh",
                "hydra3_cpp/include/hydra3/v71/arch/h100_ffn_evt.cuh",
                "hydra3_cpp/include/hydra3/v71/arch/h100_tf32.cuh",
                "hydra3_cpp/include/hydra3/v71/arch/h100_tf32_gemm.cuh",
                "hydra3_cpp/legacy/include/hydra3/v71/arch/h100_phase5.cuh",
            }
        ),
        inc_pat=re.compile(r"arch/g4|g4_opt|sm120a_mxfp8|mxfp8_sm120a"),
    ),
    IsolationRule(
        name="v71/arch/g4 header",
        prefixes=(),
        exact=frozenset({"hydra3_cpp/include/hydra3/v71/arch/g4_opt.cuh"}),
        inc_pat=re.compile(r"arch/h100|h100|sm120a_mxfp8|mxfp8_sm120a"),
    ),
    IsolationRule(
        name="v72/common",
        prefixes=("hydra3_cpp/cuda/v72/common/",),
        exact=frozenset(),
        inc_pat=re.compile(r"v71/arch/|v72/arch/|sm120_opt|gh200_opt|gh200_evt|h100|g4_opt"),
        code_pat=re.compile(
            r"\b(?:sm120|v72_use_sm120_opt|gh200|v72_use_gh200_opt"
            r"|HopperH100|BlackwellG4|Rtx5070|is_h100)\b",
            re.ASCII,
        ),
    ),
    IsolationRule(
        name="v72/common header",
        prefixes=("hydra3_cpp/include/hydra3/v72/",),
        exact=frozenset(),
        inc_pat=re.compile(r"v71/arch/|v72/arch/|sm120_opt|gh200_opt|gh200_evt|h100|g4_opt"),
        code_pat=re.compile(
            r"\b(?:sm120|v72_use_sm120_opt|gh200|v72_use_gh200_opt"
            r"|HopperH100|BlackwellG4|Rtx5070|is_h100)\b",
            re.ASCII,
        ),
        exclude_prefixes=("hydra3_cpp/include/hydra3/v72/arch/",),
        exclude_exact=frozenset({"hydra3_cpp/include/hydra3/v72/v72_gpu_target.hpp"}),
    ),
    IsolationRule(
        name="v72/arch/sm120",
        prefixes=("hydra3_cpp/cuda/v72/arch/sm120/",),
        exact=frozenset(),
        inc_pat=re.compile(r"v71/arch/|v72/arch/gh200|gh200_opt|gh200_evt|h100|g4_opt"),
        code_pat=re.compile(
            r"\b(?:HopperH100|is_h100|BlackwellG4|gh200|v72_use_gh200_opt)\b", re.ASCII
        ),
    ),
    IsolationRule(
        name="v72/arch/sm120 header",
        prefixes=("hydra3_cpp/include/hydra3/v72/arch/sm120",),
        exact=frozenset(),
        inc_pat=re.compile(r"v71/arch/|v72/arch/gh200|gh200_opt|gh200_evt|h100|g4_opt"),
        code_pat=re.compile(
            r"\b(?:HopperH100|is_h100|BlackwellG4|gh200|v72_use_gh200_opt)\b", re.ASCII
        ),
    ),
    IsolationRule(
        name="v72/arch/gh200",
        prefixes=("hydra3_cpp/cuda/v72/arch/gh200/",),
        exact=frozenset(),
        inc_pat=re.compile(r"v71/arch/|v72/arch/sm120|sm120_opt|g4_opt"),
        code_pat=re.compile(r"\b(?:BlackwellG4|Rtx5070|sm120|v72_use_sm120_opt)\b", re.ASCII),
    ),
    IsolationRule(
        name="v72/arch/gh200 header",
        prefixes=("hydra3_cpp/include/hydra3/v72/arch/gh200",),
        exact=frozenset(),
        inc_pat=re.compile(r"v71/arch/|v72/arch/sm120|sm120_opt|g4_opt"),
        code_pat=re.compile(r"\b(?:BlackwellG4|Rtx5070|sm120|v72_use_sm120_opt)\b", re.ASCII),
    ),
    IsolationRule(
        name="cuda/shared",
        prefixes=("hydra3_cpp/cuda/shared/", "hydra3_cpp/include/hydra3/shared/"),
        exact=frozenset(),
        inc_pat=re.compile(
            r"v71/arch/|v72/arch/|sm120_opt|gh200_opt|gh200_evt|h100_opt|g4_opt"
            r"|sm120a_mxfp8|mxfp8_sm120a|legacy/"
        ),
        code_pat=re.compile(
            r"\b(?:sm120|gh200|v72_use_sm120_opt|v72_use_gh200_opt|Rtx5070)\b", re.ASCII
        ),
    ),
    IsolationRule(
        name="cuda/ext/hydra711",
        prefixes=("hydra3_cpp/cuda/ext/hydra711/",),
        exact=frozenset(),
        inc_pat=re.compile(
            r"v72/arch/|v72/common/|sm120_opt|gh200_opt|gh200_evt|sm120a_mxfp8"
            r"|mxfp8_sm120a|legacy/"
        ),
        code_pat=re.compile(
            r"\b(?:sm120|gh200|v72_use_sm120_opt|v72_use_gh200_opt|Rtx5070)\b", re.ASCII
        ),
    ),
    IsolationRule(
        name="cuda/ext",
        prefixes=("hydra3_cpp/cuda/ext/",),
        exact=frozenset(
            {
                "hydra3_cpp/include/hydra3/ext/mortal_v4_gpu.hpp",
                "hydra3_cpp/include/hydra3/ext/epsilon_prism_gpu.hpp",
            }
        ),
        exclude_prefixes=("hydra3_cpp/cuda/ext/hydra711/",),
        inc_pat=re.compile(
            r"v71/arch/|v72/arch/|sm120_opt|gh200_opt|gh200_evt|h100_opt|g4_opt|sm120a_mxfp8"
        ),
        code_pat=re.compile(
            r"\b(?:sm_count(?:_u)?|multiProcessorCount)\s*(?:>=|>)\s*(?:[5-9]\d|\d{3,})"
            r"|\bcc_maj(?:or)?\s*(?:>=|>)\s*9\b"
            r"|\b(?:BlackwellG4|HopperH100|Rtx5070|is_h100|query_cur_is_hopper"
            r"|v72_use_sm120_opt|v72_use_gh200_opt|sm120a_mxfp8|mxfp8_sm120a)\b"
            r"|\bg4_impl\s*::",
            re.ASCII,
        ),
    ),
)

TPU_ISOLATION_RULES: tuple[IsolationRule, ...] = (
    IsolationRule(
        name="tpu/common",
        prefixes=("hydra3_tpu/hydra3_tpu/kernels/common/", "hydra3_tpu/hydra3_tpu/ext/"),
        exact=frozenset(),
        inc_pat=re.compile(r"(?:^|\.)arch\.(?:v6e|v5e)\b|(?:^|/)arch/(?:v6e|v5e)/"),
        code_pat=re.compile(r"\bxla_tpu_scoped_vmem_limit_kib\b|\b98304\b"),
        exclude_prefixes=("hydra3_tpu/hydra3_tpu/ext/arch/",),
        exclude_exact=frozenset({"hydra3_tpu/hydra3_tpu/kernels/common/dispatch.py"}),
    ),
    IsolationRule(
        name="tpu/v6e",
        prefixes=(
            "hydra3_tpu/hydra3_tpu/kernels/arch/v6e/",
            "hydra3_tpu/hydra3_tpu/ext/arch/v6e/",
        ),
        exact=frozenset(),
        inc_pat=re.compile(r"(?:^|\.)arch\.v5e\b|(?:^|/)arch/v5e/|(?:^|/)legacy/"),
        code_pat=re.compile(r"\bv5e\b"),
    ),
    IsolationRule(
        name="tpu/v5e",
        prefixes=(
            "hydra3_tpu/hydra3_tpu/kernels/arch/v5e/",
            "hydra3_tpu/hydra3_tpu/ext/arch/v5e/",
        ),
        exact=frozenset(),
        inc_pat=re.compile(r"(?:^|\.)arch\.v6e\b|(?:^|/)arch/v6e/|(?:^|/)legacy/"),
        code_pat=re.compile(r"\bv6e\b|\bxla_tpu_scoped_vmem_limit_kib\b|\b98304\b"),
    ),
)


def check_gpu_isolation(rel: str, no_comments: str, clean: str) -> list[str]:
    out: list[str] = []
    for rule in GPU_ISOLATION_RULES:
        if rel in rule.exclude_exact or any(rel.startswith(p) for p in rule.exclude_prefixes):
            continue
        if rel not in rule.exact and not any(rel.startswith(p) for p in rule.prefixes):
            continue
        for m in INCLUDE_RE.finditer(no_comments):
            hdr = m.group(1)
            if rule.inc_pat.search(hdr):
                ln = no_comments.count("\n", 0, m.start()) + 1
                out.append(
                    f"FAIL: GPU isolation violation ({rule.name}): {rel}:{ln}: "
                    f"forbidden #include '{hdr}'"
                )
        if rule.code_pat is not None:
            for m in rule.code_pat.finditer(clean):
                ln = clean.count("\n", 0, m.start()) + 1
                out.append(
                    f"FAIL: GPU isolation violation ({rule.name}): {rel}:{ln}: "
                    f"forbidden reference '{m.group(0)}'"
                )
    return out


def check_tpu_isolation(rel: str, raw: str) -> list[str]:
    out: list[str] = []
    code = _strip_py_comments_and_strings(raw)
    for rule in TPU_ISOLATION_RULES:
        if rel in rule.exclude_exact or any(rel.startswith(p) for p in rule.exclude_prefixes):
            continue
        if rel not in rule.exact and not any(rel.startswith(p) for p in rule.prefixes):
            continue
        for n, line in enumerate(raw.split("\n"), 1):
            if not PY_IMPORT_LINE_RE.match(line):
                continue
            if rule.inc_pat.search(line):
                out.append(
                    f"FAIL: TPU isolation violation ({rule.name}): {rel}:{n}: "
                    f"forbidden import '{line.strip()}'"
                )
        if rule.code_pat is not None:
            for m in rule.code_pat.finditer(code):
                ln = code.count("\n", 0, m.start()) + 1
                out.append(
                    f"FAIL: TPU isolation violation ({rule.name}): {rel}:{ln}: "
                    f"forbidden reference '{m.group(0)}'"
                )
    return out
