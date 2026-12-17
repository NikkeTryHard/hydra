#!/usr/bin/env python3
"""Hygiene gate for Hydra3: format, line caps, pragmas, tcgen05, params, FP8, isolation, banners."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

from check_no_banners import scan_repo as scan_banners

PRAGMA_RE = re.compile(
    r"#[ \t]*pragma[ \t]+(?:(?:GCC|clang)[ \t]+diagnostic[ \t]+ignored|nv_diag_suppress)"
)
TCGEN05_RE = re.compile(r"\btcgen05\b", re.ASCII)
COMMENT_STR_RE = re.compile(
    r'R"([^\s()\\]{0,16})\(.*?\)\1"'
    r'|"(?:\\.|[^"\\\n])*"'
    r"|(?<![0-9A-Fa-f])'(?:\\.|[^'\\\n])*'"
    r"|//[^\n]*"
    r"|/\*.*?\*/",
    re.DOTALL,
)
INCLUDE_RE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*[<"]([^">]+)[">]', re.MULTILINE)
CPP_SUFFIXES = frozenset({".cu", ".cuh", ".cpp", ".hpp", ".h"})


class IsolationRule(NamedTuple):
    name: str
    prefixes: tuple[str, ...]
    exact: frozenset[str]
    inc_pat: re.Pattern[str]
    code_pat: re.Pattern[str] | None = None
    exclude_prefixes: tuple[str, ...] = ()
    exclude_exact: frozenset[str] = frozenset()


# Legacy MahCu file grandfathered with >10 kernel/launch params (all other mahcu/cuda/ enforce <=10).
LEGACY_MAHCU_PARAM_EXEMPT = frozenset({"mahcu/cuda/packet.cu"})


GPU_ISOLATION_RULES: tuple[IsolationRule, ...] = (
    IsolationRule(
        name="v71/common",
        prefixes=("hydra3_cpp/cuda/v71/common/",),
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
        prefixes=("hydra3_cpp/cuda/v71/arch/g4/",),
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
        prefixes=("hydra3_cpp/cuda/v71/arch/h100/",),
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
        prefixes=("hydra3_cpp/cuda/v71/arch/sm120a_mxfp8/",),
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
                "hydra3_cpp/include/hydra3/v71/arch/h100_phase5.cuh",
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
        prefixes=(),
        exact=frozenset({"hydra3_cpp/include/hydra3/v72/arch/sm120_opt.hpp"}),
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
        prefixes=(),
        exact=frozenset(
            {
                "hydra3_cpp/include/hydra3/v72/arch/gh200_opt.hpp",
                "hydra3_cpp/include/hydra3/v72/arch/gh200_evt.hpp",
            }
        ),
        inc_pat=re.compile(r"v71/arch/|v72/arch/sm120|sm120_opt|g4_opt"),
        code_pat=re.compile(r"\b(?:BlackwellG4|Rtx5070|sm120|v72_use_sm120_opt)\b", re.ASCII),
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

GLOBAL_RE = re.compile(r"__global__")
LAUNCH_RE = re.compile(r"(?:try_)?launch_[A-Za-z0-9_]+")
IDENT_RE = re.compile(r"[A-Za-z_]\w*", re.ASCII)
WS_RE = re.compile(r"\s*")
PREFIX_RE = re.compile(
    r"(?:->|::|([A-Za-z0-9_]+)(?=\s)|([*&>]))\s*((?:[A-Za-z_]\w*::)*)$", re.ASCII
)
DECL_AFTER_RE = re.compile(
    r"\s*(?:(?:const|noexcept(?:\s*\([^)]*\))?|override|final|\[\[[^\]]*\]\])\s*)*(?:->\s*[^{;]+?)?[;{]"
)
FP8_SPECS = (
    (False, re.compile(r"depth\s*\*\s*[45]\s*\+\s*5")),
    (True, re.compile(r"5U?\s*\*\s*(?:static_cast<[^>]+>\s*\()?(?:cfg\.depth|L)\)?\s*\+\s*5")),
    (True, re.compile(r"9U?\s*\*\s*(?:L|cfg\.depth)\s*\+\s*6")),
)
WORD_CH = frozenset("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_abcdefghijklmnopqrstuvwxyz")
ATTR_MACROS = {
    "__launch_bounds__",
    "__cluster_dims__",
    "__maxnreg__",
    "__attribute__",
    "__declspec",
    "alignas",
}
NON_TYPE_WORDS = {
    "return",
    "if",
    "else",
    "while",
    "for",
    "switch",
    "case",
    "do",
    "try",
    "throw",
    "delete",
    "new",
    "sizeof",
    "alignof",
    "decltype",
    "co_return",
    "co_await",
    "and",
    "or",
    "not",
    "namespace",
    "using",
    "typedef",
}


def _skip_ws(s: str, pos: int) -> int:
    m = WS_RE.match(s, pos)
    return m.end() if m is not None else pos


def match_delim(s: str, i: int, op: str, cl: str, step: int = 1) -> int:
    d = 0
    for j in range(i, len(s) if step > 0 else -1, step):
        if (d := d + (s[j] == op) - (s[j] == cl)) == 0:
            return j + step
    return -1


def count_params(raw: str) -> int:
    s = raw.strip()
    if not s or s == "void":
        return 0
    nest, angle, count, n = 0, 0, 1, len(s)
    for i, c in enumerate(s):
        if c in "({[)}]":
            nest = max(0, nest + (c in "({[") - (c in ")}]"))
        elif not nest and c in "<>,":
            p, q = s[i - 1] if i else "", s[i + 1] if i + 1 < n else ""
            if c == "<":
                if q not in ("<", "=") and p != "<":
                    angle += 1
            elif c == ">":
                if angle > 0 and p != "-":
                    angle -= 1
            elif c == "," and not angle:
                count += 1
    return count


def find_signatures(clean: str) -> list[tuple[str, str, int, int]]:
    out: list[tuple[str, str, int, int]] = []
    n, close = len(clean), {"<": ">", "(": ")", "[": "]"}
    for m in GLOBAL_RE.finditer(clean) if "__global__" in clean else ():
        ms, me = m.start(), m.end()
        if (ms and clean[ms - 1] in WORD_CH) or (me < n and clean[me] in WORD_CH):
            continue
        if clean[clean.rfind("\n", 0, ms) + 1 : ms].lstrip().startswith("#"):
            continue
        i, name = me, ""
        while (i := _skip_ws(clean, i)) < n and clean[i] not in ";{}":
            c = clean[i]
            if c == "[" and clean[i : i + 2] != "[[":
                break
            if c in "<([":
                if c == "(" and name not in ATTR_MACROS:
                    rp = match_delim(clean, i, "(", ")")
                    if rp > 0:
                        out.append(
                            (
                                "__global__",
                                name or "<anon>",
                                clean.count("\n", 0, ms) + 1,
                                count_params(clean[i + 1 : rp - 1]),
                            )
                        )
                    break
                name, i = ("" if c == "(" else name), match_delim(clean, i, c, close[c])
                if i < 0:
                    break
            elif tok := IDENT_RE.match(clean, i):
                name, i = tok.group(0), tok.end()
            else:
                i += 1
    for m in LAUNCH_RE.finditer(clean) if "launch_" in clean else ():
        ms, me = m.start(), m.end()
        if ms and clean[ms - 1] in WORD_CH:
            continue
        pm = PREFIX_RE.search(clean, max(0, ms - 64), ms)
        if not pm or not (pm.group(1) or pm.group(2)) or pm.group(1) in NON_TYPE_WORDS:
            continue
        if pm.group(2) == ">":
            k = match_delim(clean, pm.end(2) - 1, ">", "<", -1)
            if k < 0 or not re.search(r"\w\s*$", clean[max(0, k - 63) : k + 1]):
                continue
        qs = ms - len(pm.group(3))
        if clean[clean.rfind("\n", 0, qs) + 1 : qs].lstrip().startswith("#"):
            continue
        i = _skip_ws(clean, me)
        if i < n and clean[i] == "<":
            if (i := match_delim(clean, i, "<", ">")) < 0:
                continue
            i = _skip_ws(clean, i)
        if i < n and clean[i] == "(":
            rp = match_delim(clean, i, "(", ")")
            if rp > 0 and DECL_AFTER_RE.match(clean, rp):
                out.append(
                    (
                        "launch",
                        m.group(0),
                        clean.count("\n", 0, qs) + 1,
                        count_params(clean[i + 1 : rp - 1]),
                    )
                )
    return out


def strip_comments(raw: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        s = m.group(0)
        return (" " + "\n" * s.count("\n") + " ") if s.startswith(("//", "/*")) else s

    return COMMENT_STR_RE.sub(_repl, raw)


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


def bad_lines(path: Path, raw: str, pat: re.Pattern[str], msg: str) -> list[str]:
    hits = (
        [f"{path}:{n}:{ln}" for n, ln in enumerate(raw.split("\n"), 1) if pat.search(ln)]
        if pat.search(raw)
        else []
    )
    return [*hits, f"FAIL: {msg}"] if hits else []


def _collect_cpp_files(root_dir: Path) -> list[Path]:
    if not root_dir.exists():
        return []
    out: list[Path] = []
    for p in root_dir.rglob("*"):
        rel_parts = p.relative_to(root_dir).parts
        if any(part.startswith("build") or part == "__pycache__" for part in rel_parts):
            continue
        if not p.is_symlink() and p.is_file() and p.suffix in CPP_SUFFIXES:
            out.append(p)
    return sorted(out)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    skip_banners = False
    pos_args: list[str] = []
    for arg in args:
        if arg == "--skip-banners":
            skip_banners = True
        else:
            pos_args.append(arg)

    sdir = Path(__file__).resolve().parent
    root = Path(pos_args[0]).resolve() if pos_args else sdir.parent
    target_dir = root / "hydra3_cpp"
    legacy_p = sdir / "hygiene_legacy_files.txt"
    exempt_p = sdir / "hygiene_legacy_arg_exempt.txt"
    for p in (target_dir, legacy_p, exempt_p):
        if not p.exists():
            sys.exit(f"ERROR: not found: {p}")

    env = os.environ.get
    max_lines = int(env("HYDRA3_MAX_FILE_LINES") or 900)
    new_max = int(env("HYDRA3_NEW_FILE_MAX_LINES") or 600)
    max_params = int(env("HYDRA3_MAX_KERNEL_PARAMS") or 10)
    cf = shutil.which(env("CLANG_FORMAT") or "clang-format")
    if cf is None:
        sys.exit("ERROR: clang-format missing")

    files = _collect_cpp_files(target_dir)
    if not files:
        sys.exit(f"ERROR: no source files found under {target_dir}")

    mahcu_files = _collect_cpp_files(root / "mahcu")
    tpu_cpp_files = _collect_cpp_files(root / "hydra3_tpu" / "cpp")
    format_files = sorted({*files, *mahcu_files, *tpu_cpp_files})

    n_workers = min(len(format_files), os.cpu_count() or 8)
    chunks: list[list[str]] = [[] for _ in range(n_workers)]
    loads = [0] * n_workers
    for sz, pstr in sorted(((p.stat().st_size, str(p)) for p in format_files), reverse=True):
        idx = loads.index(min(loads))
        chunks[idx].append(pstr)
        loads[idx] += sz

    legacy, exempt = (
        {s for ln in p.read_text("utf-8").splitlines() if (s := ln.split("#", 1)[0].strip())}
        for p in (legacy_p, exempt_p)
    )
    exempt = exempt | LEGACY_MAHCU_PARAM_EXEMPT
    fails: list[str] = []
    warns: list[str] = []
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        cf_futs = [
            pool.submit(
                subprocess.run,
                [cf, "--dry-run", "--Werror", *sorted(c)],
                capture_output=True,
                check=False,
            )
            for c in chunks
            if c
        ]
        for path in format_files:
            rel = path.relative_to(root).as_posix()
            is_hydra3_cpp = rel.startswith("hydra3_cpp/")
            raw_bytes = path.read_bytes()
            if is_hydra3_cpp:
                lines = raw_bytes.count(b"\n")
                if lines > max_lines:
                    warns.append(
                        f"NOTE: file >{max_lines} lines (recommended cap): {rel} ({lines} lines)"
                    )
                elif lines > new_max and rel not in legacy:
                    warns.append(
                        f"NOTE: non-legacy >{new_max} lines (recommended cap): {rel} ({lines} lines)"
                    )
            raw = raw_bytes.decode("utf-8", errors="replace")
            no_comments = strip_comments(raw)
            if "pragma" in no_comments:
                fails += bad_lines(path, no_comments, PRAGMA_RE, f"unapproved pragma in {rel}")
            if (
                rel.startswith(("hydra3_cpp/cuda/", "hydra3_cpp/include/", "mahcu/"))
                and "tcgen05" in no_comments
            ):
                fails += bad_lines(path, no_comments, TCGEN05_RE, f"forbidden tcgen05 in {rel}")
            clean = COMMENT_STR_RE.sub(lambda m: " " + "\n" * m.group(0).count("\n") + " ", raw)
            if path.suffix in {".cu", ".cuh"} and rel not in exempt:
                fails += [
                    f"FAIL: {rel}:{ln}: {k} {nm} has {cnt} params (>{max_params})"
                    for k, nm, ln, cnt in find_signatures(clean)
                    if cnt > max_params
                ]
            if rel != "hydra3_cpp/include/hydra3/slot_layout.hpp":
                fails += [
                    f"FAIL: {rel}:{clean.count('\n', 0, m.start()) + 1}: raw FP8 slot '{m.group(0)}'"
                    for wb, pat in FP8_SPECS
                    for m in pat.finditer(clean)
                    if not (wb and m.start() and clean[m.start() - 1] in WORD_CH)
                ]
            fails += check_gpu_isolation(rel, no_comments, clean)
        cf_res = [f.result() for f in cf_futs]

    for r in cf_res:
        sys.stdout.buffer.write(r.stdout)
        sys.stderr.buffer.write(r.stderr)
    if any(r.returncode for r in cf_res):
        fails.append("FAIL: clang-format drift detected in hydra3_cpp/mahcu/hydra3_tpu/cpp")

    banner_count = 0
    if not skip_banners:
        banner_count, banner_fails = scan_banners(root)
        fails.extend(banner_fails)

    if warns:
        print("\n".join(warns))
    if fails:
        print("\n".join(fails), file=sys.stderr)
        return 1
    banner_note = f", {banner_count} banner-checked" if not skip_banners else ""
    print(
        f"OK: {len(format_files)} C++/CUDA hygiene+format checked "
        f"({len(files)} hydra3_cpp, {len(mahcu_files)} mahcu, {len(tpu_cpp_files)} tpu_cpp)"
        f"{banner_note} passed"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
