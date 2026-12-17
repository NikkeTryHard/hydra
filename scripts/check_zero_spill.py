#!/usr/bin/env python3
"""Enforce STACK: 0 and LOCAL: 0 on hot CUDA kernels via cuobjdump."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys

DEFAULT_PATTERNS = [
    "self_play_hot_kernel",
    "observe_warp_kernel",
    "packet_warp_kernel",
    "lookahead_kernel",
    "fast_yaku_discard_kernel",
    "fast_init_reset_kernel",
    "fast_round_reset_kernel",
]
ARCH_RE = re.compile(r"arch\s*=\s*([^,\s]+)")
ARCH_PAT_RE = re.compile(r"^(sm_\d+[a-z]?):(.+)$")
FUNC_RE = re.compile(r"Function\s+(.+):\s*$")
RES_RE = re.compile(r"\b(REG|STACK|SHARED|LOCAL):(\d+)")
TAIL_IDENT_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)$")


def _demangle_symbols(raw_syms: list[str]) -> dict[str, str]:
    """Batch-demangle C++ kernel symbols (preferring llvm-cxxfilt for deep CUTLASS templates)."""
    uniq = sorted(set(raw_syms))
    if not uniq:
        return {}
    tool = shutil.which("llvm-cxxfilt") or shutil.which("c++filt")
    if not tool:
        return {sym: sym for sym in uniq}
    try:
        proc = subprocess.run(
            [tool],
            input="\n".join(uniq) + "\n",
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
        )
    except OSError:
        return {sym: sym for sym in uniq}
    if proc.returncode != 0:
        return {sym: sym for sym in uniq}
    lines = proc.stdout.splitlines()
    if len(lines) != len(uniq):
        return {sym: sym for sym in uniq}
    return dict(zip(uniq, lines))


def _strip_balanced_suffix(text: str, open_ch: str, close_ch: str) -> str:
    if not text.endswith(close_ch):
        return text
    depth = 0
    for idx in range(len(text) - 1, -1, -1):
        ch = text[idx]
        if ch == close_ch:
            depth += 1
        elif ch == open_ch:
            depth -= 1
            if depth == 0:
                return text[:idx].strip()
    return text


def _extract_itanium_base_and_tokens(raw: str) -> tuple[str, frozenset[str]]:
    """Fallback Itanium length-prefixed identifier extractor when a symbol stays mangled."""
    if not raw.startswith("_Z"):
        return raw, frozenset({raw})
    tokens: list[str] = []
    base = ""
    i = 2
    n = len(raw)
    if i < n and raw[i] == "N":
        i += 1
        while i < n and raw[i] in "rVKRO":
            i += 1
        while i < n and raw[i].isdigit():
            j = i
            while j < n and raw[j].isdigit():
                j += 1
            length = int(raw[i:j])
            end = j + length
            if length <= 0 or end > n:
                break
            tok = raw[j:end]
            tokens.append(tok)
            base = tok
            i = end
    elif i < n and raw[i].isdigit():
        j = i
        while j < n and raw[j].isdigit():
            j += 1
        length = int(raw[i:j])
        end = j + length
        if length > 0 and end <= n:
            base = raw[j:end]
            tokens.append(base)
            i = end
    # Scan remaining template/parameter segments for length-prefixed source-name tokens.
    k = i
    while k < n:
        if raw[k].isdigit() and (k == 0 or not raw[k - 1].isdigit()):
            j = k
            while j < n and raw[j].isdigit():
                j += 1
            length = int(raw[k:j])
            end = j + length
            if (
                length >= 3
                and end <= n
                and (raw[j].isalpha() or raw[j] == "_")
                and not (raw[j] == "_" and k > 0 and raw[k - 1] == "S")
                and all(c.isalnum() or c == "_" for c in raw[j:end])
            ):
                tokens.append(raw[j:end])
        k += 1
    return base or raw, frozenset(tokens)


def _extract_base_name(raw: str, demangled: str) -> tuple[str, frozenset[str] | None]:
    """Return `(base_name, raw_tokens_if_still_mangled)` for exact symbol matching."""
    if demangled == raw and raw.startswith("_Z"):
        return _extract_itanium_base_and_tokens(raw)
    head = _strip_balanced_suffix(demangled.strip(), "(", ")")
    head = _strip_balanced_suffix(head, "<", ">")
    match = TAIL_IDENT_RE.search(head)
    return (match.group(1) if match else head), None


def _matches_pattern(
    pat: str, raw: str, demangled: str, base_name: str, raw_tokens: frozenset[str] | None
) -> bool:
    """Match kernel pattern using boundary-anchored symbol/identifier semantics (no bare substring)."""
    if pat.endswith("*"):
        prefix = pat[:-1]
        if base_name.startswith(prefix) or raw.startswith(prefix):
            return True
        if base_name == "device_kernel":
            if raw_tokens is not None:
                return any(tok.startswith(prefix) for tok in raw_tokens)
            return bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(prefix)}", demangled))
        return False

    if pat in (raw, base_name):
        return True
    # CUTLASS wrapper kernels all share function base name `device_kernel<...>`; allow matching
    # exact identifier tokens (e.g. EVT functor / MMA atom structs) inside the template args.
    if base_name == "device_kernel":
        if raw_tokens is not None:
            return pat in raw_tokens
        return bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(pat)}(?![A-Za-z0-9_])", demangled))
    return False


def main(argv: list[str]) -> int:
    req, forbid, i = [], [], 0
    while i < len(argv) and argv[i].startswith("-"):
        opt, i = argv[i], i + 1
        if opt == "--":
            break
        if opt.startswith("--require-archs="):
            req += [a for a in opt[16:].split(",") if a]
        elif opt.startswith("--forbid-archs="):
            forbid += [a for a in opt[15:].split(",") if a]
        else:
            sys.exit(f"ERROR: unknown option '{opt}'")
    if i >= len(argv):
        sys.exit("usage: check_zero_spill.py [--require-archs=a,b] [--forbid-archs=c,d] <bin> [p]")
    target, patterns = argv[i], argv[i + 1 :] or DEFAULT_PATTERNS

    cuobjdump = (
        shutil.which(os.environ.get("CUOBJDUMP") or "")
        or shutil.which("/opt/cuda/bin/cuobjdump")
        or shutil.which("cuobjdump")
    ) or sys.exit("ERROR: cuobjdump not found")

    records: dict[str, list[tuple[str, str, str, str, str]]] = {}
    seen, code_arches, arch, pending = set(), {}, "unknown", ""
    cmd = [cuobjdump, "--dump-resource-usage", target]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, errors="replace") as proc:
        for line in proc.stdout or ():
            if m := ARCH_RE.search(line):
                arch, pending = m.group(1), ""
                seen.add(arch)
            elif m := FUNC_RE.search(line):
                pending = m.group(1)
            elif pending and "REG:" in line:
                v = dict(RES_RE.findall(line))
                rec = (
                    pending,
                    v.get("REG", "?"),
                    v.get("STACK", ""),
                    v.get("SHARED", "?"),
                    v.get("LOCAL", ""),
                )
                records.setdefault(arch, []).append(rec)
                code_arches[arch], pending = None, ""
                seen.add(arch)
        if (rc := proc.wait()) != 0:
            return rc

    all_raw = [rec[0] for arch_recs in records.values() for rec in arch_recs]
    dem_map = _demangle_symbols(all_raw)
    parsed_records: dict[
        str, list[tuple[str, str, str, frozenset[str] | None, str, str, str, str]]
    ] = {}
    for arch_name, arch_recs in records.items():
        parsed: list[tuple[str, str, str, frozenset[str] | None, str, str, str, str]] = []
        for fn, reg, stack, smem, local in arch_recs:
            dem = dem_map.get(fn, fn)
            base_name, raw_tokens = _extract_base_name(fn, dem)
            parsed.append((fn, dem, base_name, raw_tokens, reg, stack, smem, local))
        parsed_records[arch_name] = parsed

    fails = [f"FAIL: forbidden arch '{a}' in {target}" for a in forbid if a in seen]
    fails += [f"FAIL: required arch '{a}' missing in {target}" for a in req if a not in code_arches]
    check_archs = req or list(code_arches)
    matched = False
    for raw_pat in patterns:
        if arch_match := ARCH_PAT_RE.match(raw_pat):
            a, pat = arch_match.group(1), arch_match.group(2)
            if a not in code_arches:
                fails.append(
                    f"FAIL [{a}]: requested arch '{a}' missing from cuobjdump output in "
                    f"{target} for '{pat}'"
                )
                continue
            pairs = [(a, pat)]
        else:
            pairs = [(a, raw_pat) for a in check_archs]
        for a, pat in pairs:
            hits = [
                r
                for r in parsed_records.get(a, ())
                if _matches_pattern(pat, r[0], r[1], r[2], r[3])
            ]
            if not hits:
                fails.append(f"FAIL [{a}]: pattern '{pat}' not found in {target}")
            for fn, _dem, _base, _toks, reg, stack, smem, local in hits:
                matched = True
                if not stack or not local:
                    fails.append(f"FAIL [{a}]: unparseable STACK/LOCAL for {fn}")
                elif int(stack) != 0 or int(local) != 0:
                    fails.append(
                        f"FAIL [{a}]: SPILL {fn} REG:{reg} STACK:{stack} SHARED:{smem} LOCAL:{local}"
                    )
                else:
                    print(f"OK [{a}]: {fn} -> REG:{reg} STACK:0 SHARED:{smem} LOCAL:0")

    if fails or not matched:
        print("\n".join(fails or [f"FAIL: no kernels matched in {target}"]), file=sys.stderr)
        return 1
    print(
        f"OK: {len(patterns)} patterns passed STACK: 0 LOCAL: 0 in {target} ({' '.join(check_archs)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
