#!/usr/bin/env python3
"""Enforce STACK: 0 on hot CUDA kernels via cuobjdump."""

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
RES_RE = re.compile(r"\b(REG|STACK|SHARED):(\d+)")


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

    records: dict[str, list[tuple[str, str, str, str]]] = {}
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
                rec = (pending, v.get("REG", "?"), v.get("STACK", ""), v.get("SHARED", "?"))
                records.setdefault(arch, []).append(rec)
                code_arches[arch], pending = None, ""
                seen.add(arch)
        if (rc := proc.wait()) != 0:
            return rc

    fails = [f"FAIL: forbidden arch '{a}' in {target}" for a in forbid if a in seen]
    fails += [f"FAIL: required arch '{a}' missing in {target}" for a in req if a not in code_arches]
    check_archs = req or list(code_arches)
    matched = False
    for raw_pat in patterns:
        if arch_match := ARCH_PAT_RE.match(raw_pat):
            a, pat = arch_match.group(1), arch_match.group(2)
            if a not in code_arches:
                print(f"SKIP [{a}]: arch not built in {target} for '{pat}'")
                continue
            pairs = [(a, pat)]
        else:
            pairs = [(a, raw_pat) for a in check_archs]
        for a, pat in pairs:
            hits = [r for r in records.get(a, ()) if pat in r[0]]
            if not hits:
                fails.append(f"FAIL [{a}]: pattern '{pat}' not found in {target}")
            for fn, reg, stack, smem in hits:
                matched = True
                if not stack:
                    fails.append(f"FAIL [{a}]: unparseable STACK for {fn}")
                elif int(stack) != 0:
                    fails.append(f"FAIL [{a}]: SPILL {fn} REG:{reg} STACK:{stack} SHARED:{smem}")
                else:
                    print(f"OK [{a}]: {fn} -> REG:{reg} STACK:0 SHARED:{smem}")

    if fails or not matched:
        print("\n".join(fails or [f"FAIL: no kernels matched in {target}"]), file=sys.stderr)
        return 1
    print(f"OK: {len(patterns)} patterns passed STACK: 0 in {target} ({' '.join(check_archs)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
