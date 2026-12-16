#!/usr/bin/env python3
"""Content-hash cached parallel clang-tidy runner."""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from functools import cache
from hashlib import file_digest, sha256
from pathlib import Path

ERROR_RE = re.compile(r"(?m)^(?:error:|[^:\n]+:\d+:\d+:\s*error:)")
TWO_KEEP = frozenset(
    {
        "-I",
        "-isystem",
        "-iquote",
        "-D",
        "-U",
        "-include",
        "--sysroot",
        "-target",
        "-x",
        "-imacros",
        "-idirafter",
        "-isysroot",
    }
)
TWO_DROP = frozenset(
    {"-o", "-MF", "-MT", "-MQ", "-Xclang", "-Xpreprocessor", "-Xassembler", "-Xlinker"}
)
ONE_PRE = (
    "-I",
    "-isystem",
    "-iquote",
    "-D",
    "-U",
    "-std=",
    "-include",
    "--sysroot=",
    "-target=",
    "--target=",
    "-march=",
    "-mcpu=",
    "-stdlib=",
    "-x",
    "-imacros",
    "-idirafter",
    "-isysroot",
)
ONE_EXACT = frozenset({"-nostdinc", "-nostdinc++", "-nostdlibinc", "-pthread"})
_CACHE_ERRORS = (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError)


@cache
def file_stat(path: str) -> os.stat_result | None:
    with suppress(OSError):
        return os.stat(path)


@cache
def file_hash(path: str) -> tuple[int, int, str] | None:
    with suppress(OSError), open(path, "rb") as f:
        st = os.fstat(f.fileno())
        return st.st_size, st.st_mtime_ns, file_digest(f, "sha256").hexdigest()


def write_json_atomic(path: str, payload: dict) -> None:
    os.makedirs(parent := os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=parent, prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
        os.replace(tmp, path)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp)
        raise


def skip_ccache_prefix(toks: list[str]) -> list[str]:
    i = 0
    while i < len(toks) - 1 and (
        os.path.basename(toks[i]) in ("env", "ccache", "sccache", "ccache-wrapper.sh")
        or "=" in toks[i]
        or (i > 0 and toks[i].startswith("-"))
    ):
        i += 1
    return toks[i:]


def dep_scan_cmd(cmd: str | list[str], tidy_file: str) -> list[str]:
    toks = skip_ccache_prefix(list(map(str, cmd)) if isinstance(cmd, list) else shlex.split(cmd))
    out, it = [toks[0]], iter(toks[1:])
    for t in it:
        if t in TWO_KEEP and (nxt := next(it, None)) is not None:
            out.extend((t, nxt))
        elif t in TWO_DROP:
            next(it, None)
        elif t in ONE_EXACT or t.startswith(ONE_PRE):
            out.append(t)
    return [*out, "-M", "-MT", "dep", "-MF", "-", tidy_file]


def is_cache_hit(tu: tuple, key: tuple[str, str]) -> bool:
    abs_f, _, _, _, _, cmd_h, cache_p, _, _ = tu
    try:
        data = json.loads(Path(cache_p).read_text("utf-8"))
        if data["meta"] != [2, abs_f, *key, cmd_h] or not data["deps"]:
            return False
        out, dirty = [], False
        for p, sz, mt, sha in data["deps"]:
            if (st := file_stat(p)) is None or st.st_size != sz:
                return False
            if st.st_mtime_ns != mt:
                if not (h := file_hash(p)) or h[2] != sha:
                    return False
                sz, mt, dirty = h[0], h[1], True
            out.append([p, sz, mt, sha])
    except _CACHE_ERRORS:
        return False
    if dirty:
        with suppress(OSError):
            write_json_atomic(cache_p, {"meta": data["meta"], "deps": out})
    return True


def run_tu(tu: tuple, tidy: str, cfg: str, bdir: str, key: tuple[str, str], cache: bool) -> tuple:
    abs_f, tidy_f, d, raw_entry, cmd, cmd_h, cache_p, _, multi_cfg = tu
    if multi_cfg:
        # When a source file appears under multiple distinct compile commands (e.g. different -D),
        # isolate a single-entry compile_commands.json so clang-tidy checks this exact config.
        with tempfile.TemporaryDirectory(prefix="tidy_cc_") as tmp_bdir:
            Path(tmp_bdir, "compile_commands.json").write_text(
                json.dumps([raw_entry]), encoding="utf-8"
            )
            p = subprocess.run(
                [tidy, f"--config-file={cfg}", "-p", tmp_bdir, "--quiet", tidy_f],
                check=False,
                capture_output=True,
                text=True,
            )
    else:
        p = subprocess.run(
            [tidy, f"--config-file={cfg}", "-p", bdir, "--quiet", tidy_f],
            check=False,
            capture_output=True,
            text=True,
        )
    out = "\n".join(filter(None, (p.stdout, p.stderr))).strip()
    if p.returncode != 0 or ERROR_RE.search(out):
        return abs_f, False, p.returncode or 1, out, ""
    warn = ""
    if cache:
        try:
            dp = subprocess.run(
                dep_scan_cmd(cmd, tidy_f), check=True, cwd=d, capture_output=True, text=True
            )
            body = dp.stdout.split(":", 1)[1].replace("\\\r\n", " ").replace("\\\n", " ")
            toks = (
                re.sub(r"\\([ \t#:\\])", r"\1", t).replace("$$", "$")
                for t in re.findall(r"(?:\\.|[^\s\\])+", body)
            )
            paths = sorted({abs_f, *(os.path.realpath(os.path.join(d, t)) for t in toks)})
            deps = [[fp, *h] for fp in paths if (h := file_hash(fp))]
            if len(deps) != len(paths):
                raise RuntimeError("missing dep during hash")
            write_json_atomic(cache_p, {"meta": [2, abs_f, *key, cmd_h], "deps": deps})
        except (OSError, RuntimeError, ValueError, IndexError, subprocess.SubprocessError) as exc:
            warn = f"WARNING: cache write skipped for {abs_f} ({exc})"
    return abs_f, True, 0, out, warn


def main() -> int:
    ap = argparse.ArgumentParser()
    for fl in ("--clang-tidy", "--config-file", "--build-dir", "--cache-dir"):
        ap.add_argument(fl, required=True)
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("file_regex")
    a = ap.parse_args()
    bdir, cfg, cdir = map(os.path.abspath, (a.build_dir, a.config_file, a.cache_dir))
    ver = subprocess.run(
        [a.clang_tidy, "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    seen: set[tuple[str, str]] = set()
    raw_units: list[tuple[str, str, str, dict, str | list[str], str, str, int]] = []
    file_counts: dict[str, int] = {}
    pat = re.compile(a.file_regex)
    key = (sha256(Path(cfg).read_bytes()).hexdigest(), ver)
    for e in json.loads(Path(bdir, "compile_commands.json").read_text("utf-8")):
        raw, d = e.get("file", ""), e.get("directory", "")
        tidy_f = os.path.normpath(os.path.join(d, raw))
        abs_f = os.path.realpath(tidy_f)
        if not (pat.search(raw) or pat.search(abs_f)):
            continue
        cmd = e.get("command") or e.get("arguments")
        cmd_h = sha256(json.dumps([d, cmd], separators=(",", ":")).encode()).hexdigest()
        dedup_k = (abs_f, cmd_h)
        if dedup_k in seen:
            continue
        seen.add(dedup_k)
        file_counts[abs_f] = file_counts.get(abs_f, 0) + 1
        cache_p = os.path.join(cdir, f"{sha256(abs_f.encode()).hexdigest()[:32]}_{cmd_h[:12]}.json")
        raw_units.append(
            (
                abs_f,
                tidy_f,
                d,
                e,
                cmd,
                cmd_h,
                cache_p,
                st.st_size if (st := file_stat(abs_f)) else 0,
            )
        )
    units = [(*u, file_counts[u[0]] > 1) for u in raw_units]
    if not units:
        sys.exit(f"ERROR: 0 files matched '{a.file_regex}'")
    use_cache = not (
        a.no_cache
        or os.environ.get("HYDRA3_CLANG_TIDY_NO_CACHE", "").lower() in ("1", "true", "yes")
    )
    misses = sorted(
        (u for u in units if not (use_cache and is_cache_hit(u, key))), key=lambda u: (-u[7], u[0])
    )
    if misses:
        with ThreadPoolExecutor(max_workers=min(max(1, a.jobs), len(misses))) as pool:
            res = sorted(
                pool.map(lambda u: run_tu(u, a.clang_tidy, cfg, bdir, key, use_cache), misses)
            )
        for path, ok, rc, out, warn in res:
            if warn:
                print(warn, file=sys.stderr)
            if not ok:
                print(
                    f"FAIL: clang-tidy failed for {path} (exit {rc})\n{out}".rstrip(),
                    file=sys.stderr,
                )
            elif out:
                print(f"--- clang-tidy output for {path} ---\n{out}")
        if any(not r[1] for r in res):
            return 1
    print(
        f"OK: hydra3_clang_tidy passed ({len(units)} files: {len(units) - len(misses)} cached, {len(misses)} checked)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
