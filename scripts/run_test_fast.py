#!/usr/bin/env python3
import argparse
import os
import subprocess

from _mem_guard import ensure_mem_guarded_scope
from _mps import mps_session


def main() -> int:
    ap = argparse.ArgumentParser(description="Run ctest in parallel under CUDA MPS.")
    ap.add_argument("build_dir")
    ap.add_argument("resource_spec_file")
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 8)
    args, extra = ap.parse_known_args()
    ensure_mem_guarded_scope(label="hydra3-test-fast")
    if extra and extra[0] == "--":
        extra = extra[1:]
    cmd = [
        "ctest",
        "--output-on-failure",
        "--progress",
        "-j",
        str(max(1, args.jobs)),
        "--resource-spec-file",
        os.path.abspath(args.resource_spec_file),
        *extra,
    ]
    with mps_session():
        return subprocess.run(cmd, check=False, cwd=args.build_dir).returncode


if __name__ == "__main__":
    raise SystemExit(main())
