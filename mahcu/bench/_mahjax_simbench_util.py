from __future__ import annotations

import hashlib
import pathlib
import subprocess
import traceback


def sha256_file(path: pathlib.Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()
    except OSError:
        return None


def run_quiet(argv: list[str], cwd: pathlib.Path | None = None) -> str | None:
    try:
        completed = subprocess.run(
            argv,
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip()


def failure_result(lanes: int, variant: str, decisions: int, error: BaseException) -> dict:
    message = f"{type(error).__name__}: {error}"
    if len(message) > 4000:
        message = message[:4000] + "..."
    return {
        "lanes": lanes,
        "variant": variant,
        "status": "failed",
        "decisions_per_lane": decisions,
        "total_decisions": lanes * decisions,
        "error": message,
        "traceback_tail": traceback.format_exc().splitlines()[-12:],
    }


def format_table(results: list[dict]) -> str:
    header = (
        f"{'lanes':>6}  {'variant':<8}  {'decisions/s':>13}  "
        f"{'steps/s':>10}  {'hanchan/s':>11}  {'s (median)':>11}  {'dec/hanchan':>11}"
    )
    lines = [header, "-" * len(header)]
    for row in results:
        if row["status"] != "ok":
            lines.append(
                f"{row['lanes']:>6}  {row['variant']:<8}  FAILED: "
                f"{row['error'].splitlines()[0][:100]}"
            )
            continue
        dps = row["decisions_per_s"]
        sps = row["steps_per_s"]
        hps = row["hanchan_per_s"]
        dph = row["decisions_per_hanchan"]
        marker = "*" if row.get("contended") else ""
        lines.append(
            f"{row['lanes']:>6}  {row['variant']:<8}  {dps:>13,.0f}  "
            f"{sps:>10,.1f}  "
            f"{(hps if hps is not None else float('nan')):>11,.2f}  "
            f"{row['elapsed_s_median']:>11,.4f}  "
            f"{(dph if dph is not None else float('nan')):>11,.1f}{marker}"
        )
    if any(row.get("contended") for row in results):
        lines.append("* another GPU compute process appeared during this config; rerun it")
    return "\n".join(lines)
