"""Scoped CUDA MPS session with clean signal teardown and optimal CUDA cache env defaults."""

from __future__ import annotations

import atexit
import os
import shutil
import signal
import time
from contextlib import contextmanager, suppress
from subprocess import DEVNULL, SubprocessError, run
from tempfile import TemporaryDirectory

# 4 GiB CUDA JIT/finalization cache avoids eviction thrashing (default is 1 GiB).
DEFAULT_CUDA_CACHE_MAXSIZE = "4294967296"


def apply_fast_cuda_env(env: dict[str, str] | os._Environ[str]) -> None:
    """Set lossless CUDA runtime defaults if not already overridden by the caller."""
    env.setdefault("CUDA_MODULE_LOADING", "LAZY")
    env.setdefault("CUDA_CACHE_MAXSIZE", DEFAULT_CUDA_CACHE_MAXSIZE)


@contextmanager
def mps_session():
    pipe_k, log_k = "CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY"
    ctrl, ev, dn = shutil.which("nvidia-cuda-mps-control"), os.environ, DEVNULL
    apply_fast_cuda_env(ev)
    if not ctrl or ev.get("HYDRA3_NO_MPS") == "1" or ev.get(pipe_k):
        yield
        return
    os.makedirs(base := ev.get("TMPDIR") or os.path.expanduser("~/tmp"), exist_ok=True)
    with TemporaryDirectory(prefix="hydra3-mps-", dir=base, ignore_cleanup_errors=True) as root:
        mps = {pipe_k: f"{root}/pipe", log_k: f"{root}/log"}
        list(map(os.mkdir, mps.values()))
        ok, old_log = False, ({log_k: ev[log_k]} if log_k in ev else {})
        with suppress(OSError):
            ok = (
                run([ctrl, "-d"], check=False, env={**ev, **mps}, stdout=dn, stderr=dn).returncode
                == 0
            )
        if ok:
            end = time.monotonic() + 0.3
            while not os.listdir(mps[pipe_k]) and time.monotonic() < end:
                time.sleep(0.01)
            ev.update(mps)

        stopped = False

        def _stop_mps() -> None:
            nonlocal stopped
            if stopped or not ok:
                return
            stopped = True
            with suppress(OSError, SubprocessError):
                run(
                    [ctrl],
                    check=False,
                    env={**ev, **mps},
                    input=b"quit\n",
                    stdout=dn,
                    stderr=dn,
                    timeout=5,
                )

        atexit.register(_stop_mps)
        prev_sigterm = signal.getsignal(signal.SIGTERM)

        def _on_sigterm(signum: int, _frame: object) -> None:
            _stop_mps()
            raise SystemExit(128 + signum)

        with suppress(ValueError, OSError):
            signal.signal(signal.SIGTERM, _on_sigterm)

        try:
            yield
        finally:
            with suppress(ValueError, OSError):
                signal.signal(signal.SIGTERM, prev_sigterm)
            atexit.unregister(_stop_mps)
            _stop_mps()
            if ok:
                list(map(ev.pop, mps, (None, None)))
                ev.update(old_log)
