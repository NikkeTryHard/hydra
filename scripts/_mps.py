import os
import shutil
import time
from contextlib import contextmanager, suppress
from subprocess import DEVNULL, SubprocessError, run
from tempfile import TemporaryDirectory


@contextmanager
def mps_session():
    pipe_k, log_k = "CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY"
    ctrl, ev, dn = shutil.which("nvidia-cuda-mps-control"), os.environ, DEVNULL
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
        try:
            yield
        finally:
            if ok:
                with suppress(OSError, SubprocessError):
                    run([ctrl], check=False, input=b"quit\n", stdout=dn, stderr=dn, timeout=5)
                list(map(ev.pop, mps, (None, None)))
                ev.update(old_log)
