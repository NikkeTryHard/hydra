"""Unit tests for hardware-aware TPU runtime env (v6e 92 MiB / v5e 16 MiB / CPU)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT / "hydra3_tpu"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from hydra3_tpu.runtime_env import (
    DEFAULT_V6E_SCOPED_VMEM_KIB,
    V5E_VMEM_MIB,
    V6E_VMEM_MIB,
    configure_tpu_runtime_env,
    configure_xla_cache_env,
    parse_scoped_vmem_kib,
    resolve_tpu_chip,
    scoped_vmem_kib_for_chip,
)


def _snapshot_env() -> dict[str, str]:
    return dict(os.environ)


def _restore_env(snapshot: dict[str, str]) -> None:
    os.environ.clear()
    os.environ.update(snapshot)


def test_configure_v6e_vs_v5e_vs_explicit() -> None:
    snap = _snapshot_env()
    try:
        for key in (
            "LIBTPU_INIT_ARGS",
            "HYDRA3_TPU_CHIP",
            "JAX_COMPILATION_CACHE_DIR",
            "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS",
            "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES",
            "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES",
            "JAX_COMPILATION_CACHE_MAX_SIZE",
        ):
            os.environ.pop(key, None)

        # v6e (92 MiB VMEM) receives 98304 KiB and is idempotent.
        got = configure_tpu_runtime_env([], chip="v6e")
        assert got == str(DEFAULT_V6E_SCOPED_VMEM_KIB)
        assert "--xla_tpu_scoped_vmem_limit_kib=98304" in os.environ["LIBTPU_INIT_ARGS"]
        got_again = configure_tpu_runtime_env([], chip="v6e")
        assert got_again == got
        assert os.environ["LIBTPU_INIT_ARGS"].count("xla_tpu_scoped_vmem_limit_kib") == 1

        # v5e (16 MiB VMEM) must not receive the v6e 92 MiB flag blindly.
        os.environ.pop("LIBTPU_INIT_ARGS", None)
        assert configure_tpu_runtime_env([], chip="v5e") is None
        assert "LIBTPU_INIT_ARGS" not in os.environ

        # Explicit --scoped-vmem-kib is honored on any chip (both syntaxes).
        assert parse_scoped_vmem_kib(["--scoped-vmem-kib=49152"]) == 49152
        assert parse_scoped_vmem_kib(["--scoped-vmem-kib", "65536"]) == 65536
        got = configure_tpu_runtime_env(["--scoped-vmem-kib=49152"], chip="v5e")
        assert got == "49152"
        assert "--xla_tpu_scoped_vmem_limit_kib=49152" in os.environ["LIBTPU_INIT_ARGS"]

        # Unlabeled hosts default to v6e-compatible value (existing CPU test contract).
        os.environ.pop("LIBTPU_INIT_ARGS", None)
        assert resolve_tpu_chip() == "v6e"
        got = configure_tpu_runtime_env([])
        assert got == str(DEFAULT_V6E_SCOPED_VMEM_KIB)
        os.environ["HYDRA3_TPU_CHIP"] = "v5e"
        os.environ.pop("LIBTPU_INIT_ARGS", None)
        assert configure_tpu_runtime_env([]) is None

        # XLA cache env defaults only apply when JAX_COMPILATION_CACHE_DIR is active.
        configure_xla_cache_env()
        assert "JAX_COMPILATION_CACHE_MAX_SIZE" not in os.environ
        configure_xla_cache_env(default_cache_dir="/tmp/hydra3-xla-cache-test")
        assert os.environ["JAX_COMPILATION_CACHE_DIR"] == "/tmp/hydra3-xla-cache-test"
        assert os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] == "0"
        assert os.environ["JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES"] == "-1"
        assert os.environ["JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES"] == "all"
        assert os.environ["JAX_COMPILATION_CACHE_MAX_SIZE"] == "4294967296"

        assert V6E_VMEM_MIB == 92
        assert V5E_VMEM_MIB == 16
        assert scoped_vmem_kib_for_chip("v6e") == 98304
        assert scoped_vmem_kib_for_chip("v5e") is None
    finally:
        _restore_env(snap)


def test_resolve_tpu_backend_v5e_downgrade_and_force() -> None:
    from hydra3_tpu.config import resolve_tpu_backend

    snap = _snapshot_env()
    try:
        os.environ.pop("HYDRA3_TPU_FORCE_BACKEND", None)
        # v6e (92 MiB) keeps requested tier2.
        assert resolve_tpu_backend("tpu", 6, "tier2") == "tier2"
        # v5e (gen 5, 16 MiB) auto-downgrades to safe XLA.
        assert resolve_tpu_backend("tpu", 5, "tier2") == "xla"
        assert resolve_tpu_backend("tpu", 5, "tier15") == "xla"
        # Explicit override keeps the requested tier for testing/experiments.
        os.environ["HYDRA3_TPU_FORCE_BACKEND"] = "tier2"
        assert resolve_tpu_backend("tpu", 5, "tier2") == "tier2"
        os.environ["HYDRA3_TPU_FORCE_BACKEND"] = "tier15"
        assert resolve_tpu_backend("tpu", 5, "tier2") == "tier15"
        os.environ.pop("HYDRA3_TPU_FORCE_BACKEND", None)
        # CPU platform always resolves XLA.
        assert resolve_tpu_backend("cpu", 0, "tier2") == "xla"
    finally:
        _restore_env(snap)


def test_runtime_env_import_does_not_import_jax() -> None:
    probe = (
        "import sys; import hydra3_tpu.runtime_env as re_mod; "
        "assert 'jax' not in sys.modules, 'runtime_env imported jax before env setup'; "
        "print('ok')"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(_REPO_ROOT / "hydra3_tpu"), str(_REPO_ROOT)])
    res = subprocess.run(
        [sys.executable, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "ok"


if __name__ == "__main__":
    test_configure_v6e_vs_v5e_vs_explicit()
    test_resolve_tpu_backend_v5e_downgrade_and_force()
    test_runtime_env_import_does_not_import_jax()
    print("ALL RUNTIME_ENV TESTS PASSED!")
