"""TPU v5e-safe kernel dispatch wrapper (downgrades v6e-only tiers to XLA).

Callers normally resolve the backend through config.tpu_caps.detect_tpu_caps().
This wrapper is the explicit v5e entrypoint for direct callers and honors the
HYDRA3_TPU_FORCE_BACKEND override via config.resolve_tpu_backend.
"""

from __future__ import annotations

from typing import Any

from ....config import KernelBackend, resolve_tpu_backend
from ...common.dispatch import KernelOps
from ...common.dispatch import make_kernel_ops as _make_common_kernel_ops


def make_kernel_ops(
    backend: KernelBackend,
    *,
    interpret: bool = False,
    directed_graph_bias: bool = False,
    generation: int = 5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    eff = resolve_tpu_backend("tpu", generation, backend)
    return _make_common_kernel_ops(
        eff, interpret=interpret, directed_graph_bias=directed_graph_bias
    )


__all__ = ["KernelOps", "make_kernel_ops"]
