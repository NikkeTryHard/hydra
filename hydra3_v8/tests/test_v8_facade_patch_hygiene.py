"""Regression tests for `hydra3_v8` `types.ModuleType` facade patch hygiene."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]

_FACADE_CASES: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "hydra3_v8.balanced_compress",
        "randomized_moment_compress_1d",
        (
            "hydra3_v8.compress",
            "hydra3_v8.compress.box_split_same_r",
            "hydra3_v8.compress.moment_compress",
        ),
        (),
    ),
    (
        "hydra3_v8.blind_fork_eval",
        "_make_engine",
        (
            "hydra3_v8.blind_fork",
            "hydra3_v8.blind_fork.collect",
            "hydra3_v8.blind_fork.eval_config",
        ),
        ("hydra3_v8.blind_fork",),
    ),
    (
        "hydra3_v8.search_v8_tpu",
        "V8SearchEngine",
        (
            "hydra3_v8.search",
            "hydra3_v8.search.engine",
            "hydra3_v8.search.evaluate",
        ),
        ("hydra3_v8.search",),
    ),
    (
        "hydra3_v8.blind_fork",
        "_make_engine",
        (
            "hydra3_v8.blind_fork.collect",
            "hydra3_v8.blind_fork.eval_config",
        ),
        (),
    ),
    (
        "hydra3_v8.runtime",
        "parse_dep_phys_gamma",
        (
            "hydra3_v8.runtime.common",
            "hydra3_v8.runtime.orchestration",
        ),
        (),
    ),
    (
        "hydra3_v8.search",
        "V8SearchEngine",
        (
            "hydra3_v8.search.engine",
            "hydra3_v8.search.evaluate",
        ),
        (),
    ),
    (
        "hydra3_v8.oorasu",
        "compute_interaction_matrix",
        (
            "hydra3_v8.oorasu.payoff",
            "hydra3_v8.oorasu.qre_solver",
        ),
        (),
    ),
    (
        "hydra3_v8.probe_lpl",
        "_import_mext",
        (
            "hydra3_v8.probe_lpl.core",
            "hydra3_v8.probe_lpl.coverage",
            "hydra3_v8.probe_lpl.cli",
        ),
        (),
    ),
    (
        "hydra3_v8.qre_oorasu",
        "compute_interaction_matrix",
        (
            "hydra3_v8.oorasu",
            "hydra3_v8.oorasu.payoff",
            "hydra3_v8.oorasu.qre_solver",
        ),
        ("hydra3_v8.oorasu",),
    ),
    (
        "hydra3_v8.probe_joint_dfa_lpl",
        "_import_mext",
        (
            "hydra3_v8.probe_lpl",
            "hydra3_v8.probe_lpl.core",
            "hydra3_v8.probe_lpl.coverage",
            "hydra3_v8.probe_lpl.cli",
        ),
        ("hydra3_v8.probe_lpl",),
    ),
)

_COLD_SUBPROCESS_SCRIPT = r"""
import importlib
import json
import sys
from unittest.mock import patch

facade_path, attr, backing_paths, extra_facades = json.loads(sys.argv[1])

for b in backing_paths:
    assert b not in sys.modules, f"Backing {b} was already pre-imported before cold import"

facade = importlib.import_module(facade_path)
backings = [sys.modules[b] for b in backing_paths]
orig_facade = getattr(facade, attr)
orig_backings = {b: getattr(sys.modules[b], attr) for b in backing_paths}

sentinel = object()
with patch.object(facade, attr, sentinel):
    assert getattr(facade, attr) is sentinel
    for b in backing_paths:
        assert getattr(sys.modules[b], attr) is sentinel, f"Patch did not propagate to {b}"

assert getattr(facade, attr) is orig_facade
for b in backing_paths:
    assert getattr(sys.modules[b], attr) is orig_backings[b], f"Leak remained in {b}"

assert facade.__dict__.get("_orig_sub_attrs", {}) == {}
for ef in extra_facades:
    assert sys.modules[ef].__dict__.get("_orig_sub_attrs", {}) == {}

# Two-phase cold-reimport check: pop leaf backing submodule so Phase 1 must import
# it BEFORE any setattr mutates sibling submodules.
leaf = backing_paths[-1]
sys.modules.pop(leaf, None)
assert leaf not in sys.modules

sentinel2 = object()
with patch.object(facade, attr, sentinel2):
    assert leaf in sys.modules, f"Phase 1 did not import {leaf}"
    assert getattr(sys.modules[leaf], attr) is sentinel2
    for b in backing_paths:
        assert getattr(sys.modules[b], attr) is sentinel2

assert getattr(facade, attr) is orig_facade
for b in backing_paths:
    cur = getattr(sys.modules[b], attr)
    assert cur is not sentinel2, f"Leaked sentinel2 in {b}"
    if b != leaf:
        assert cur is orig_backings[b]

assert facade.__dict__.get("_orig_sub_attrs", {}) == {}
for ef in extra_facades:
    assert sys.modules[ef].__dict__.get("_orig_sub_attrs", {}) == {}
"""


def _assert_orig_maps_empty(facade_path: str, extra_facades: tuple[str, ...]) -> None:
    facade = sys.modules[facade_path]
    assert facade.__dict__.get("_orig_sub_attrs", {}) == {}
    for ef in extra_facades:
        assert sys.modules[ef].__dict__.get("_orig_sub_attrs", {}) == {}


@pytest.mark.parametrize(
    ("facade_path", "attr", "backing_paths", "extra_facades"),
    _FACADE_CASES,
    ids=[case[0].removeprefix("hydra3_v8.") for case in _FACADE_CASES],
)
def test_cold_import_subprocess_patch_propagates_and_restores_cleanly(
    facade_path: str,
    attr: str,
    backing_paths: tuple[str, ...],
    extra_facades: tuple[str, ...],
) -> None:
    """Cold subprocess with zero pre-imported backings propagates and restores with zero leaks."""
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["CUDA_VISIBLE_DEVICES"] = ""
    py_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{_REPO_ROOT}{os.pathsep}{py_path}" if py_path else str(_REPO_ROOT)
    payload = json.dumps([facade_path, attr, list(backing_paths), list(extra_facades)])
    proc = subprocess.run(
        [sys.executable, "-B", "-c", _COLD_SUBPROCESS_SCRIPT, payload],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, (
        f"Cold subprocess failed for {facade_path}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


@pytest.mark.parametrize(
    ("facade_path", "attr", "backing_paths", "extra_facades"),
    _FACADE_CASES,
    ids=[case[0].removeprefix("hydra3_v8.") for case in _FACADE_CASES],
)
def test_cached_nested_and_sequential_patches_leave_orig_map_empty(
    facade_path: str,
    attr: str,
    backing_paths: tuple[str, ...],
    extra_facades: tuple[str, ...],
) -> None:
    """Cached (`is_local=True`), nested (`outer -> inner -> outer -> orig`), and sequential patches."""
    facade = importlib.import_module(facade_path)
    backings = tuple(importlib.import_module(p) for p in backing_paths)
    assert attr in facade.__dict__
    orig_facade = facade.__dict__[attr]
    orig_backings = {sub: sub.__dict__[attr] for sub in backings}

    outer = object()
    inner = object()
    with patch.object(facade, attr, outer):
        assert getattr(facade, attr) is outer
        for sub in backings:
            assert getattr(sub, attr) is outer
        with patch.object(facade, attr, inner):
            assert getattr(facade, attr) is inner
            for sub in backings:
                assert getattr(sub, attr) is inner
        assert getattr(facade, attr) is outer
        for sub in backings:
            assert getattr(sub, attr) is outer

    assert getattr(facade, attr) is orig_facade
    for sub in backings:
        assert getattr(sub, attr) is orig_backings[sub]
    _assert_orig_maps_empty(facade_path, extra_facades)

    for _ in range(3):
        seq = object()
        with patch.object(facade, attr, seq):
            assert getattr(facade, attr) is seq
            for sub in backings:
                assert getattr(sub, attr) is seq
        assert getattr(facade, attr) is orig_facade
        for sub in backings:
            assert getattr(sub, attr) is orig_backings[sub]
        _assert_orig_maps_empty(facade_path, extra_facades)


@pytest.mark.parametrize(
    ("facade_path", "attr", "backing_paths", "extra_facades"),
    (
        (
            "hydra3_v8.balanced_compress",
            "_pivotal_sample_1d",
            ("hydra3_v8.compress", "hydra3_v8.compress.tableau_1d"),
            (),
        ),
        (
            "hydra3_v8.blind_fork_eval",
            "_make_engine",
            (
                "hydra3_v8.blind_fork",
                "hydra3_v8.blind_fork.collect",
                "hydra3_v8.blind_fork.eval_config",
            ),
            ("hydra3_v8.blind_fork",),
        ),
        (
            "hydra3_v8.search_v8_tpu",
            "V8SearchEngine",
            ("hydra3_v8.search", "hydra3_v8.search.engine", "hydra3_v8.search.evaluate"),
            ("hydra3_v8.search",),
        ),
    ),
    ids=("balanced_compress", "blind_fork_eval", "search_v8_tpu"),
)
def test_uncached_getattr_patch_restores_via_delattr_without_shadowing(
    facade_path: str,
    attr: str,
    backing_paths: tuple[str, ...],
    extra_facades: tuple[str, ...],
) -> None:
    """Uncached (`is_local=False`) facade patches restore cleanly via `__delattr__`."""
    facade = importlib.import_module(facade_path)
    backings = tuple(importlib.import_module(p) for p in backing_paths)
    had_local = attr in facade.__dict__
    saved_local = facade.__dict__.pop(attr, None)
    try:
        orig = getattr(facade, attr)
        orig_backings = {sub: sub.__dict__[attr] for sub in backings}
        assert attr not in facade.__dict__

        sentinel = object()
        with patch.object(facade, attr, sentinel):
            assert getattr(facade, attr) is sentinel
            for sub in backings:
                assert getattr(sub, attr) is sentinel

        assert attr not in facade.__dict__
        assert getattr(facade, attr) is orig
        for sub in backings:
            assert getattr(sub, attr) is orig_backings[sub]
        _assert_orig_maps_empty(facade_path, extra_facades)
    finally:
        if had_local:
            facade.__dict__[attr] = saved_local


@pytest.mark.parametrize(
    ("facade_path", "_attr", "backing_paths", "extra_facades"),
    _FACADE_CASES,
    ids=[case[0].removeprefix("hydra3_v8.") for case in _FACADE_CASES],
)
def test_dunder_doc_setattr_does_not_mutate_backing_submodules(
    facade_path: str,
    _attr: str,
    backing_paths: tuple[str, ...],
    extra_facades: tuple[str, ...],
) -> None:
    """Setting `__doc__` on a facade stays local and never mutates backing submodules."""
    facade = importlib.import_module(facade_path)
    backings = tuple(importlib.import_module(p) for p in backing_paths)
    orig_doc = facade.__doc__
    orig_sub_docs = {sub: sub.__doc__ for sub in backings}
    try:
        facade.__doc__ = f"facade-only-sentinel-doc:{facade_path}"
        assert facade.__doc__ == f"facade-only-sentinel-doc:{facade_path}"
        for sub in backings:
            assert sub.__doc__ == orig_sub_docs[sub]
        _assert_orig_maps_empty(facade_path, extra_facades)
    finally:
        facade.__doc__ = orig_doc
    assert facade.__doc__ == orig_doc


@pytest.mark.parametrize(
    ("facade_path", "_attr", "backing_paths", "extra_facades"),
    _FACADE_CASES,
    ids=[case[0].removeprefix("hydra3_v8.") for case in _FACADE_CASES],
)
def test_delattr_nonexistent_raises_attribute_error_and_create_cleans_up(
    facade_path: str,
    _attr: str,
    backing_paths: tuple[str, ...],
    extra_facades: tuple[str, ...],
) -> None:
    """Deleting a nonexistent attribute raises `AttributeError`; `create=True` leaves zero residue."""
    facade = importlib.import_module(facade_path)
    backings = tuple(importlib.import_module(p) for p in backing_paths)
    missing = "_definitely_not_a_real_v8_facade_attr_xyz"
    with pytest.raises(AttributeError):
        delattr(facade, missing)

    sentinel = object()
    with patch.object(facade, missing, sentinel, create=True):
        assert getattr(facade, missing) is sentinel
    assert missing not in facade.__dict__
    for sub in backings:
        assert missing not in sub.__dict__
    _assert_orig_maps_empty(facade_path, extra_facades)


def test_live_tried_import_flags_restore_cleanly_after_in_block_mutation() -> None:
    """Patching `_CPP_RC_TRIED_IMPORT` and `_CPP_BEP_TRIED_IMPORT` restores cleanly even if mutated."""
    bc = importlib.import_module("hydra3_v8.balanced_compress")
    tableau = importlib.import_module("hydra3_v8.compress.tableau_1d")
    rt = importlib.import_module("hydra3_v8.runtime")
    ep_hook = importlib.import_module("hydra3_v8.runtime.ep_hook")

    orig_rc = tableau._CPP_RC_TRIED_IMPORT
    with patch.object(bc, "_CPP_RC_TRIED_IMPORT", False):
        assert bc._CPP_RC_TRIED_IMPORT is False
        tableau._CPP_RC_TRIED_IMPORT = True
        assert bc._CPP_RC_TRIED_IMPORT is True
    assert tableau._CPP_RC_TRIED_IMPORT is orig_rc
    assert bc.__dict__.get("_orig_sub_attrs", {}) == {}

    orig_bep = ep_hook._CPP_BEP_TRIED_IMPORT
    with patch.object(rt, "_CPP_BEP_TRIED_IMPORT", False):
        assert rt._CPP_BEP_TRIED_IMPORT is False
        ep_hook._CPP_BEP_TRIED_IMPORT = True
        assert rt._CPP_BEP_TRIED_IMPORT is True
    assert ep_hook._CPP_BEP_TRIED_IMPORT is orig_bep
    assert rt.__dict__.get("_orig_sub_attrs", {}) == {}
