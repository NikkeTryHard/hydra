"""Regression tests for lazy `types.ModuleType` facade patch hygiene and belief-probe exports."""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import patch

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_ROOT = _REPO_ROOT / "hydra3_tpu"

_FACADE_CASES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "hydra3_tpu.ext.eval_ext_tpu",
        "_OpponentAdapter",
        ("hydra3_tpu.ext.eval_ext", "hydra3_tpu.ext.eval_ext.pool_runner"),
    ),
    (
        "hydra3_tpu.ext.mortal_net",
        "mortal_v4_forward",
        ("hydra3_tpu.ext.mortal", "hydra3_tpu.ext.mortal.infer"),
    ),
    (
        "hydra3_tpu.ext.mortal_b54_vmem",
        "choose_mortal_bt_c",
        (
            "hydra3_tpu.ext.arch.v6e.mortal_vmem",
            "hydra3_tpu.ext.arch.v6e.mortal_vmem.op",
        ),
    ),
    (
        "hydra3_tpu.safetensors_io",
        "expected_param_specs",
        ("hydra3_tpu.safetensors_io.specs", "hydra3_tpu.safetensors_io.io"),
    ),
    (
        "hydra3_tpu.s3_symmetry",
        "GREEN_COL_IDX",
        ("hydra3_tpu.s3_symmetry.tables", "hydra3_tpu.s3_symmetry.ops"),
    ),
    (
        "hydra3_tpu.kernels.ffn_selremat",
        "make_ffn_selremat_op",
        ("hydra3_tpu.kernels.common.ffn_selremat.op",),
    ),
    (
        "hydra3_tpu.kernels.common.ffn_selremat",
        "_ffn_fused_ar_fwd_pallas",
        (
            "hydra3_tpu.kernels.common.ffn_selremat.fwd",
            "hydra3_tpu.kernels.common.ffn_selremat.op",
        ),
    ),
    (
        "hydra3_tpu.search_opd_tpu",
        "_masked_log_softmax_probs",
        (
            "hydra3_tpu.search_opd.primitives",
            "hydra3_tpu.search_opd.target",
            "hydra3_tpu.search_opd.loss",
        ),
    ),
    (
        "hydra3_tpu.kernels.rollout_mega_6l",
        "pack_rollout_weights",
        (
            "hydra3_tpu.kernels.arch.v6e.rollout.mega_pack",
            "hydra3_tpu.kernels.arch.v6e.rollout.mega_op",
        ),
    ),
    (
        "hydra3_tpu.kernels.rollout_mini_noar",
        "estimate_mini_rollout_vmem_mib",
        (
            "hydra3_tpu.kernels.arch.v6e.rollout.mini_vh_epilogue",
            "hydra3_tpu.kernels.arch.v6e.rollout.mini_op",
        ),
    ),
    (
        "hydra3_tpu.kernels.backbone_vert_train",
        "stack_backbone_weights_stage01",
        (
            "hydra3_tpu.kernels.arch.v6e.backbone.vert_common",
            "hydra3_tpu.kernels.arch.v6e.backbone.vert_ops",
        ),
    ),
    (
        "hydra3_tpu.kernels.backbone_mini_noar",
        "make_backbone_mini_noar_op",
        (
            "hydra3_tpu.kernels.arch.v6e.backbone.mini_ops",
            "hydra3_tpu.kernels.arch.v6e.backbone.mini_public",
        ),
    ),
    (
        "hydra3_tpu.kernels.edit_scorer_vmem",
        "edit_scorer_all_k_vmem",
        (
            "hydra3_tpu.kernels.arch.v6e.edit_scorer.ops",
            "hydra3_tpu.kernels.arch.v6e.edit_scorer.ops_chosen",
            "hydra3_tpu.kernels.arch.v6e.edit_scorer.qboost4",
        ),
    ),
    (
        "hydra3_tpu.kernels.edit_scorer_actor1ch_sol_vmem",
        "_edit_scorer_actor1ch_sol_fwd_pallas",
        (
            "hydra3_tpu.kernels.arch.v6e.edit_scorer.sol_1ch_fwd",
            "hydra3_tpu.kernels.arch.v6e.edit_scorer.sol_1ch_op",
        ),
    ),
    (
        "hydra3_tpu.kernels.stem_pack_3g_packed_vmem",
        "estimate_stem_pack_3g_packed_vmem_mib",
        (
            "hydra3_tpu.kernels.arch.v6e.stem_pack.packed_op",
            "hydra3_tpu.kernels.arch.v6e.stem_pack",
        ),
    ),
    (
        "hydra3_tpu.kernels.stem_pack_3g_vmem",
        "stem_pack_3g_vmem",
        ("hydra3_tpu.kernels.legacy.stem_pack_3g_vmem",),
    ),
)

_COLD_IMPORT_CASES: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "hydra3_tpu.kernels.rollout_mega_6l",
        "pack_rollout_weights",
        (
            "hydra3_tpu.kernels.arch.v6e.rollout.mega_pack",
            "hydra3_tpu.kernels.arch.v6e.rollout.mega_op",
        ),
        (),
    ),
    (
        "hydra3_tpu.kernels.rollout_mini_noar",
        "estimate_mini_rollout_vmem_mib",
        (
            "hydra3_tpu.kernels.arch.v6e.rollout.mini_vh_epilogue",
            "hydra3_tpu.kernels.arch.v6e.rollout.mini_op",
        ),
        (),
    ),
    (
        "hydra3_tpu.kernels.edit_scorer_vmem",
        "edit_scorer_all_k_vmem",
        (
            "hydra3_tpu.kernels.arch.v6e.edit_scorer.ops",
            "hydra3_tpu.kernels.arch.v6e.edit_scorer.ops_chosen",
            "hydra3_tpu.kernels.arch.v6e.edit_scorer.qboost4",
        ),
        (),
    ),
    (
        "hydra3_tpu.kernels.edit_scorer_vmem",
        "_is_tpu_lowering_target",
        (
            "hydra3_tpu.kernels.arch.v6e.edit_scorer.v73_ext",
            "hydra3_tpu.model",
        ),
        ("hydra3_tpu.model",),
    ),
    (
        "hydra3_tpu.kernels.edit_scorer_actor1ch_sol_vmem",
        "_edit_scorer_actor1ch_sol_fwd_pallas",
        (
            "hydra3_tpu.kernels.arch.v6e.edit_scorer.sol_1ch_fwd",
            "hydra3_tpu.kernels.arch.v6e.edit_scorer.sol_1ch_op",
        ),
        (),
    ),
    (
        "hydra3_tpu.kernels.common.ffn_selremat",
        "_ffn_fused_ar_fwd_pallas",
        (
            "hydra3_tpu.kernels.common.ffn_selremat.fwd",
            "hydra3_tpu.kernels.common.ffn_selremat.op",
        ),
        (),
    ),
    (
        "hydra3_tpu.kernels.ffn_selremat",
        "_ffn_fused_ar_fwd_pallas",
        (
            "hydra3_tpu.kernels.common.ffn_selremat.fwd",
            "hydra3_tpu.kernels.common.ffn_selremat.op",
        ),
        (),
    ),
    (
        "hydra3_tpu.kernels.stem_pack_3g_packed_vmem",
        "_stem_pack_3g_packed_fwd_pallas",
        (
            "hydra3_tpu.kernels.arch.v6e.stem_pack.packed_fwd",
            "hydra3_tpu.kernels.arch.v6e.stem_pack.packed_op",
        ),
        (),
    ),
)

_COLD_SUBPROCESS_SCRIPT = """
import importlib
import json
import sys
from unittest.mock import patch

facade_path, attr, backing_paths, no_shadow_paths = json.loads(sys.argv[1])
facade = importlib.import_module(facade_path)
for backing in backing_paths:
    assert backing not in sys.modules, f"{backing} was pre-imported before patch"

def _assert_orig_empty() -> None:
    found = False
    for key in ("_orig_sub_attrs", "_orig_legacy_attrs"):
        if key in facade.__dict__:
            found = True
            assert facade.__dict__[key] == {}, f"{facade_path}.{key} not empty: {facade.__dict__[key]}"
    assert found, f"{facade_path} missing _orig_*_attrs map"

s1 = object()
with patch.object(facade, attr, s1):
    assert getattr(facade, attr) is s1
    for backing in backing_paths:
        assert backing in sys.modules, f"{backing} was not loaded during patch"
        assert getattr(sys.modules[backing], attr) is s1

restored = getattr(facade, attr)
assert restored is not s1, f"{facade_path}.{attr} leaked sentinel after cold uncached exit"
for backing in backing_paths:
    val = getattr(sys.modules[backing], attr)
    assert val is not s1, f"{backing}.{attr} leaked sentinel after cold uncached exit"
    assert val is restored, f"{backing}.{attr} diverged from restored original"
for modpath in no_shadow_paths:
    assert attr not in sys.modules[modpath].__dict__, (
        f"{modpath}.__dict__ shadowed lazy __getattr__ for {attr}"
    )
_assert_orig_empty()

facade.__dict__[attr] = restored
assert attr in facade.__dict__
s2 = object()
with patch.object(facade, attr, s2):
    assert getattr(facade, attr) is s2
    for backing in backing_paths:
        assert getattr(sys.modules[backing], attr) is s2

assert getattr(facade, attr) is restored
for backing in backing_paths:
    assert getattr(sys.modules[backing], attr) is restored
for modpath in no_shadow_paths:
    assert attr not in sys.modules[modpath].__dict__, (
        f"{modpath}.__dict__ shadowed lazy __getattr__ for {attr} after cached restore"
    )
_assert_orig_empty()
"""

_FACADES_WITH_ALL: tuple[str, ...] = (
    "hydra3_tpu.ext.mortal_net",
    "hydra3_tpu.ext.mortal_b54_vmem",
    "hydra3_tpu.safetensors_io",
    "hydra3_tpu.s3_symmetry",
    "hydra3_tpu.kernels.ffn_selremat",
    "hydra3_tpu.kernels.common.ffn_selremat",
    "hydra3_tpu.search_opd_tpu",
    "hydra3_tpu.kernels.rollout_mega_6l",
    "hydra3_tpu.kernels.rollout_mini_noar",
    "hydra3_tpu.kernels.backbone_vert_train",
    "hydra3_tpu.kernels.backbone_mini_noar",
    "hydra3_tpu.kernels.edit_scorer_vmem",
    "hydra3_tpu.kernels.edit_scorer_actor1ch_sol_vmem",
    "hydra3_tpu.kernels.stem_pack_3g_packed_vmem",
    "hydra3_tpu.kernels.stem_pack_3g_vmem",
)

_RESTORED_BELIEF_PROBE_PUBLIC: tuple[str, ...] = (
    "DEFAULT_TIER_MEAN_PTS",
    "FORBIDDEN_EVAL_SEEDS",
    "ParamsDict",
    "ProbeOptState",
)

_RESTORED_BELIEF_PROBE_PRIVATE: tuple[str, ...] = (
    "_ARMS",
    "_BELIEF_RANK",
    "_BatchBuf",
    "_CUR",
    "_OOD_TYPES",
    "_TIER_ARM",
    "_eval_batch",
    "_eval_ood_ext",
    "_stage",
    "_unpack_bits",
    "_write_safetensors_atomic",
)


def _install_safetensors_stub_if_missing() -> None:
    """Install a minimal `safetensors` stub under local pixi CPU when the wheel is absent."""
    if "safetensors" in sys.modules or importlib.util.find_spec("safetensors") is not None:
        return
    st_mod: Any = ModuleType("safetensors")
    st_np_mod: Any = ModuleType("safetensors.numpy")
    st_mod.__spec__ = importlib.machinery.ModuleSpec("safetensors", loader=None)
    st_np_mod.__spec__ = importlib.machinery.ModuleSpec("safetensors.numpy", loader=None)
    st_mod.__path__ = []
    st_mod.safe_open = lambda *args, **kwargs: None
    st_np_mod.load_file = lambda *args, **kwargs: {}
    st_np_mod.save_file = lambda *args, **kwargs: None
    st_mod.numpy = st_np_mod
    sys.modules["safetensors"] = st_mod
    sys.modules["safetensors.numpy"] = st_np_mod


@pytest.fixture(scope="module", autouse=True)
def _cpu_env_and_paths() -> None:
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    for root in (str(_REPO_ROOT), str(_TPU_ROOT)):
        if root not in sys.path:
            sys.path.insert(0, root)
    _install_safetensors_stub_if_missing()


def _import_fresh_facade(modpath: str, attr: str) -> ModuleType:
    """Import `modpath` and ensure `attr` starts uncached (`is_local=False`) in its `__dict__`."""
    mod = importlib.import_module(modpath)
    mod.__dict__.pop(attr, None)
    return mod


def _assert_orig_map_empty(facade: ModuleType) -> None:
    """Assert the facade's pre-patch backup map is completely empty after restore."""
    found = False
    for key in ("_orig_sub_attrs", "_orig_legacy_attrs"):
        if key in facade.__dict__:
            found = True
            assert facade.__dict__[key] == {}, f"{facade.__name__}.{key} retained stale entries"
    assert found, f"{facade.__name__} missing expected _orig_*_attrs tracking map"


@pytest.mark.parametrize(
    ("facade_path", "attr", "backing_paths", "no_shadow_paths"),
    _COLD_IMPORT_CASES,
    ids=[f"{c[0].removeprefix('hydra3_tpu.kernels.')}:{c[1]}" for c in _COLD_IMPORT_CASES],
)
def test_cold_import_patch_object_has_no_mock_leak(
    facade_path: str,
    attr: str,
    backing_paths: tuple[str, ...],
    no_shadow_paths: tuple[str, ...],
) -> None:
    """Cold-importing a facade with zero pre-loaded submodules must not leak mocks on exit."""
    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    env["CUDA_VISIBLE_DEVICES"] = ""
    py_parts = [str(_REPO_ROOT), str(_TPU_ROOT)]
    existing_pp = env.get("PYTHONPATH", "")
    if existing_pp:
        py_parts.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(py_parts)
    payload = json.dumps([facade_path, attr, list(backing_paths), list(no_shadow_paths)])
    proc = subprocess.run(
        [sys.executable, "-B", "-c", _COLD_SUBPROCESS_SCRIPT, payload],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, (
        f"Cold-import check failed for {facade_path}.{attr}:\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


@pytest.mark.parametrize(
    ("facade_path", "attr", "backing_paths"),
    _FACADE_CASES,
    ids=[case[0].removeprefix("hydra3_tpu.") for case in _FACADE_CASES],
)
def test_uncached_patch_object_propagates_and_restores_without_leak(
    facade_path: str,
    attr: str,
    backing_paths: tuple[str, ...],
) -> None:
    """Patching an uncached facade attr (`is_local=False`) must propagate and restore cleanly."""
    facade = _import_fresh_facade(facade_path, attr)
    backings = tuple(importlib.import_module(p) for p in backing_paths)
    originals = {sub: sub.__dict__[attr] for sub in backings}
    expected_orig = originals[backings[0]]
    assert attr not in facade.__dict__

    sentinel = object()
    with patch.object(facade, attr, sentinel):
        assert getattr(facade, attr) is sentinel
        for sub in backings:
            assert getattr(sub, attr) is sentinel

    assert getattr(facade, attr) is expected_orig
    for sub in backings:
        assert getattr(sub, attr) is originals[sub]
    _assert_orig_map_empty(facade)


@pytest.mark.parametrize(
    ("facade_path", "attr", "backing_paths"),
    _FACADE_CASES,
    ids=[case[0].removeprefix("hydra3_tpu.") for case in _FACADE_CASES],
)
def test_nested_and_sequential_patches_restore_exact_originals(
    facade_path: str,
    attr: str,
    backing_paths: tuple[str, ...],
) -> None:
    """Nested patches and repeated sequential patches (both cached and uncached) must not leak."""
    facade = _import_fresh_facade(facade_path, attr)
    backings = tuple(importlib.import_module(p) for p in backing_paths)
    originals = {sub: sub.__dict__[attr] for sub in backings}
    expected_orig = originals[backings[0]]

    outer_sentinel = object()
    inner_sentinel = object()
    with patch.object(facade, attr, outer_sentinel):
        assert getattr(facade, attr) is outer_sentinel
        for sub in backings:
            assert getattr(sub, attr) is outer_sentinel

        with patch.object(facade, attr, inner_sentinel):
            assert getattr(facade, attr) is inner_sentinel
            for sub in backings:
                assert getattr(sub, attr) is inner_sentinel

        assert getattr(facade, attr) is outer_sentinel
        for sub in backings:
            assert getattr(sub, attr) is outer_sentinel

    assert getattr(facade, attr) is expected_orig
    for sub in backings:
        assert getattr(sub, attr) is originals[sub]
    _assert_orig_map_empty(facade)

    # Explicitly cache in `facade.__dict__` so `patch.object` takes the `is_local=True` restore path.
    facade.__dict__[attr] = expected_orig
    assert attr in facade.__dict__
    for _ in range(2):
        seq_sentinel = object()
        with patch.object(facade, attr, seq_sentinel):
            assert getattr(facade, attr) is seq_sentinel
            for sub in backings:
                assert getattr(sub, attr) is seq_sentinel
        assert getattr(facade, attr) is expected_orig
        for sub in backings:
            assert getattr(sub, attr) is originals[sub]
        _assert_orig_map_empty(facade)


def test_dunder_setattr_does_not_mutate_backing_submodules() -> None:
    """Setting `__doc__` on `backbone_vert_train` and other facades must stay local to facade."""
    bvt = importlib.import_module("hydra3_tpu.kernels.backbone_vert_train")
    vert_subs = (
        importlib.import_module("hydra3_tpu.kernels.arch.v6e.backbone.vert_common"),
        importlib.import_module("hydra3_tpu.kernels.arch.v6e.backbone.vert_ops"),
    )
    orig_bvt_doc = bvt.__doc__
    orig_sub_docs = {sub: sub.__doc__ for sub in vert_subs}
    try:
        bvt.__doc__ = "facade-only sentinel doc"
        assert bvt.__doc__ == "facade-only sentinel doc"
        for sub in vert_subs:
            assert sub.__doc__ == orig_sub_docs[sub]
    finally:
        bvt.__doc__ = orig_bvt_doc
    assert bvt.__doc__ == orig_bvt_doc

    for facade_path, _, backing_paths in _FACADE_CASES:
        facade = importlib.import_module(facade_path)
        subs = tuple(importlib.import_module(p) for p in backing_paths)
        orig_doc = facade.__doc__
        sub_docs = {sub: sub.__doc__ for sub in subs}
        try:
            facade.__doc__ = f"sentinel-doc:{facade_path}"
            for sub in subs:
                assert sub.__doc__ == sub_docs[sub]
        finally:
            facade.__doc__ = orig_doc


def test_edit_scorer_alias_patch_restores_external_target() -> None:
    """Uncached and cached alias patches on `edit_scorer_vmem` must not shadow lazy `__getattr__`."""
    es = _import_fresh_facade("hydra3_tpu.kernels.edit_scorer_vmem", "_is_tpu_lowering_target")
    model_mod = importlib.import_module("hydra3_tpu.model")
    v73_ext = importlib.import_module("hydra3_tpu.kernels.arch.v6e.edit_scorer.v73_ext")
    model_mod.__dict__.pop("_is_tpu_lowering_target", None)
    assert "_is_tpu_lowering_target" not in model_mod.__dict__
    orig = model_mod._is_tpu_lowering_target

    # Uncached (`is_local=False`) alias patch.
    sentinel_uncached = object()
    with patch.object(es, "_is_tpu_lowering_target", sentinel_uncached):
        assert es._is_tpu_lowering_target is sentinel_uncached
        assert model_mod._is_tpu_lowering_target is sentinel_uncached
        assert v73_ext._is_tpu_lowering_target is sentinel_uncached
    assert es._is_tpu_lowering_target is orig
    assert model_mod._is_tpu_lowering_target is orig
    assert v73_ext._is_tpu_lowering_target is orig
    assert "_is_tpu_lowering_target" not in model_mod.__dict__
    _assert_orig_map_empty(es)

    # Cached (`is_local=True`) alias patch must restore without shadowing `model.__getattr__`.
    es.__dict__["_is_tpu_lowering_target"] = orig
    assert "_is_tpu_lowering_target" in es.__dict__
    sentinel_cached = object()
    with patch.object(es, "_is_tpu_lowering_target", sentinel_cached):
        assert es._is_tpu_lowering_target is sentinel_cached
        assert model_mod._is_tpu_lowering_target is sentinel_cached
        assert v73_ext._is_tpu_lowering_target is sentinel_cached
    assert es._is_tpu_lowering_target is orig
    assert model_mod._is_tpu_lowering_target is orig
    assert v73_ext._is_tpu_lowering_target is orig
    assert "_is_tpu_lowering_target" not in model_mod.__dict__
    _assert_orig_map_empty(es)


def test_delattr_nonexistent_raises_attribute_error() -> None:
    """Deleting a non-existent attribute on any facade must still raise `AttributeError`."""
    for facade_path, _, _ in _FACADE_CASES:
        facade = importlib.import_module(facade_path)
        with pytest.raises(AttributeError):
            delattr(facade, "_definitely_not_a_real_facade_attr_xyz")


@pytest.mark.parametrize(
    "facade_path",
    _FACADES_WITH_ALL,
    ids=[p.removeprefix("hydra3_tpu.") for p in _FACADES_WITH_ALL],
)
def test_facade_all_exports_resolve(facade_path: str) -> None:
    """Every entry in a facade's `__all__` must resolve cleanly via `getattr`."""
    mod = importlib.import_module(facade_path)
    all_names = getattr(mod, "__all__", None)
    assert isinstance(all_names, list) and all_names
    for name in all_names:
        assert hasattr(mod, name), f"{facade_path}.__all__ entry {name!r} failed to resolve"


def test_train_belief_probe_v8_restored_symbols() -> None:
    """`hydra3_v8.train_belief_probe_v8` must expose all 15 restored public and private symbols."""
    probe_mod = importlib.import_module("hydra3_v8.train_belief_probe_v8")
    probe_data = importlib.import_module("hydra3_v8.belief.probe_data")
    probe_eval = importlib.import_module("hydra3_v8.belief.probe_eval")
    probe_model = importlib.import_module("hydra3_v8.belief.probe_model")
    probe_train = importlib.import_module("hydra3_v8.belief.probe_train")

    all_15 = _RESTORED_BELIEF_PROBE_PUBLIC + _RESTORED_BELIEF_PROBE_PRIVATE
    assert len(all_15) == 15
    for sym in all_15:
        assert hasattr(probe_mod, sym), f"Missing restored symbol {sym!r} on train_belief_probe_v8"

    assert probe_mod.DEFAULT_TIER_MEAN_PTS == probe_model.DEFAULT_TIER_MEAN_PTS
    assert probe_mod.FORBIDDEN_EVAL_SEEDS == probe_model.FORBIDDEN_EVAL_SEEDS
    assert probe_mod.ParamsDict == probe_model.ParamsDict
    assert probe_mod.ProbeOptState is probe_train.ProbeOptState
    assert probe_mod._ARMS == probe_model._ARMS
    assert probe_mod._BELIEF_RANK == probe_model._BELIEF_RANK
    assert probe_mod._OOD_TYPES == probe_model._OOD_TYPES
    assert probe_mod._TIER_ARM == probe_model._TIER_ARM
    assert probe_mod._unpack_bits is probe_model._unpack_bits
    assert probe_mod._BatchBuf is probe_data._BatchBuf
    assert probe_mod._write_safetensors_atomic is probe_data._write_safetensors_atomic
    assert probe_mod._eval_batch is probe_eval._eval_batch
    assert probe_mod._eval_ood_ext is probe_eval._eval_ood_ext
    assert probe_mod._stage is probe_eval._stage
    assert isinstance(probe_mod._CUR, str)
