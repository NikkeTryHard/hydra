"""Fast static-AST and mock-runtime sentinel tests for eval_ext_tpu & eval_search_tpu."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
_EVAL_EXT_MOD_PATH = _TPU_PKG_ROOT / "hydra3_tpu" / "ext" / "eval_ext_tpu.py"
_EVAL_EXT_CLI_PATH = _TPU_PKG_ROOT / "scripts" / "eval_ext_tpu.py"
_EVAL_SEARCH_CLI_PATH = _TPU_PKG_ROOT / "scripts" / "eval_search_tpu.py"

if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))


def _load_script_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _assert_raises_value_error(fn: Callable[[], Any], match: str) -> None:
    try:
        fn()
    except ValueError as exc:
        assert match in str(exc), f"Expected {match!r} in ValueError message {str(exc)!r}"
        return
    raise AssertionError(f"Expected ValueError matching {match!r}, but no exception was raised")


def test_eval_ext_tpu_static_ast_sentinels() -> None:
    """Verify zero `pass_hero_jit(hero_inf, ...)` calls, `opp_v72_cfg` usage, and warmup gate."""
    src = _EVAL_EXT_MOD_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(_EVAL_EXT_MOD_PATH))

    pass_hero_calls: list[tuple[int, str]] = []
    bad_v72_cfg_lines: list[int] = []
    good_v72_cfg_lines: list[int] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "pass_hero_jit":
                first_arg = (
                    node.args[0].id
                    if node.args and isinstance(node.args[0], ast.Name)
                    else ast.dump(node.args[0])
                    if node.args
                    else "<missing>"
                )
                pass_hero_calls.append((int(node.lineno), first_arg))
        elif isinstance(node, ast.Attribute):
            if node.attr == "_v72_cfg":
                bad_v72_cfg_lines.append(int(node.lineno))
            elif node.attr == "opp_v72_cfg":
                good_v72_cfg_lines.append(int(node.lineno))
        elif isinstance(node, ast.Constant) and node.value == "_v72_cfg":
            bad_v72_cfg_lines.append(int(node.lineno))

    assert len(pass_hero_calls) >= 5, f"Expected >= 5 pass_hero_jit calls, got {pass_hero_calls}"
    bad_hero_calls = [(ln, arg) for ln, arg in pass_hero_calls if arg != "pass_hero_inf"]
    assert not bad_hero_calls, (
        f"Found pass_hero_jit calls not using pass_hero_inf (closure bug!): {bad_hero_calls}"
    )
    assert not bad_v72_cfg_lines, f"Stale _v72_cfg references remain at lines {bad_v72_cfg_lines}"
    assert len(good_v72_cfg_lines) >= 2, (
        f"Expected opp_v72_cfg references in eval_ext_tpu.py, got {good_v72_cfg_lines}"
    )

    run_pass_fn: ast.FunctionDef | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_run_eval_pass":
            run_pass_fn = node
            break
    assert run_pass_fn is not None
    run_pass_src = ast.get_source_segment(src, run_pass_fn) or ""
    assert "hero_action_selector is None" in run_pass_src, (
        "Expected _run_eval_pass to gate pass_hero_jit warmup on `hero_action_selector is None`"
    )

    cli_src = _EVAL_EXT_CLI_PATH.read_text(encoding="utf-8")
    assert 'summary.get("cand_wire_version"' in cli_src
    assert 'summary.get("opp_wire_version"' in cli_src


class _MockTwoStageEvalPool:
    """Minimal 2-cohort mock pool exercising all 2-stage tick paths without C++ or XLA."""

    def __init__(self, *, opp_type: str, batch_per_cohort: int = 4, ticks_per_cohort: int = 4):
        self.opp_type = opp_type
        self.batch_per_cohort = int(batch_per_cohort)
        self.num_cohorts = 2
        self.ticks_per_cohort = int(ticks_per_cohort)
        self.packed_mortal = False
        self.epsilon_rel_attr = False
        self.epsilon_2d_pack = False
        self.pass_index = -1
        self.cohort_ticks = [0, 0]
        self.received_hero_actions: list[list[int]] = []

    def reset_ext_eval(self, **_kwargs: Any) -> None:
        self.pass_index += 1
        self.cohort_ticks = [0, 0]
        self.received_hero_actions.append([])

    def _make_prep(self, cohort: int) -> dict[str, Any]:
        if self.cohort_ticks[cohort] >= self.ticks_per_cohort:
            return {"cohort_done": True, "n_hero": 0, "n_opp": 0}
        b = self.batch_per_cohort
        return {
            "cohort_done": False,
            "n_hero": b,
            "n_opp": b,
            "hero_tok_pad128_u16": np.zeros((b, 39, 128), dtype=np.uint16),
            "hero_events_u32": np.zeros((b, 72), dtype=np.uint32),
            "hero_event_lens": np.zeros((b,), dtype=np.int32),
            "hero_desc_bk": np.full((b, 32, 16), -1, dtype=np.int8),
            "hero_legal_counts": np.ones((b,), dtype=np.int32),
            "opp_batch": {"n_opp": b},
        }

    def prepare_cohort_initial(self, cohort: int, _hb: Any, _ob: Any) -> dict[str, Any]:
        return self._make_prep(cohort)

    def prepare_initial_mortal(self, cohort: int, _hb: Any, _ob: Any) -> dict[str, Any]:
        return self._make_prep(cohort)

    def prepare_initial_epsilon(self, cohort: int, _hb: Any, _ob: Any) -> dict[str, Any]:
        return self._make_prep(cohort)

    def prepare_initial_v72(self, cohort: int, _hb: Any, _ob: Any) -> dict[str, Any]:
        return self._make_prep(cohort)

    def _step_common(self, cohort: int, hero_idx: np.ndarray | None) -> dict[str, Any]:
        if hero_idx is not None:
            self.received_hero_actions[self.pass_index].extend(
                int(x) for x in np.asarray(hero_idx, dtype=np.int32).reshape(-1)
            )
        self.cohort_ticks[cohort] += 1
        return self._make_prep(cohort)

    def step_and_prepare_mortal(
        self,
        cohort: int,
        hero_idx: np.ndarray | None,
        _opp_act: Any,
        _opp_p2: Any,
        _hb: Any,
        _ob: Any,
    ) -> dict[str, Any]:
        return self._step_common(cohort, hero_idx)

    def step_and_prepare_epsilon(
        self,
        cohort: int,
        hero_idx: np.ndarray | None,
        _opp_act: Any,
        _hb: Any,
        _ob: Any,
    ) -> dict[str, Any]:
        return self._step_common(cohort, hero_idx)

    def step_and_prepare_v72(
        self,
        cohort: int,
        hero_idx: np.ndarray | None,
        _opp_act: Any,
        _hb: Any,
        _ob: Any,
    ) -> dict[str, Any]:
        return self._step_common(cohort, hero_idx)

    def check_mortal_pass2(self, _cohort: int, _opp_act: Any, _p2b: Any) -> dict[str, Any]:
        return {"n_pass2": 0}

    def get_finished_quad_aivat_and_combat(self) -> dict[str, Any]:
        acts = self.received_hero_actions[self.pass_index]
        # Distinct action tags map to distinct finish distributions so outputs diverge cleanly.
        mean_act = float(np.mean(acts)) if acts else 0.0
        p_row = [1.0, 0.0, 0.0, 0.0] if mean_act < 0.5 else [0.0, 0.0, 0.0, 1.0]
        score = 40000.0 if mean_act < 0.5 else 10000.0
        return {
            "quads_1v3_p": np.array([p_row], dtype=np.float64),
            "quads_1v3_score": np.array([score], dtype=np.float64),
            "quads_1v3_cv": np.zeros((1, 20), dtype=np.float64),
            "quads_3v1_p": np.empty((0, 4), dtype=np.float64),
            "quads_3v1_score": np.empty((0,), dtype=np.float64),
            "quads_3v1_cv": np.zeros((0, 20), dtype=np.float64),
            "combat_1v3": np.zeros((15,), dtype=np.int64),
            "combat_3v1": np.zeros((15,), dtype=np.int64),
            "games_finished": 4,
            "games_timed_out": 0,
        }


class _MockAsyncOppAdapter:
    """Async 2-stage opponent stub enabling `use_2stage = True` in `evaluate_ext_tpu`."""

    def __init__(self, batch_per_cohort: int = 4) -> None:
        self.batch_per_cohort = int(batch_per_cohort)
        self.use_pallas = False
        self.use_packed_mortal = False
        self.opp_wire_version = 6
        self.opp_v72_cfg = None

    def warmup_buckets(self, _buckets: Any, _p2_buckets: Any) -> None:
        return None

    def stage_to_device(self, _prep: dict[str, Any], _is_cpu: bool) -> np.ndarray:
        return np.zeros((self.batch_per_cohort,), dtype=np.int32)

    def launch_staged(self, staged: np.ndarray) -> np.ndarray:
        return staged


def _run_two_stage_cand_ckpts_check(opp_type: str) -> None:
    from hydra3_tpu.config import V72ModelConfig
    from hydra3_tpu.ext import eval_ext_tpu as mod

    tiny_cfg = V72ModelConfig.from_preset("5m", is_priv_qcritic=False, wire_version=6)
    inf_by_ckpt: dict[str, dict[str, int]] = {
        "ckpt_0.safetensors": {"ckpt_tag": 0},
        "ckpt_1.safetensors": {"ckpt_tag": 1},
    }
    observed_tags_by_pass: list[list[int]] = []

    def _fake_resolve(_path: str, _arch: str, **_kw: Any) -> Any:
        return tiny_cfg

    def _fake_load(ckpt_path: str, *_args: Any, **_kw: Any) -> tuple[Any, Any]:
        return tiny_cfg, inf_by_ckpt[str(ckpt_path)]

    def _fake_hero_jit(_cfg: Any, _rkops: Any, **_kw: Any) -> Any:
        def _run(pass_inf: dict[str, int], *hero_args: Any) -> np.ndarray:
            tag = int(pass_inf["ckpt_tag"])
            observed_tags_by_pass[-1].append(tag)
            b_sz = int(np.asarray(hero_args[2]).shape[0])
            return np.full((b_sz,), tag, dtype=np.int32)

        return _run

    mock_pool = _MockTwoStageEvalPool(opp_type=opp_type, batch_per_cohort=4, ticks_per_cohort=4)
    orig_reset = mock_pool.reset_ext_eval

    def _tracked_reset(**kw: Any) -> None:
        observed_tags_by_pass.append([])
        orig_reset(**kw)

    mock_pool.reset_ext_eval = _tracked_reset  # type: ignore[method-assign]
    mock_dev = SimpleNamespace(platform="cpu", device_kind="cpu")

    cfg = mod.ExtEvalConfig(
        cand_ckpt="ckpt_0.safetensors",
        cand_ckpts=("ckpt_0.safetensors", "ckpt_1.safetensors"),
        cand_arch="5m",
        opp_type=opp_type,
        opp_ckpt="",
        games=4,
        cohort_batch=4,
        nn_buckets=(4,),
        p2_buckets=(4,),
        bidirectional=False,
        use_aivat=False,
        warmup_on_cpu=False,
    )

    with (
        patch.object(mod, "_resolve_v72_cfg_from_ckpt", side_effect=_fake_resolve),
        patch.object(mod, "_load_v72_infer_params", side_effect=_fake_load),
        patch.object(mod, "_make_v72_greedy_jit", side_effect=_fake_hero_jit),
        patch.object(mod, "make_kernel_ops", return_value=({}, {})),
        patch.object(mod.jax, "jit", side_effect=lambda fn, **_kw: fn),
        patch.object(mod.jax, "device_put", side_effect=lambda x, *_a, **_kw: x),
        patch.object(mod.jax, "device_get", side_effect=lambda x: x),
        patch.object(mod.jax, "block_until_ready", side_effect=lambda x: x),
        patch.object(mod.jax.sharding, "SingleDeviceSharding", side_effect=lambda d: d),
    ):
        summary = mod.evaluate_ext_tpu(
            cfg,
            pool=mock_pool,
            opp_adapter_override=_MockAsyncOppAdapter(batch_per_cohort=4),
            device=mock_dev,
        )

    assert len(observed_tags_by_pass) == 2
    assert len(observed_tags_by_pass[0]) >= 6, (
        f"Expected 2-stage ticks on pass 0: {observed_tags_by_pass}"
    )
    assert len(observed_tags_by_pass[1]) >= 6, (
        f"Expected 2-stage ticks on pass 1: {observed_tags_by_pass}"
    )
    assert set(observed_tags_by_pass[0]) == {0}, (
        f"Pass 0 saw wrong tags: {observed_tags_by_pass[0]}"
    )
    assert set(observed_tags_by_pass[1]) == {1}, (
        f"Pass 1 reused ckpt 0 hero_inf! tags={observed_tags_by_pass[1]}"
    )

    multi = summary["multi_ckpt_results"]
    assert len(multi) == 2
    assert multi[0]["aivat_arena_pl120"] > 0.0
    assert multi[1]["aivat_arena_pl120"] < 0.0
    assert multi[0]["aivat_arena_pl120"] != multi[1]["aivat_arena_pl120"]


def test_cand_ckpts_two_stage_runtime_uses_distinct_pass_hero_inf() -> None:
    """Two-stage multi-ckpt eval must pass each ckpt's `pass_hero_inf` and never reuse ckpt 0."""
    for opp_type in ("mortal0308", "epsilon760"):
        _run_two_stage_cand_ckpts_check(opp_type)


def test_hero_action_selector_skips_hero_jit_warmup() -> None:
    """P2-5: setting `hero_action_selector` must skip `pass_hero_jit` warmup compiles."""
    from hydra3_tpu.config import V72ModelConfig
    from hydra3_tpu.ext import eval_ext_tpu as mod

    tiny_cfg = V72ModelConfig.from_preset("5m", is_priv_qcritic=False, wire_version=6)
    hero_jit_calls = 0

    def _fake_hero_jit(_cfg: Any, _rkops: Any, **_kw: Any) -> Any:
        def _run(_pass_inf: Any, *hero_args: Any) -> np.ndarray:
            nonlocal hero_jit_calls
            hero_jit_calls += 1
            b_sz = int(np.asarray(hero_args[2]).shape[0])
            return np.zeros((b_sz,), dtype=np.int32)

        return _run

    mock_pool = _MockTwoStageEvalPool(opp_type="mortal0308", batch_per_cohort=4, ticks_per_cohort=2)
    mock_dev = SimpleNamespace(platform="cpu", device_kind="cpu")
    selector_calls = 0

    def _selector(_cohort: int, prep: dict[str, Any]) -> np.ndarray:
        nonlocal selector_calls
        selector_calls += 1
        return np.zeros((int(prep["n_hero"]),), dtype=np.int32)

    cfg = mod.ExtEvalConfig(
        cand_ckpt="ckpt_0.safetensors",
        cand_arch="5m",
        opp_type="mortal0308",
        opp_ckpt="",
        games=4,
        cohort_batch=4,
        nn_buckets=(4,),
        p2_buckets=(4,),
        bidirectional=False,
        use_aivat=False,
        warmup_on_cpu=True,
    )

    with (
        patch.object(mod, "_resolve_v72_cfg_from_ckpt", return_value=tiny_cfg),
        patch.object(mod, "_load_v72_infer_params", return_value=(tiny_cfg, {"ckpt_tag": 0})),
        patch.object(mod, "_make_v72_greedy_jit", side_effect=_fake_hero_jit),
        patch.object(mod, "make_kernel_ops", return_value=({}, {})),
        patch.object(mod.jax, "jit", side_effect=lambda fn, **_kw: fn),
        patch.object(mod.jax, "device_put", side_effect=lambda x, *_a, **_kw: x),
        patch.object(mod.jax, "device_get", side_effect=lambda x: x),
        patch.object(mod.jax, "block_until_ready", side_effect=lambda x: x),
        patch.object(mod.jax.sharding, "SingleDeviceSharding", side_effect=lambda d: d),
    ):
        mod.evaluate_ext_tpu(
            cfg,
            pool=mock_pool,
            opp_adapter_override=_MockAsyncOppAdapter(batch_per_cohort=4),
            device=mock_dev,
            hero_action_selector=_selector,
        )

    assert selector_calls > 0
    assert hero_jit_calls == 0, f"Expected 0 pass_hero_jit warmup calls, got {hero_jit_calls}"


def test_opp_v72_cfg_and_script_wire_version_preservation(tmp_path: Path | None = None) -> None:
    """Verify `opp_adapter.opp_v72_cfg` arch propagation and CLI auto-detected wire preservation."""
    from hydra3_tpu.config import V72ModelConfig
    from hydra3_tpu.ext import eval_ext_tpu as mod

    def _run(base_dir: Path) -> None:
        cand_v7 = V72ModelConfig.from_preset("5m", is_priv_qcritic=False, wire_version=7)
        opp_v7 = V72ModelConfig.from_preset("5m_loop222", is_priv_qcritic=False, wire_version=7)

        class _FakeV72OppAdapter(mod._OpponentAdapter):
            def __init__(self, *_args: Any, **kwargs: Any) -> None:
                self.opp_type = "v72"
                self.use_pallas = False
                self.use_packed_mortal = False
                self.opp_wire_version = int(kwargs.get("opp_wire_version", 7))
                self.opp_v72_cfg = kwargs.get("opp_v72_cfg_override", opp_v7)

            def warmup_buckets(self, _buckets: Any, _p2_buckets: Any) -> None:
                return None

            def stage_to_device(self, _prep: dict[str, Any], _is_cpu: bool) -> np.ndarray:
                return np.zeros((4,), dtype=np.int32)

            def launch_staged(self, staged: np.ndarray) -> np.ndarray:
                return staged

        def _fake_resolve(path: str, _arch: str, **_kw: Any) -> Any:
            return opp_v7 if "opp" in str(path) else cand_v7

        def _fake_hero_jit(_cfg: Any, _rkops: Any, **_kw: Any) -> Any:
            return lambda _inf, *args: np.zeros(
                (int(np.asarray(args[2]).shape[0]),), dtype=np.int32
            )

        mock_pool = _MockTwoStageEvalPool(opp_type="v72", batch_per_cohort=4, ticks_per_cohort=2)
        mock_dev = SimpleNamespace(platform="cpu", device_kind="cpu")

        cfg = mod.ExtEvalConfig(
            cand_ckpt="cand_v7.safetensors",
            cand_arch="auto",
            cand_wire_version=6,
            opp_type="v72",
            opp_ckpt="opp_v7.safetensors",
            opp_arch="auto",
            opp_wire_version=6,
            games=4,
            cohort_batch=4,
            nn_buckets=(4,),
            p2_buckets=(4,),
            bidirectional=False,
            use_aivat=False,
            warmup_on_cpu=False,
        )

        captured_pass_cfgs: list[Any] = []
        orig_build_summary = mod.build_eval_json_summary

        def _spy_build_summary(pass_cfg: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
            captured_pass_cfgs.append(pass_cfg)
            return orig_build_summary(pass_cfg, *args, **kwargs)

        with (
            patch.object(mod, "_resolve_v72_cfg_from_ckpt", side_effect=_fake_resolve),
            patch.object(mod, "_load_v72_infer_params", return_value=(cand_v7, {"ckpt_tag": 0})),
            patch.object(mod, "_make_v72_greedy_jit", side_effect=_fake_hero_jit),
            patch.object(mod, "_OpponentAdapter", _FakeV72OppAdapter),
            patch.object(mod, "build_eval_json_summary", side_effect=_spy_build_summary),
            patch.object(mod, "make_kernel_ops", return_value=({}, {})),
            patch.object(mod.jax, "jit", side_effect=lambda fn, **_kw: fn),
            patch.object(mod.jax, "device_put", side_effect=lambda x, *_a, **_kw: x),
            patch.object(mod.jax, "device_get", side_effect=lambda x: x),
            patch.object(mod.jax, "block_until_ready", side_effect=lambda x: x),
            patch.object(mod.jax.sharding, "SingleDeviceSharding", side_effect=lambda d: d),
        ):
            summary = mod.evaluate_ext_tpu(cfg, pool=mock_pool, device=mock_dev)

        assert len(captured_pass_cfgs) == 1
        assert captured_pass_cfgs[0].cand_arch == "5m"
        assert captured_pass_cfgs[0].opp_arch == "5m_loop222"
        assert summary["cand_arch"] == "5m"
        assert summary["cand_wire_version"] == 7
        assert summary["opp_wire_version"] == 7

        # Verify CLI wrapper scripts/eval_ext_tpu.py preserves auto-detected wire versions.
        cli_mod = _load_script_module("eval_ext_tpu_cli_sentinel", _EVAL_EXT_CLI_PATH)
        out_json = base_dir / "eval_summary.json"
        with patch.object(mod, "evaluate_ext_tpu", return_value=dict(summary)):
            rc = cli_mod.main(
                [
                    "--cand-ckpt",
                    "cand_v7.safetensors",
                    "--opp-type",
                    "v72",
                    "--opp-ckpt",
                    "opp_v7.safetensors",
                    "--wire-version",
                    "6",
                    "--opp-wire-version",
                    "6",
                    "--json-out",
                    str(out_json),
                ]
            )
        assert rc == 0
        saved = json.loads(out_json.read_text(encoding="utf-8"))
        assert saved["wire_version"] == 7
        assert saved["opp_wire_version"] == 7

    if tmp_path is not None:
        _run(tmp_path)
    else:
        with tempfile.TemporaryDirectory() as td:
            _run(Path(td))


def test_eval_search_tpu_b2_bias_infonce_and_crn_dealin_sentinels() -> None:
    """Fast pure-Python regressions for Track-D P0-1, P0-3, P0-6, and P1-1 fixes."""
    s_mod = _load_script_module("eval_search_tpu_sentinel", _EVAL_SEARCH_CLI_PATH)

    # P0-1: CLI default is None; explicit 0.0 honored; ic_meta adopted & conflicts rejected;
    # hero_meta b2_pos_weight honored; default -ln(4.0) across all presets.
    ap = s_mod.build_arg_parser()
    ns = ap.parse_args(["--cand-ckpt", "a.st", "--opp-type", "mortal0308"])
    assert ns.b2_logit_bias is None

    for preset in ("5m", "5m_loop222", "w384_loop220", "5m_d8", "14m", "21m", "auto"):
        cfg_p = s_mod.SearchEvalConfig(cand_ckpt="a.st", cand_arch=preset)
        assert cfg_p.b2_logit_bias is None
        assert math.isclose(cfg_p.resolved_b2_logit_bias(), -math.log(4.0), rel_tol=1e-9)

    cfg_zero = s_mod.SearchEvalConfig(cand_ckpt="a.st", cand_arch="21m", b2_logit_bias=0.0)
    assert cfg_zero.resolved_b2_logit_bias() == 0.0

    cfg_unset = s_mod.SearchEvalConfig(cand_ckpt="a.st", cand_arch="5m_loop222")
    assert math.isclose(
        cfg_unset.resolved_b2_logit_bias(hero_meta={"b2_pos_weight": "2.5"}),
        -math.log(2.5),
        rel_tol=1e-9,
    )
    assert math.isclose(
        cfg_unset.resolved_b2_logit_bias(
            hero_meta={"b2_pos_weight": "2.5"}, ic_meta={"b2_logit_bias": "-1.10"}
        ),
        -1.10,
        rel_tol=1e-9,
    )
    _assert_raises_value_error(
        lambda: cfg_zero.resolved_b2_logit_bias(ic_meta={"b2_logit_bias": "-1.38629436"}),
        "conflicts with InfoNCE",
    )

    # P0-6: sample_worlds must raise when InfoNCE is configured with k_prop <= k_worlds.
    adapter = s_mod.NativeBeliefSearchAdapter.__new__(s_mod.NativeBeliefSearchAdapter)
    adapter.eval_pool = SimpleNamespace(
        get_hero_state_bytes_and_actions=lambda _c, slots: (
            [b"x" for _ in range(len(slots))],
            np.zeros((len(slots), 32), dtype=np.int32),
        )
    )
    adapter.mext = SimpleNamespace()
    adapter.sp = object()
    adapter.active_cohort = 0
    adapter.seed = 123
    adapter._call_seq = 0
    adapter.oracle_belief = False
    adapter.bnet_sample_fn = None
    adapter.bnet_params = None
    adapter.infonce_score_fn = lambda *_a: np.zeros((1, 1), dtype=np.float32)
    adapter.infonce_params = {"w": np.zeros((1,), dtype=np.float32)}
    adapter.k_prop = 32
    adapter.payoff = np.zeros((4,), dtype=np.float32)
    _assert_raises_value_error(
        lambda: adapter.sample_worlds(
            np.array([0], dtype=np.int32), 64, encoded=np.zeros((1, 39, 8))
        ),
        "k_prop > k_worlds",
    )

    # P1-1: explicit seed= in compute_dealin_batch passes identical CRN seed to C++ for K1 & K2.
    seen_seeds: list[int] = []

    def _fake_inject(_sp: Any, _sbs: Any, w: np.ndarray, _wv: Any, **kw: Any) -> dict[str, Any]:
        seen_seeds.append(int(kw["seed"]))
        g = int(w.shape[0])
        return {
            "deal_in_prob": np.zeros((g, 34), dtype=np.float32),
            "ron_util_delta": np.zeros((g, 34), dtype=np.float32),
            "ron_util_delta_red5": np.zeros((g, 3), dtype=np.float32),
        }

    adapter.mext = SimpleNamespace(inject_worlds_priv_extra_and_dealin_batch=_fake_inject)
    adapter._last_worlds = {
        0: (
            b"state0",
            np.zeros((8, 4, 37), dtype=np.uint8),
            np.ones((8,), dtype=np.uint8),
            np.zeros((32,), dtype=np.int32),
        )
    }
    adapter.compute_dealin_batch(np.array([0], dtype=np.int32), 8, compute_ron_util=True, seed=777)
    adapter.compute_dealin_batch(np.array([0], dtype=np.int32), 4, compute_ron_util=True, seed=777)
    assert seen_seeds == [777, 777]

    # P0-3 / P0-4: no duplicate _rmsnorm_bf16 on tap_raw and forward KL pi_k * (lp_k - lp_km1).
    search_src = _EVAL_SEARCH_CLI_PATH.read_text(encoding="utf-8")
    assert "_rmsnorm_bf16" not in search_src
    assert "pi_k * (lp_k - lp_km1)" in search_src


def main() -> int:
    for fn in (
        test_eval_ext_tpu_static_ast_sentinels,
        test_cand_ckpts_two_stage_runtime_uses_distinct_pass_hero_inf,
        test_hero_action_selector_skips_hero_jit_warmup,
        test_opp_v72_cfg_and_script_wire_version_preservation,
        test_eval_search_tpu_b2_bias_infonce_and_crn_dealin_sentinels,
    ):
        fn()
        print(f"PASS: {fn.__name__}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
