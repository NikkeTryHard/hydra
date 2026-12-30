from __future__ import annotations

try:
    from _eval_cand_ckpts_sentinel_env import (
        _ENV_SETUP_DONE,
        _EVAL_EXT_CLI_PATH,
        _EVAL_EXT_PKG_DIR,
        _EVAL_SEARCH_CLI_PATH,
        _REPO_ROOT,
        _TPU_PKG_ROOT,
    )
except ModuleNotFoundError:
    from tests._eval_cand_ckpts_sentinel_env import (
        _ENV_SETUP_DONE,
        _EVAL_EXT_CLI_PATH,
        _EVAL_EXT_PKG_DIR,
        _EVAL_SEARCH_CLI_PATH,
        _REPO_ROOT,
        _TPU_PKG_ROOT,
    )


try:
    from _eval_cand_ckpts_sentinel_lib import (
        Any,
        Callable,
        Path,
        SimpleNamespace,
        ast,
        importlib,
        json,
        math,
        np,
        os,
        patch,
        sys,
        tempfile,
    )
except ModuleNotFoundError:
    from tests._eval_cand_ckpts_sentinel_lib import (
        Any,
        Callable,
        Path,
        SimpleNamespace,
        ast,
        importlib,
        json,
        math,
        np,
        os,
        patch,
        sys,
        tempfile,
    )


__all__ = [
    "_ENV_SETUP_DONE",
    "_EVAL_EXT_CLI_PATH",
    "_EVAL_EXT_PKG_DIR",
    "_EVAL_SEARCH_CLI_PATH",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "Any",
    "Callable",
    "Path",
    "SimpleNamespace",
    "_MockAsyncOppAdapter",
    "_MockTwoStageEvalPool",
    "_assert_raises_value_error",
    "_load_script_module",
    "_run_two_stage_cand_ckpts_check",
    "ast",
    "importlib",
    "json",
    "math",
    "np",
    "os",
    "patch",
    "sys",
    "tempfile",
]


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
