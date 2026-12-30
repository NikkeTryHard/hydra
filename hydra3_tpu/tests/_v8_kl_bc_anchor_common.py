from __future__ import annotations

try:
    from _v8_kl_bc_anchor_env import (
        _ENV_SETUP_DONE,
        _REPO_ROOT,
        _TPU_PKG_ROOT,
    )
except ModuleNotFoundError:
    from tests._v8_kl_bc_anchor_env import (
        _ENV_SETUP_DONE,
        _REPO_ROOT,
        _TPU_PKG_ROOT,
    )


try:
    from _v8_kl_bc_anchor_lib import (
        PUBLIC_WIRE_WIDTH,
        Any,
        Hydra3TpuTrainer,
        Iterator,
        Path,
        V72ModelConfig,
        V72RlConfig,
        _actor_minibatch_group_indices,
        _aggregate_actor_aux_host,
        _kl_ema_for_gen,
        _project_v4_constant_sum,
        _reset_opt_first_moments,
        actor_minibatch_loss,
        compute_semimdp_gae,
        contextlib,
        generation_schedule,
        importlib,
        init_model_params,
        init_opt_state,
        itertools,
        jax,
        jnp,
        load_safetensors_params,
        make_initial_train_state,
        math,
        np,
        os,
        param_allows_wd,
        params_to_numpy_f32,
        re,
        save_safetensors_numpy,
        sys,
        tempfile,
        update_ema,
    )
except ModuleNotFoundError:
    from tests._v8_kl_bc_anchor_lib import (
        PUBLIC_WIRE_WIDTH,
        Any,
        Hydra3TpuTrainer,
        Iterator,
        Path,
        V72ModelConfig,
        V72RlConfig,
        _actor_minibatch_group_indices,
        _aggregate_actor_aux_host,
        _kl_ema_for_gen,
        _project_v4_constant_sum,
        _reset_opt_first_moments,
        actor_minibatch_loss,
        compute_semimdp_gae,
        contextlib,
        generation_schedule,
        importlib,
        init_model_params,
        init_opt_state,
        itertools,
        jax,
        jnp,
        load_safetensors_params,
        make_initial_train_state,
        math,
        np,
        os,
        param_allows_wd,
        params_to_numpy_f32,
        re,
        save_safetensors_numpy,
        sys,
        tempfile,
        update_ema,
    )


__all__ = [
    "PUBLIC_WIRE_WIDTH",
    "_ENV_SETUP_DONE",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "Any",
    "Hydra3TpuTrainer",
    "Iterator",
    "Path",
    "V72ModelConfig",
    "V72RlConfig",
    "_TinyMockPool",
    "_actor_minibatch_group_indices",
    "_aggregate_actor_aux_host",
    "_assert_raises",
    "_kl_ema_for_gen",
    "_load_train_tpu_v72_module",
    "_project_v4_constant_sum",
    "_reset_opt_first_moments",
    "actor_minibatch_loss",
    "compute_semimdp_gae",
    "contextlib",
    "generation_schedule",
    "importlib",
    "init_model_params",
    "init_opt_state",
    "itertools",
    "jax",
    "jnp",
    "load_safetensors_params",
    "make_initial_train_state",
    "math",
    "np",
    "os",
    "param_allows_wd",
    "params_to_numpy_f32",
    "re",
    "save_safetensors_numpy",
    "sys",
    "tempfile",
    "update_ema",
]


@contextlib.contextmanager
def _assert_raises(exc_type: type[BaseException], *, match: str = "") -> Iterator[None]:
    try:
        yield
    except exc_type as exc:
        if match and re.search(match, str(exc)) is None:
            raise AssertionError(
                f"Expected {exc_type.__name__} matching {match!r}, got {exc!r}"
            ) from exc
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def _load_train_tpu_v72_module() -> Any:
    script_path = _TPU_PKG_ROOT / "scripts" / "train_tpu_v72.py"
    spec = importlib.util.spec_from_file_location("train_tpu_v72_v8_kl_anchor", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _TinyMockPool:
    """Minimal deterministic multi-cohort pool for fast CPU trainer unit tests."""

    def __init__(self, *, num_cohorts: int = 2, batch_per_cohort: int = 4) -> None:
        self.num_cohorts = num_cohorts
        self.batch_per_cohort = batch_per_cohort
        self._step = 0
        self._rng = np.random.default_rng(7711)
        self._views: list[dict[str, np.ndarray]] = []
        bf16_dt = np.dtype(jnp.bfloat16)
        for c in range(num_cohorts):
            bc = batch_per_cohort
            m_tot = bc * 8
            desc_bk = np.full((bc, 32, 16), -1, dtype=np.int8)
            cand_aid_bk = np.zeros((bc, 32), dtype=np.int32)
            for b in range(bc):
                for k in range(4):
                    desc_bk[b, k, 0] = k
                    desc_bk[b, k, 1] = 1
                    desc_bk[b, k, 3] = (k + b + c) % 34
                    cand_aid_bk[b, k] = k
            tok_pub_u16 = (
                self._rng.normal(0.0, 0.2, size=(bc, 39, PUBLIC_WIRE_WIDTH))
                .astype(bf16_dt)
                .view(np.uint16)
            )
            tok_pad = np.zeros((bc, 39, 128), dtype=np.uint16)
            tok_pad[:, :, :PUBLIC_WIRE_WIDTH] = tok_pub_u16
            priv_u16 = self._rng.normal(0.0, 0.2, size=(bc, 39, 16)).astype(bf16_dt).view(np.uint16)
            self._views.append(
                {
                    "tok_pub_u16": tok_pub_u16,
                    "tok_pub_pad128_u16": tok_pad,
                    "priv_extra_u16": priv_u16,
                    "events_u32": np.zeros((bc, 72), dtype=np.uint32),
                    "event_lens": np.ones((bc,), dtype=np.int32),
                    "desc_compact": np.zeros((m_tot, 16), dtype=np.int8),
                    "desc_bk": desc_bk,
                    "cand_action_id_bk": cand_aid_bk,
                    "cand_game_id": np.full((m_tot,), bc, dtype=np.int32),
                    "cand_action_id": np.zeros((m_tot,), dtype=np.int32),
                    "cand_offsets": np.arange(bc, dtype=np.int32) * 8,
                    "legal_counts": np.full((bc,), 4, dtype=np.int32),
                    "actor_seat": (np.arange(bc, dtype=np.int32) + c) & 3,
                    "b1_cd1_u8": np.zeros((bc, 4, 37), dtype=np.uint8),
                    "b2_wait_u64": np.zeros((bc, 3), dtype=np.uint64),
                    "b2_danger_u64": np.zeros((bc, 3), dtype=np.uint64),
                    "term_done": np.zeros((bc,), dtype=np.uint8),
                    "kyoku_done": np.zeros((bc,), dtype=np.uint8),
                    "term_rank4": np.tile(np.array([0, 1, 2, 3], dtype=np.int8), (bc, 1)),
                    "ds4_pts": np.zeros((bc, 4), dtype=np.float32),
                    "scores4": np.full((bc, 4), 250.0, dtype=np.float32),
                    "step_stats_u32": np.zeros((10,), dtype=np.uint32),
                }
            )

    def views(self, cohort: int) -> dict[str, np.ndarray]:
        return self._views[cohort]

    def step_and_encode(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        self._step += 1
        for c, v in enumerate(self._views):
            v["actor_seat"][:] = (
                np.arange(self.batch_per_cohort, dtype=np.int32) + c + self._step
            ) & 3
