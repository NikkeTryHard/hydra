"""Fast pure-CPU unit tests for Wave-11 InfoNCE collector & residual-SafeBayes fixes.

Covers:
1. Persistent cohort/episode opponent rotation (zero mid-kyoku swaps across 200+ ticks,
   clean diversification across cohorts and explicit cohort resets).
2. `constructive_tenpai` kwarg forwarding (omitted when False for legacy/mock compat,
   passed when True, fail-closed on unsupported builds), CLI parser, and metadata round-trip.
3. `score_offset` residual-SafeBayes hook (`loss(r, offset=off) == loss(r + off, offset=0)`
   to `< 1e-6`, zero gradient through `score_offset`, finite grads on `r_theta` only, and
   exact convergence `r_theta -> 0` when `score_offset` equals the true log-density ratio).

Run strictly on CPU:
    CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu PYTHONPATH=build/hydra3-tpu:hydra3_tpu:. \
        pixi run pytest -q hydra3_tpu/legacy/tests/test_infonce_rescorer_fixes.py
"""

from __future__ import annotations

# ruff: noqa: E402
import math
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
_TPU_SCRIPTS_DIR = _TPU_PKG_ROOT / "legacy" / "scripts"
for _p in (str(_TPU_PKG_ROOT), str(_TPU_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax
import jax.numpy as jnp
import numpy as np
import train_infonce_rescorer_tpu as infonce_cli  # type: ignore[import-not-found]
from hydra3_tpu.config import (
    MAX_EVENTS_V72,
    MAX_EVENTS_V73,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    TOK_EXT_COLS_V8,
    WIRE_VERSION_V8,
    WIRE_VERSION_V73,
    V72ModelConfig,
)
from hydra3_tpu.infonce_rescorer import (
    InfoNCERescorerConfig,
    infonce_loss_and_metrics,
    infonce_train_step,
    init_infonce_opt_state,
    init_infonce_rescorer_params,
    load_infonce_rescorer,
    save_infonce_rescorer,
    score_worlds,
)


def _assert_raises(exc_type: type[BaseException], match: str, fn: Callable[[], object]) -> None:
    try:
        fn()
    except exc_type as exc:
        if match and match not in str(exc):
            raise AssertionError(
                f"Expected {exc_type.__name__} matching {match!r}, got {str(exc)!r}"
            ) from exc
        return
    raise AssertionError(
        f"Expected {exc_type.__name__} matching {match!r}, but no exception raised"
    )


class _DummyPool:
    """Minimal CPU pool stub for verifying cohort-episode opponent rotation & collection."""

    def __init__(self, batch_per_cohort: int, num_cohorts: int) -> None:
        self.bc = int(batch_per_cohort)
        self.num_cohorts = int(num_cohorts)
        self.reset_calls: list[tuple[int, bool, bool]] = []
        self.step_calls: list[int] = []
        tok_f = np.zeros((self.bc, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.float32)
        tok_f[:, 38, 15] = 40.0 / 70.0
        tok_f[:, 38, 102] = 1.0
        tok_u16 = (tok_f.view(np.uint32) >> 16).astype(np.uint16)
        self._view = {
            "tok_pub_pad128_u16": tok_u16,
            "events_u32": np.zeros((self.bc, 72), dtype=np.uint32),
            "event_lens": np.ones((self.bc,), dtype=np.int32),
            "desc_bk": np.zeros((self.bc, 32, 16), dtype=np.int8),
            "legal_counts": np.full((self.bc,), 2, dtype=np.int32),
            "actor_seat": ((np.arange(self.bc, dtype=np.int32) * 2) & 3).astype(np.int32),
            "cand_action_id_bk": np.zeros((self.bc, 32), dtype=np.int32),
        }

    def reset_cohort(self, cohort: int, encode_priv: bool, skip_compact: bool) -> None:
        self.reset_calls.append((int(cohort), bool(encode_priv), bool(skip_compact)))

    def views(self, cohort: int) -> dict[str, Any]:
        assert 0 <= int(cohort) < self.num_cohorts
        return self._view

    def get_state_bytes(self, cohort: int, lane: int) -> bytes:
        return f"c{cohort}_g{lane}".encode()

    def step_and_encode(
        self,
        cohort: int,
        acts: np.ndarray,
        *,
        encode_priv: bool = False,
        auto_reset: bool = True,
        skip_compact: bool = True,
    ) -> None:
        del acts, encode_priv, auto_reset, skip_compact
        self.step_calls.append(int(cohort))

    def pack_rollout_step_flat_3opp_u32(
        self, cohort: int, bucket_id: np.ndarray, b_h: int, b_o0: int, b_o1: int, b_o2: int
    ) -> tuple[np.ndarray, np.ndarray, bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        del cohort, bucket_id, b_h, b_o0, b_o1, b_o2
        empty = np.zeros((0,), dtype=np.int32)
        return (
            np.zeros((1,), dtype=np.uint32),
            np.zeros((4,), dtype=np.int32),
            True,
            empty,
            empty,
            empty,
            empty,
        )


class _RecordingRunner:
    """Thin wrapper exercising `_BeliefRolloutRunner`'s persistent cohort-episode logic."""

    def __init__(self, bc: int, n_opps: int) -> None:
        self.bc = int(bc)
        self.n_opps = int(n_opps)
        self._cohort_episode_idx: dict[tuple[int, int], int] = {}
        self._last_opp_rotation: dict[tuple[int, int], int] = {}
        self.history: list[tuple[int, int, tuple[int, int, int]]] = []

    def cohort_episode_idx(self, pool: Any, cohort: int) -> int:
        return infonce_cli._BeliefRolloutRunner.cohort_episode_idx(self, pool, cohort)

    def cohort_opp_rotation(self, pool: Any, cohort: int, *, episode_idx: int | None = None) -> int:
        return infonce_cli._BeliefRolloutRunner.cohort_opp_rotation(
            self, pool, cohort, episode_idx=episode_idx
        )

    def reset_cohort(
        self,
        pool: Any,
        cohort: int,
        encode_priv: bool = True,
        skip_compact: bool = True,
        *,
        advance_episode: bool = True,
    ) -> int:
        return infonce_cli._BeliefRolloutRunner.reset_cohort(
            self,
            pool,
            cohort,
            encode_priv=encode_priv,
            skip_compact=skip_compact,
            advance_episode=advance_episode,
        )

    def step_actions(
        self,
        pool: Any,
        cohort: int,
        view: dict[str, Any],
        rng_key: jax.Array,
        *,
        explore: bool,
        opp_rotation: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, jax.Array]:
        del view, explore
        c = int(cohort)
        self._cohort_episode_idx.setdefault((id(pool), c), 0)
        rot = self.cohort_opp_rotation(pool, c) if opp_rotation is None else int(opp_rotation)
        self._last_opp_rotation[(id(pool), c)] = rot
        triple = infonce_cli.resolve_opp_triple(self.n_opps, rot)
        self.history.append((c, rot, triple))
        return (
            np.zeros((self.bc,), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0, 4, 37), dtype=np.float32),
            np.zeros((0, 3, 34), dtype=np.float32),
            rng_key,
        )


def test_persistent_opponent_rotation_constant_over_200_ticks_and_diversifies() -> None:
    """Verify zero mid-kyoku swaps over 200+ ticks and clean cohort/episode diversification."""
    bc = 4
    n_opps = 4
    sharding = jax.sharding.SingleDeviceSharding(jax.devices()[0])

    # 1. Single-cohort 210-tick rollout across two collect calls (spanning old // 64 & // 16 jumps).
    pool_single = _DummyPool(batch_per_cohort=bc, num_cohorts=1)
    runner = _RecordingRunner(bc=bc, n_opps=n_opps)
    init_rot = runner.reset_cohort(pool_single, 0, advance_episode=False)
    assert init_rot == 0

    class _NoRootMext:
        def flat_part4_slices(self, b_h: int, b_o0: int, b_o1: int, b_o2: int) -> dict[str, int]:
            del b_h, b_o0, b_o1, b_o2
            return {}

        def extract_true_worlds_batch(self, sb_list: list[bytes]) -> dict[str, np.ndarray]:
            n = len(sb_list)
            return {
                "worlds_4x37": np.zeros((n, 1, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((n, 1), dtype=np.uint8),
            }

    key = jax.random.PRNGKey(101)
    np_rng = np.random.default_rng(101)

    for offset in (0, 105):
        _assert_raises(
            RuntimeError,
            "Failed to collect any valid InfoNCE roots",
            lambda off=offset: infonce_cli.collect_infonce_roots(
                mext=_NoRootMext(),
                pool=pool_single,
                sp=None,
                runner=runner,  # type: ignore[arg-type]
                encode_chunk_jit=lambda *a: a[1],
                frozen_actor_dev={},
                sharding=sharding,
                encode_chunk_size=4,
                target_roots=1,
                k_neg=3,
                defensive_temp=1.35,
                defensive_frac=0.15,
                b2_logit_bias=0.0,
                np_rng=np_rng,
                rng_key=key,
                explore=True,
                num_cohorts=1,
                batch_per_cohort=bc,
                seed_salt=17,
                tick_offset=off,
                max_ticks=105,
            ),
        )

    assert len(runner.history) == 210
    rots_c0 = [rot for c, rot, _ in runner.history if c == 0]
    triples_c0 = [tri for c, _, tri in runner.history if c == 0]
    assert len(rots_c0) == 210
    assert set(rots_c0) == {0}, f"Opponent rotation changed mid-episode: {set(rots_c0)}"
    assert set(triples_c0) == {(0, 1, 2)}

    # 2. Explicit cohort reset advances episode_idx strictly by +1 and rotates opponent triple.
    rot_ep1 = runner.reset_cohort(pool_single, 0)
    assert rot_ep1 == 1
    assert runner.cohort_episode_idx(pool_single, 0) == 1
    assert infonce_cli.resolve_opp_triple(n_opps, rot_ep1) == (1, 2, 3)

    rot_ep2 = runner.reset_cohort(pool_single, 0)
    assert rot_ep2 == 2
    assert infonce_cli.resolve_opp_triple(n_opps, rot_ep2) == (2, 3, 0)

    # 3. Multi-cohort pool diversifies across cohorts while keeping each cohort strictly constant.
    num_cohorts = 4
    pool_multi = _DummyPool(batch_per_cohort=bc, num_cohorts=num_cohorts)
    runner_m = _RecordingRunner(bc=bc, n_opps=n_opps)
    for c in range(num_cohorts):
        assert runner_m.reset_cohort(pool_multi, c, advance_episode=False) == c

    _assert_raises(
        RuntimeError,
        "Failed to collect any valid InfoNCE roots",
        lambda: infonce_cli.collect_infonce_roots(
            mext=_NoRootMext(),
            pool=pool_multi,
            sp=None,
            runner=runner_m,  # type: ignore[arg-type]
            encode_chunk_jit=lambda *a: a[1],
            frozen_actor_dev={},
            sharding=sharding,
            encode_chunk_size=4,
            target_roots=1,
            k_neg=3,
            defensive_temp=1.35,
            defensive_frac=0.15,
            b2_logit_bias=0.0,
            np_rng=np_rng,
            rng_key=key,
            explore=True,
            num_cohorts=num_cohorts,
            batch_per_cohort=bc,
            seed_salt=29,
            tick_offset=0,
            max_ticks=800,
        ),
    )

    assert len(runner_m.history) == 800
    seen_opps: set[int] = set()
    for c in range(num_cohorts):
        c_rots = [rot for cc, rot, _ in runner_m.history if cc == c]
        c_triples = [tri for cc, _, tri in runner_m.history if cc == c]
        assert len(c_rots) == 200
        assert set(c_rots) == {c}, f"Cohort {c} rotated mid-episode: {set(c_rots)}"
        assert set(c_triples) == {infonce_cli.resolve_opp_triple(n_opps, c)}
        seen_opps.update(c_triples[0])
    assert seen_opps == {0, 1, 2, 3}

    # Resetting cohort 1 advances ONLY cohort 1, leaving cohorts 0, 2, 3 untouched.
    assert runner_m.reset_cohort(pool_multi, 1) == 2
    assert runner_m.cohort_opp_rotation(pool_multi, 0) == 0
    assert runner_m.cohort_opp_rotation(pool_multi, 1) == 2
    assert runner_m.cohort_opp_rotation(pool_multi, 2) == 2
    assert runner_m.cohort_opp_rotation(pool_multi, 3) == 3

    # 4. Real `_BeliefRolloutRunner` instance uses persistent cohort rotation without swaps.
    tiny_cfg = V72ModelConfig(preset="tiny", width=32, depth=1, heads=1, ff_dim=64)
    opp_tags = ["opp0", "opp1", "opp2", "opp3"]
    real_runner = infonce_cli._BeliefRolloutRunner(
        mext=_NoRootMext(),
        actor_cfg=tiny_cfg,
        hero_params_dev={},
        opp_cfgs=[tiny_cfg] * 4,
        opp_inf_list=opp_tags,
        rollout_ops={},
        batch_per_cohort=bc,
        mixed_table_frac=1.0,
        temp_explore=0.0,
        temp_explore_frac=0.0,
        sharding=sharding,
        is_cpu=True,
    )
    called_opps: list[tuple[str, ...]] = []

    def _fake_selfplay_jit(*args: Any, **kwargs: Any) -> tuple[Any, Any, Any, Any]:
        del kwargs
        return (
            jnp.zeros((bc,), dtype=jnp.int32),
            jnp.zeros((bc, 4, 37), dtype=jnp.float32),
            jnp.zeros((bc, 3, 34), dtype=jnp.float32),
            args[6],
        )

    def _fake_opp_full_jit(o_inf: Any, *args: Any) -> jax.Array:
        del args
        step_tags.append(str(o_inf))
        return jnp.zeros((bc,), dtype=jnp.int32)

    real_runner._selfplay_jit = _fake_selfplay_jit  # type: ignore[assignment]
    real_runner._get_opp_full_jit = lambda _cfg: _fake_opp_full_jit  # type: ignore[assignment]

    pool_real = _DummyPool(batch_per_cohort=bc, num_cohorts=2)
    real_runner.reset_cohort(pool_real, 0, advance_episode=False)
    for _ in range(200):
        step_tags: list[str] = []
        _, _, _, _, key = real_runner.step_actions(
            pool_real, 0, pool_real.views(0), key, explore=False
        )
        called_opps.append(tuple(step_tags))
    # Per-lane persistent assignment stays identical across all 200 ticks (zero mid-hanchan swaps).
    assert len(set(called_opps)) == 1
    assert len(called_opps[0]) >= 1

    # Resetting cohort 0 advances opp_rotation 0 -> 1, rotating every active opponent index +1 mod 4
    # (loop calls active opponents in ascending opponent-index order).
    real_runner.reset_cohort(pool_real, 0)
    step_tags = []
    _, _, _, _, key = real_runner.step_actions(pool_real, 0, pool_real.views(0), key, explore=False)
    expected_shifted = tuple(sorted(f"opp{(int(t[3:]) + 1) % 4}" for t in called_opps[0]))
    assert tuple(step_tags) == expected_shifted


def test_constructive_tenpai_kwarg_forwarding_cli_and_metadata(
    tmp_path: Path | None = None,
) -> None:
    """Verify `constructive_tenpai` kwarg omission/forwarding, CLI defaults, and metadata."""
    g_n, k_w = 2, 4
    b1 = np.full((g_n, 4, 37), 0.25, dtype=np.float32)
    b2 = np.full((g_n, 3, 34), 0.1, dtype=np.float32)
    gb = np.zeros((g_n, 3, 34), dtype=np.uint8)
    sb = [b"s0", b"s1"]

    recorded_kwargs: list[dict[str, Any]] = []

    class _ModernMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, state_bytes_list: list[bytes], **kwargs: Any
        ) -> dict[str, np.ndarray]:
            del sp, state_bytes_list
            recorded_kwargs.append(dict(kwargs))
            return {
                "worlds_4x37": np.zeros((g_n, k_w, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g_n, k_w), dtype=np.uint8),
            }

    # 1. Default (`constructive_tenpai=False`) MUST omit the kwarg for older builds/mocks.
    infonce_cli.sample_worlds_batch_b1b2(
        _ModernMext(),
        None,
        sb,
        b1_probs=b1,
        b2_wait_probs=b2,
        genbutsu_3x34=gb,
        k_worlds=k_w,
        seed=7,
        defensive_temp=1.35,
        defensive_count=1,
        b2_logit_bias=-math.log(4.0),
        constructive_tenpai=False,
    )
    assert len(recorded_kwargs) == 1
    assert "constructive_tenpai" not in recorded_kwargs[0]
    assert recorded_kwargs[0]["enable_non_riichi_shanten_match"] is True

    # 2. Enabled (`constructive_tenpai=True`) MUST forward `constructive_tenpai=True`.
    infonce_cli.sample_worlds_batch_b1b2(
        _ModernMext(),
        None,
        sb,
        b1_probs=b1,
        b2_wait_probs=b2,
        genbutsu_3x34=gb,
        k_worlds=k_w,
        seed=8,
        defensive_temp=1.35,
        defensive_count=1,
        b2_logit_bias=-math.log(4.0),
        constructive_tenpai=True,
    )
    assert len(recorded_kwargs) == 2
    assert recorded_kwargs[1].get("constructive_tenpai") is True
    assert "b2_is_nwm" not in recorded_kwargs[1]

    # 2b. Enabled (`b2_is_nwm=True`) MUST forward `b2_is_nwm=True` and force `b2_logit_bias=0.0`.
    infonce_cli.sample_worlds_batch_b1b2(
        _ModernMext(),
        None,
        sb,
        b1_probs=b1,
        b2_wait_probs=b2,
        genbutsu_3x34=gb,
        k_worlds=k_w,
        seed=88,
        defensive_temp=1.35,
        defensive_count=1,
        b2_logit_bias=-math.log(4.0),
        b2_is_nwm=True,
    )
    assert len(recorded_kwargs) == 3
    assert recorded_kwargs[2].get("b2_is_nwm") is True
    assert recorded_kwargs[2].get("b2_logit_bias") == 0.0

    # 3. Legacy build without `constructive_tenpai` / `b2_logit_bias`: works for False, fails loud for True.
    legacy_calls = 0

    class _LegacyMext:
        def sample_conserved_worlds_b1_b2_batch(
            self,
            sp: Any,
            state_bytes_list: list[bytes],
            *,
            b1_probs: np.ndarray,
            b2_wait_probs: np.ndarray,
            K: int,
            seed: int,
            defensive_temp: float,
            defensive_count: int,
            genbutsu_3x34: np.ndarray,
        ) -> dict[str, np.ndarray]:
            nonlocal legacy_calls
            del sp, state_bytes_list, b1_probs, b2_wait_probs, seed
            del defensive_temp, defensive_count, genbutsu_3x34
            legacy_calls += 1
            return {
                "worlds_4x37": np.zeros((g_n, K, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g_n, K), dtype=np.uint8),
            }

    w_leg, wv_leg = infonce_cli.sample_worlds_batch_b1b2(
        _LegacyMext(),
        None,
        sb,
        b1_probs=b1,
        b2_wait_probs=b2,
        genbutsu_3x34=gb,
        k_worlds=k_w,
        seed=9,
        defensive_temp=1.35,
        defensive_count=1,
        b2_logit_bias=-math.log(4.0),
        constructive_tenpai=False,
    )
    assert legacy_calls == 1
    assert w_leg.shape == (g_n, k_w, 4, 37) and wv_leg.shape == (g_n, k_w)

    _assert_raises(
        TypeError,
        "",
        lambda: infonce_cli.sample_worlds_batch_b1b2(
            _LegacyMext(),
            None,
            sb,
            b1_probs=b1,
            b2_wait_probs=b2,
            genbutsu_3x34=gb,
            k_worlds=k_w,
            seed=10,
            defensive_temp=1.35,
            defensive_count=1,
            b2_logit_bias=-math.log(4.0),
            constructive_tenpai=True,
        ),
    )

    # 3b. End-to-end forwarding through `collect_infonce_roots` -> `_finalize_root_chunk`.
    collect_kwargs: list[dict[str, Any]] = []

    class _CollectSpyMext:
        def extract_true_worlds_batch(self, sb_list: list[bytes]) -> dict[str, np.ndarray]:
            n = len(sb_list)
            w = np.zeros((n, 1, 4, 37), dtype=np.uint8)
            w[:, 0, 0, 0] = 1
            return {
                "worlds_4x37": w,
                "world_valid": np.ones((n, 1), dtype=np.uint8),
            }

        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, state_bytes_list: list[bytes], **kwargs: Any
        ) -> dict[str, np.ndarray]:
            del sp
            collect_kwargs.append(dict(kwargs))
            n = len(state_bytes_list)
            k = int(kwargs["K"])
            w = np.zeros((n, k, 4, 37), dtype=np.uint8)
            w[:, :, 0, 1] = 1
            return {
                "worlds_4x37": w,
                "world_valid": np.ones((n, k), dtype=np.uint8),
            }

    class _HeroRunner(_RecordingRunner):
        def step_actions(
            self,
            pool: Any,
            cohort: int,
            view: dict[str, Any],
            rng_key: jax.Array,
            *,
            explore: bool,
            opp_rotation: int | None = None,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, jax.Array]:
            ch, _, _, _, key_out = super().step_actions(
                pool, cohort, view, rng_key, explore=explore, opp_rotation=opp_rotation
            )
            return (
                ch,
                np.arange(self.bc, dtype=np.int32),
                np.full((self.bc, 4, 37), 0.25, dtype=np.float32),
                np.full((self.bc, 3, 34), 0.1, dtype=np.float32),
                key_out,
            )

    sharding = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    for ct_flag in (False, True):
        pool_ct = _DummyPool(batch_per_cohort=2, num_cohorts=1)
        runner_ct = _HeroRunner(bc=2, n_opps=4)
        runner_ct.reset_cohort(pool_ct, 0, advance_episode=False)
        infonce_cli.collect_infonce_roots(
            mext=_CollectSpyMext(),
            pool=pool_ct,
            sp=None,
            runner=runner_ct,  # type: ignore[arg-type]
            encode_chunk_jit=lambda _a, tok, _e, _l: jnp.zeros(
                (tok.shape[0], SEQ_LEN, 32), dtype=jnp.uint16
            ),
            frozen_actor_dev={},
            sharding=sharding,
            encode_chunk_size=2,
            target_roots=2,
            k_neg=3,
            defensive_temp=1.35,
            defensive_frac=0.15,
            b2_logit_bias=0.0,
            np_rng=np.random.default_rng(77),
            rng_key=jax.random.PRNGKey(77),
            explore=False,
            num_cohorts=1,
            batch_per_cohort=2,
            seed_salt=77,
            constructive_tenpai=ct_flag,
        )
    assert len(collect_kwargs) == 2
    assert "constructive_tenpai" not in collect_kwargs[0]
    assert collect_kwargs[1].get("constructive_tenpai") is True

    # 4. CLI parser check (default False, flag sets True).
    ap = infonce_cli.build_arg_parser()
    args_default = ap.parse_args(["--actor-ckpt", "a.st", "--out-ckpt", "o.st"])
    assert args_default.constructive_tenpai is False
    args_enabled = ap.parse_args(
        ["--actor-ckpt", "a.st", "--out-ckpt", "o.st", "--constructive-tenpai"]
    )
    assert args_enabled.constructive_tenpai is True

    # 5. Safetensors metadata persistence for `constructive_tenpai` & `safebayes_residual_eta`.
    cfg = InfoNCERescorerConfig(actor_width=32, width=32, depth=1, heads=2, ff_dim=64, dropout=0.2)
    params = init_infonce_rescorer_params(cfg, jax.random.PRNGKey(303))

    def _check_meta(root: Path) -> None:
        p_def = root / "rescorer_default.safetensors"
        save_infonce_rescorer(p_def, params, cfg)
        _, cfg_def, meta_def = load_infonce_rescorer(p_def)
        assert cfg_def == cfg
        assert meta_def["constructive_tenpai"] == "false"
        assert meta_def["safebayes_residual_eta"] == "0.0"

        p_ct = root / "rescorer_ct.safetensors"
        save_infonce_rescorer(
            p_ct, params, cfg, constructive_tenpai=True, safebayes_residual_eta=0.5
        )
        _, cfg_ct, meta_ct = load_infonce_rescorer(p_ct)
        assert cfg_ct == cfg
        assert meta_ct["constructive_tenpai"] == "true"
        assert meta_ct["safebayes_residual_eta"] == "0.5"

        p_meta = root / "rescorer_from_meta.safetensors"
        save_infonce_rescorer(
            p_meta,
            params,
            cfg,
            meta={"constructive_tenpai": "true", "safebayes_residual_eta": "0.25"},
        )
        _, _, meta_m = load_infonce_rescorer(p_meta)
        assert meta_m["constructive_tenpai"] == "true"
        assert meta_m["safebayes_residual_eta"] == "0.25"

        _assert_raises(
            ValueError,
            "safebayes_residual_eta",
            lambda: save_infonce_rescorer(
                root / "rescorer_nan.safetensors",
                params,
                cfg,
                safebayes_residual_eta=float("nan"),
            ),
        )

    if tmp_path is not None:
        _check_meta(tmp_path)
    else:
        with tempfile.TemporaryDirectory() as td:
            _check_meta(Path(td))


def test_score_offset_residual_safebayes_hook_and_zero_double_counting() -> None:
    """Verify `score_offset` exact logit shift, zero offset grad, and `r_theta -> 0` convergence."""
    rng = np.random.default_rng(2026)

    # 1. Exact logit shift: loss(r, offset=off) == loss(r + off, offset=0) to < 1e-6.
    r = jnp.asarray(rng.normal(0.0, 0.8, size=(8, 12)), dtype=jnp.float32)
    off = jnp.asarray(rng.normal(0.0, 1.5, size=(8, 12)), dtype=jnp.float32)
    wv = jnp.ones((8, 12), dtype=jnp.bool_)
    wv = wv.at[1, 11].set(False)

    loss_with_off, m_with_off = infonce_loss_and_metrics(
        r, score_offset=off, world_valid=wv, label_smoothing=0.0
    )
    loss_shifted, m_shifted = infonce_loss_and_metrics(
        r + off, score_offset=None, world_valid=wv, label_smoothing=0.0
    )
    assert abs(float(loss_with_off) - float(loss_shifted)) < 1.0e-6
    for k in ("top1", "top5", "top16", "mean_true_rank", "ess_frac", "score_std"):
        assert abs(float(m_with_off[k]) - float(m_shifted[k])) < 1.0e-6, f"Metric {k!r} mismatch"

    loss_none, _ = infonce_loss_and_metrics(r, score_offset=None, label_smoothing=0.0)
    loss_zero, _ = infonce_loss_and_metrics(r, score_offset=jnp.zeros_like(r), label_smoothing=0.0)
    assert abs(float(loss_none) - float(loss_zero)) < 1.0e-6

    _assert_raises(
        ValueError,
        "score_offset shape",
        lambda: infonce_loss_and_metrics(r, score_offset=jnp.zeros((8, 11), dtype=jnp.float32)),
    )
    # Theorem #10 guard: non-None score_offset forbids non-zero label_smoothing.
    _assert_raises(
        ValueError,
        "label_smoothing == 0.0",
        lambda: infonce_loss_and_metrics(r, score_offset=off, world_valid=wv, label_smoothing=0.02),
    )

    # Theorem #11 gauge lock: center_residual=True removes arbitrary per-row shifts over cand_ok.
    row_shift = jnp.asarray(np.linspace(-5.0, 9.0, 8), dtype=jnp.float32)[:, None]
    loss_c0, m_c0 = infonce_loss_and_metrics(
        r, score_offset=off, world_valid=wv, label_smoothing=0.0, center_residual=True
    )
    loss_c1, m_c1 = infonce_loss_and_metrics(
        r + row_shift, score_offset=off, world_valid=wv, label_smoothing=0.0, center_residual=True
    )
    assert abs(float(loss_c0) - float(loss_with_off)) < 1.0e-6
    assert abs(float(loss_c1) - float(loss_c0)) < 1.0e-6
    for k in ("score_true_mean", "score_neg_mean", "score_std", "top1", "ess_frac"):
        assert abs(float(m_c1[k]) - float(m_c0[k])) < 1.0e-5, f"Gauge drift on {k!r}"
    # Without score_offset, centered scores have exact zero mean across cand_ok.
    _, m_zero_mean = infonce_loss_and_metrics(
        r + row_shift, score_offset=None, label_smoothing=0.0, center_residual=True
    )
    mean_all_cand = (
        float(m_zero_mean["score_true_mean"]) + 11.0 * float(m_zero_mean["score_neg_mean"])
    ) / 12.0
    assert abs(mean_all_cand) < 1.0e-5, f"Centered residual mean drifted: {mean_all_cand}"

    # 2. Zero gradient through `score_offset`; finite non-zero gradients on `r_theta` only.
    cfg = InfoNCERescorerConfig(actor_width=32, width=32, depth=1, heads=2, ff_dim=64, dropout=0.0)
    params = init_infonce_rescorer_params(cfg, jax.random.PRNGKey(404))
    enc = jnp.asarray(rng.normal(0.0, 0.3, size=(4, SEQ_LEN, 32)), dtype=jnp.bfloat16)
    worlds = jnp.asarray(rng.integers(0, 3, size=(4, 6, 4, 37)), dtype=jnp.uint8)
    worlds = worlds.at[:, 1:, 0, 0].set((worlds[:, 0:1, 0, 0] + jnp.uint8(1)) % jnp.uint8(4))
    off_small = jnp.asarray(rng.normal(0.0, 1.0, size=(4, 6)), dtype=jnp.float32)

    def _loss_p_and_off(p: dict[str, jax.Array], so: jax.Array) -> jax.Array:
        sc = score_worlds(p, cfg, enc, worlds, dropout_rate=0.0)
        loss_v, _ = infonce_loss_and_metrics(sc, score_offset=so, label_smoothing=0.0)
        return loss_v

    g_params, g_off = jax.grad(_loss_p_and_off, argnums=(0, 1))(params, off_small)
    assert np.array_equal(np.asarray(g_off), np.zeros_like(np.asarray(off_small))), (
        "Gradient leaked into score_offset!"
    )
    nonzero_leaves = 0
    for k, g in g_params.items():
        assert bool(jnp.all(jnp.isfinite(g))), f"Non-finite gradient in {k!r}"
        if float(jnp.max(jnp.abs(g))) > 0.0:
            nonzero_leaves += 1
    assert nonzero_leaves >= len(g_params) - 1

    # Verify infonce_train_step loss matches direct score_worlds + score_offset to < 1e-6.
    opt_check = init_infonce_opt_state(params)
    sc_ref = score_worlds(params, cfg, enc, worlds, dropout_rate=0.0)
    loss_ref, _ = infonce_loss_and_metrics(sc_ref + off_small, label_smoothing=0.0)
    _, _, step_m = infonce_train_step(
        params,
        opt_check,
        cfg,
        enc,
        worlds,
        score_offset=off_small,
        lr=jnp.float32(1.0e-3),
        dropout_rate=0.0,
        label_smoothing=0.0,
        wd=0.01,
    )
    assert abs(float(step_m["nce_loss"]) - float(loss_ref)) < 1.0e-6
    assert float(step_m["nonfinite"]) == 0.0
    assert math.isfinite(float(step_m["grad_norm"])) and float(step_m["grad_norm"]) > 0.0

    # 3. Exact log-density-ratio test: converges `r_theta -> 0` (proving zero double-counting).
    # Construct an exact zero-variance 2-world distribution (p(A)=0.85, p(B)=0.15, q(A)=q(B)=0.5):
    # exact log-density ratio gap is log((0.85/0.5)/(0.15/0.5)) = log(17/3) ~= 1.734601.
    w_a = np.zeros((4, 37), dtype=np.uint8)
    w_a[:3, 0:9] = 2
    w_a[3, 9:27] = 1
    w_b = np.zeros((4, 37), dtype=np.uint8)
    w_b[:3, 18:27] = 2
    w_b[3, 0:18] = 1

    n_a, n_b = 17, 3
    g_tot = n_a + n_b
    worlds_ratio = np.zeros((g_tot, 2, 4, 37), dtype=np.uint8)
    worlds_ratio[:n_a, 0] = w_a
    worlds_ratio[:n_a, 1] = w_b
    worlds_ratio[n_a:, 0] = w_b
    worlds_ratio[n_a:, 1] = w_a
    worlds_ratio_j = jnp.asarray(worlds_ratio, dtype=jnp.uint8)

    enc_base = rng.normal(0.0, 0.3, size=(1, SEQ_LEN, 32)).astype(np.float32)
    enc_ratio_j = jnp.asarray(np.repeat(enc_base, g_tot, axis=0), dtype=jnp.bfloat16)

    log_r_a = math.log(0.85 / 0.5)
    log_r_b = math.log(0.15 / 0.5)
    exact_gap = log_r_a - log_r_b
    exact_off = np.zeros((g_tot, 2), dtype=np.float32)
    exact_off[:n_a, 0] = log_r_a
    exact_off[:n_a, 1] = log_r_b
    exact_off[n_a:, 0] = log_r_b
    exact_off[n_a:, 1] = log_r_a
    exact_off_j = jnp.asarray(exact_off, dtype=jnp.float32)

    probe_worlds_j = jnp.asarray(np.stack([w_a, w_b], axis=0)[None, :, :, :], dtype=jnp.uint8)
    probe_enc_j = jnp.asarray(enc_base, dtype=jnp.bfloat16)

    # Phase A: train WITHOUT score_offset -> r_theta learns full log-density ratio (~+1.735).
    p_train = init_infonce_rescorer_params(cfg, jax.random.PRNGKey(505))
    opt_train = init_infonce_opt_state(p_train)

    @jax.jit
    def _step_no_off(
        p: dict[str, jax.Array], opt: Any, lr_v: jax.Array
    ) -> tuple[dict[str, jax.Array], Any, dict[str, jax.Array]]:
        return infonce_train_step(
            p,
            opt,
            cfg,
            enc_ratio_j,
            worlds_ratio_j,
            score_offset=None,
            lr=lr_v,
            dropout_rate=0.0,
            label_smoothing=0.0,
            wd=0.0,
        )

    for _ in range(80):
        p_train, opt_train, m_no = _step_no_off(p_train, opt_train, jnp.float32(5.0e-3))
        assert float(m_no["nonfinite"]) == 0.0

    sc_no_off = np.asarray(
        score_worlds(p_train, cfg, probe_enc_j, probe_worlds_j, dropout_rate=0.0)
    )
    gap_no_off = float(sc_no_off[0, 0] - sc_no_off[0, 1])
    assert abs(gap_no_off - exact_gap) < 0.1, (
        f"Without offset, expected r(A)-r(B) ~= {exact_gap:.3f}, got {gap_no_off:.3f}"
    )

    # Phase B: starting from those pre-trained weights (initially double-counting by 2x!),
    # optimize WITH exact `score_offset = log(p/q)` -> residual `r_theta` must collapse to 0!
    opt_res = init_infonce_opt_state(p_train)

    @jax.jit
    def _step_with_off(
        p: dict[str, jax.Array], opt: Any, lr_v: jax.Array
    ) -> tuple[dict[str, jax.Array], Any, dict[str, jax.Array]]:
        return infonce_train_step(
            p,
            opt,
            cfg,
            enc_ratio_j,
            worlds_ratio_j,
            score_offset=exact_off_j,
            lr=lr_v,
            dropout_rate=0.0,
            label_smoothing=0.0,
            wd=0.05,
        )

    for step_i in range(120):
        lr_i = 5.0e-3 if step_i < 80 else 1.0e-3
        p_train, opt_res, m_res = _step_with_off(p_train, opt_res, jnp.float32(lr_i))
        assert float(m_res["nonfinite"]) == 0.0

    sc_res = np.asarray(score_worlds(p_train, cfg, probe_enc_j, probe_worlds_j, dropout_rate=0.0))
    residual_gap = float(sc_res[0, 0] - sc_res[0, 1])
    residual_max_abs = float(np.max(np.abs(sc_res)))
    assert abs(residual_gap) < 0.05, (
        f"Residual gap failed to converge to 0 (double-counting!): {residual_gap:.4f}"
    )
    assert residual_max_abs < 0.1, (
        f"Residual scores failed to decay toward 0: sc_res={sc_res.tolist()}"
    )
    total_gap = (log_r_a + float(sc_res[0, 0])) - (log_r_b + float(sc_res[0, 1]))
    assert abs(total_gap - exact_gap) < 0.05, (
        f"Total s_total gap deviated from exact ratio: {total_gap:.4f} vs {exact_gap:.4f}"
    )


def test_wave69b_wire_v8_infonce_save_unpack_and_cli(
    tmp_path: Path | None = None,
) -> None:
    """Verify `wire_version=8` (`v6_ext16`) save/load metadata, flat_part4 unpack, view put & CLI."""
    cfg = InfoNCERescorerConfig(actor_width=32, width=32, depth=1, heads=2, ff_dim=64, dropout=0.2)
    params = init_infonce_rescorer_params(cfg, jax.random.PRNGKey(6908))

    def _check_save_roundtrip(root: Path) -> None:
        p_v8 = root / "rescorer_v8.safetensors"
        save_infonce_rescorer(p_v8, params, cfg, wire_version=WIRE_VERSION_V8)
        _, cfg_v8, meta_v8 = load_infonce_rescorer(p_v8)
        assert cfg_v8 == cfg
        assert meta_v8["wire_version"] == str(WIRE_VERSION_V8)
        assert meta_v8["max_events"] == str(MAX_EVENTS_V72)

        p_v8_meta = root / "rescorer_v8_meta.safetensors"
        save_infonce_rescorer(p_v8_meta, params, cfg, meta={"wire_version": str(WIRE_VERSION_V8)})
        _, _, meta_v8_m = load_infonce_rescorer(p_v8_meta)
        assert meta_v8_m["wire_version"] == str(WIRE_VERSION_V8)
        assert meta_v8_m["max_events"] == str(MAX_EVENTS_V72)

        p_v7 = root / "rescorer_v7.safetensors"
        save_infonce_rescorer(p_v7, params, cfg, wire_version=WIRE_VERSION_V73)
        _, _, meta_v7 = load_infonce_rescorer(p_v7)
        assert meta_v7["wire_version"] == str(WIRE_VERSION_V73)
        assert meta_v7["max_events"] == str(MAX_EVENTS_V73)

        _assert_raises(
            ValueError,
            "Unsupported wire_version",
            lambda: save_infonce_rescorer(
                root / "rescorer_bad.safetensors", params, cfg, wire_version=9
            ),
        )

    if tmp_path is not None:
        _check_save_roundtrip(tmp_path)
    else:
        with tempfile.TemporaryDirectory() as td:
            _check_save_roundtrip(Path(td))

    # Build a synthetic wire_version=8 flat_part4 buffer (tok_ext present, NO *_cand_feat keys, max_ev=72).
    bs = (2, 1, 0, 1)
    prefixes = ("h", "o0", "o1", "o2")
    slices: dict[str, tuple[int, int]] = {}
    chunks: list[np.ndarray] = []
    cur = 0
    expected_ext: dict[str, np.ndarray] = {}
    expected_ev: dict[str, np.ndarray] = {}
    meta_vals: list[int] = []
    for idx, (b_k, pfx) in enumerate(zip(bs, prefixes)):
        if b_k == 0:
            continue
        tok_u16 = np.full((b_k, SEQ_LEN, PUBLIC_WIRE_WIDTH), idx + 1, dtype=np.uint16)
        tok_u32 = tok_u16.view(np.uint32).reshape(-1)
        slices[f"{pfx}_tok"] = (cur, cur + tok_u32.size)
        chunks.append(tok_u32)
        cur += tok_u32.size

        ev_u32 = np.arange(b_k * MAX_EVENTS_V72, dtype=np.uint32).reshape(
            b_k, MAX_EVENTS_V72
        ) + np.uint32(1000 * (idx + 1))
        expected_ev[pfx] = ev_u32
        slices[f"{pfx}_ev"] = (cur, cur + ev_u32.size)
        chunks.append(ev_u32.reshape(-1))
        cur += ev_u32.size

        desc_i8 = np.full((b_k, 32, 16), idx + 2, dtype=np.int8)
        desc_u32 = desc_i8.view(np.uint32).reshape(-1)
        slices[f"{pfx}_desc"] = (cur, cur + desc_u32.size)
        chunks.append(desc_u32)
        cur += desc_u32.size

        ext_u16 = np.arange(b_k * SEQ_LEN * TOK_EXT_COLS_V8, dtype=np.uint16).reshape(
            b_k, SEQ_LEN, TOK_EXT_COLS_V8
        ) + np.uint16(100 * (idx + 1))
        expected_ext[pfx] = ext_u16
        ext_u32 = ext_u16.view(np.uint32).reshape(-1)
        slices[f"{pfx}_tok_ext"] = (cur, cur + ext_u32.size)
        chunks.append(ext_u32)
        cur += ext_u32.size

        meta_vals.extend([10 + idx] * b_k)
        meta_vals.extend([5 + idx] * b_k)

    meta_u32 = np.asarray(meta_vals, dtype=np.int32).view(np.uint32)
    slices["meta"] = (cur, cur + meta_u32.size)
    chunks.append(meta_u32)
    flat_u32 = jnp.asarray(np.concatenate(chunks, axis=0), dtype=jnp.uint32)

    assert all("cand_feat" not in k for k in slices)
    unpacked = infonce_cli._unpack_flat_part4(flat_u32, bs, slices, wire_version=WIRE_VERSION_V8)
    for idx, (b_k, pfx, bk) in enumerate(zip(bs, prefixes, unpacked)):
        tok_k, ev_k, el_k, desc_k, lc_k, tok_ext_k, cand_feat_k = bk
        assert tok_k.shape == (b_k, SEQ_LEN, PUBLIC_WIRE_WIDTH)
        assert ev_k.shape == (b_k, MAX_EVENTS_V72)
        assert desc_k.shape == (b_k, 32, 16)
        assert tok_ext_k is not None
        assert tok_ext_k.shape == (b_k, SEQ_LEN, TOK_EXT_COLS_V8)
        assert cand_feat_k is None
        if b_k > 0:
            assert np.array_equal(np.asarray(ev_k), expected_ev[pfx])
            assert np.array_equal(np.asarray(tok_ext_k), expected_ext[pfx])
            assert np.array_equal(np.asarray(el_k), np.full((b_k,), 10 + idx, dtype=np.int32))
            assert np.array_equal(np.asarray(lc_k), np.full((b_k,), 5 + idx, dtype=np.int32))

    # Verify `_BeliefRolloutRunner._put_full_view` stages `tok_ext_u16` and skips `cand_feat_u16` on v8.
    sharding = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    v8_cfg = V72ModelConfig(
        preset="tiny", width=32, depth=1, heads=1, ff_dim=64, wire_version=WIRE_VERSION_V8
    )
    runner_v8 = infonce_cli._BeliefRolloutRunner(
        mext=None,
        actor_cfg=v8_cfg,
        hero_params_dev={},
        opp_cfgs=[],
        opp_inf_list=[],
        rollout_ops={},
        batch_per_cohort=2,
        mixed_table_frac=0.0,
        temp_explore=0.0,
        temp_explore_frac=0.0,
        sharding=sharding,
        is_cpu=True,
    )
    ext_view = np.arange(2 * SEQ_LEN * TOK_EXT_COLS_V8, dtype=np.uint16).reshape(
        2, SEQ_LEN, TOK_EXT_COLS_V8
    )
    v8_view: dict[str, Any] = {
        "tok_pub_pad128_u16": np.zeros((2, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16),
        "tok_ext_u16": ext_view,
        "events_u32": np.zeros((2, MAX_EVENTS_V72), dtype=np.uint32),
        "event_lens": np.ones((2,), dtype=np.int32),
        "desc_bk": np.zeros((2, 32, 16), dtype=np.int8),
        "legal_counts": np.full((2,), 2, dtype=np.int32),
    }
    _, ev_d, _, _, _, tok_ext_d, cand_feat_d = runner_v8._put_full_view(v8_view)
    assert ev_d.shape == (2, MAX_EVENTS_V72)
    assert tok_ext_d is not None and np.array_equal(np.asarray(tok_ext_d), ext_view)
    assert cand_feat_d is None

    # Verify CLI parser accepts `--wire-version 8`.
    ap = infonce_cli.build_arg_parser()
    parsed = ap.parse_args(["--actor-ckpt", "a.st", "--out-ckpt", "o.st", "--wire-version", "8"])
    assert parsed.wire_version == WIRE_VERSION_V8


def main() -> int:
    for fn in (
        test_persistent_opponent_rotation_constant_over_200_ticks_and_diversifies,
        test_constructive_tenpai_kwarg_forwarding_cli_and_metadata,
        test_score_offset_residual_safebayes_hook_and_zero_double_counting,
        test_wave69b_wire_v8_infonce_save_unpack_and_cli,
    ):
        fn()
        print(f"PASS: {fn.__name__}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
