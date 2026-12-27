"""Unit and end-to-end mock tests for dual-cohort tail merging in `eval_ext_tpu.py`.

Covers:
1. `merge_alive_cap` resolution: 256 in 0-ply (and non-merged selectors) vs
   `min(2 * buckets[-1], 2 * cohort_batch, 2 * cohort_b)` in search mode with
   `select_merged_cohort_actions` (e.g. `2048` at `cohort_b=1024, max_bucket=1024`),
   while `_can_merge_hero_counts` and `_can_merge_opp_preps` strictly enforce
   `<= max_bucket` so zero new XLA bucket traces can ever be triggered.
2. Non-sticky fallback on transient `n_opp0 + n_opp1 > buckets[-1]` spikes vs permanent
   disable on structural opponent key incompatibility.
3. Safe `n_hero0 + n_hero1 <= buckets[-1]` guard on both lockstep entry and continuation
   with automatic resume once hero counts fit again.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

from hydra3_tpu.config import V72ModelConfig  # noqa: E402
from hydra3_tpu.ext import eval_ext_tpu as ext_mod  # noqa: E402


def _make_mortal_prep(
    cohort: int,
    tick: int,
    *,
    b_s: int,
    n_alive: int,
    n_hero: int,
    n_opp: int,
    drop_opp_mask: bool = False,
    unpacked_mortal: bool = False,
) -> dict[str, Any]:
    tok = np.zeros((b_s, 39, 128), dtype=np.uint16)
    for i in range(n_hero):
        tok[i, 0, 0] = np.uint16(((cohort + 1) * 97 + tick * 13 + i + 1) & 0xFFFF)
    prep: dict[str, Any] = {
        "cohort_done": False,
        "n_alive": int(n_alive),
        "n_hero": int(n_hero),
        "n_opp": int(n_opp),
        "b_hero": int(b_s),
        "b_opp": int(b_s),
        "hero_tok_pad128_u16": tok,
        "hero_events_u32": np.zeros((b_s, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((b_s,), dtype=np.int32),
        "hero_desc_bk": np.full((b_s, 32, 16), -1, dtype=np.int8),
        "hero_legal_counts": np.full((b_s,), 4, dtype=np.int32),
    }
    if n_opp > 0:
        if unpacked_mortal:
            obs = np.zeros((b_s, 34, 4), dtype=np.float32)
            for i in range(n_opp):
                obs[i, 0, 0] = float((cohort + 1) * 31 + tick * 7 + i)
            prep["opp_obs"] = obs
        else:
            ob = np.zeros((b_s, 34, 15), dtype=np.uint32)
            oc = np.zeros((b_s, 34, 14), dtype=np.float32)
            for i in range(n_opp):
                ob[i, 0, 0] = np.uint32((cohort + 1) * 31 + tick * 7 + i)
            prep["opp_obs_bin"] = ob
            prep["opp_obs_cont"] = oc
        if not drop_opp_mask:
            prep["opp_mask46"] = np.ones((b_s, 46), dtype=np.uint8)
    return prep


def _make_v72_prep(
    cohort: int,
    tick: int,
    *,
    b_s: int,
    n_alive: int,
    n_hero: int,
    n_opp: int,
    drop_opp_key: str | None = None,
) -> dict[str, Any]:
    tok = np.zeros((b_s, 39, 128), dtype=np.uint16)
    for i in range(n_hero):
        tok[i, 0, 0] = np.uint16(((cohort + 1) * 89 + tick * 11 + i + 1) & 0xFFFF)
    prep: dict[str, Any] = {
        "cohort_done": False,
        "n_alive": int(n_alive),
        "n_hero": int(n_hero),
        "n_opp": int(n_opp),
        "b_hero": int(b_s),
        "b_opp": int(b_s),
        "hero_tok_pad128_u16": tok,
        "hero_events_u32": np.zeros((b_s, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((b_s,), dtype=np.int32),
        "hero_desc_bk": np.full((b_s, 32, 16), -1, dtype=np.int8),
        "hero_legal_counts": np.full((b_s,), 4, dtype=np.int32),
    }
    if n_opp > 0:
        otok = np.zeros((b_s, 39, 128), dtype=np.uint16)
        for i in range(n_opp):
            otok[i, 0, 0] = np.uint16(((cohort + 1) * 23 + tick * 5 + i + 1) & 0xFFFF)
        prep["opp_tok_pad128_u16"] = otok
        prep["opp_events_u32"] = np.zeros((b_s, 72), dtype=np.uint32)
        prep["opp_event_lens"] = np.zeros((b_s,), dtype=np.int32)
        prep["opp_desc_bk"] = np.full((b_s, 32, 16), -1, dtype=np.int8)
        prep["opp_legal_counts"] = np.full((b_s,), 4, dtype=np.int32)
        if drop_opp_key is not None:
            prep.pop(drop_opp_key, None)
    return prep


def _run_mock_eval(
    *,
    opp_type: str,
    cohort_batch: int,
    nn_buckets: tuple[int, ...],
    prep_fn: Callable[[int, int], dict[str, Any]],
    selector_mode: str,
    max_ticks_by_cohort: tuple[int, int] = (6, 5),
    enable_p2: bool = False,
) -> dict[str, Any]:
    """Run `evaluate_ext_tpu` against a deterministic mock pool and capture call traces."""
    tiny_cfg = V72ModelConfig.from_preset("5m", is_priv_qcritic=False, wire_version=6)
    max_bucket = int(nn_buckets[-1])

    step_log: list[tuple[int, int, Any, Any, Any]] = []
    opp_launch_sizes: list[int] = []
    p2_launch_sizes: list[int] = []
    single_hero_calls: list[tuple[int, int]] = []
    merged_hero_calls: list[tuple[int, int]] = []
    zero_ply_hero_batches: list[int] = []

    class _MockPool:
        def __init__(self) -> None:
            self.batch_per_cohort = int(cohort_batch)
            self.num_cohorts = 2
            self.packed_mortal = True
            self.ticks = [0, 0]
            self.last_n_p2 = [0, 0]

        def reset_ext_eval(self, **_kw: Any) -> None:
            self.ticks = [0, 0]
            self.last_n_p2 = [0, 0]

        def _prep(self, cohort: int) -> dict[str, Any]:
            t = self.ticks[cohort]
            if t >= int(max_ticks_by_cohort[cohort]):
                return {"cohort_done": True, "n_hero": 0, "n_opp": 0, "n_alive": 0}
            return prep_fn(cohort, t)

        def prepare_cohort_initial(self, cohort: int, _hb: Any, _ob: Any) -> dict[str, Any]:
            return self._prep(cohort)

        def check_mortal_pass2(self, cohort: int, opp_act: np.ndarray, _p2b: Any) -> dict[str, Any]:
            t = self.ticks[cohort]
            if enable_p2 and t in (1, 2, 3) and opp_act.size > 0:
                n_p2 = min(2, int(opp_act.size))
                self.last_n_p2[cohort] = n_p2
                ob = np.zeros((8, 34, 15), dtype=np.uint32)
                oc = np.zeros((8, 34, 14), dtype=np.float32)
                m46 = np.ones((8, 46), dtype=np.uint8)
                for i in range(n_p2):
                    ob[i, 0, 0] = np.uint32(int(opp_act[i]) + 10 * (cohort + 1))
                return {
                    "n_pass2": n_p2,
                    "b_pass2": 8,
                    "obs_bin": ob,
                    "obs_cont": oc,
                    "mask46": m46,
                }
            self.last_n_p2[cohort] = 0
            return {"n_pass2": 0, "b_pass2": 0}

        def _step(
            self,
            cohort: int,
            h: np.ndarray | None,
            o: np.ndarray | None,
            p2: np.ndarray | None,
        ) -> dict[str, Any]:
            t = self.ticks[cohort]
            p_cur = self._prep(cohort)
            nh = int(p_cur["n_hero"])
            no = int(p_cur["n_opp"])
            np2 = int(self.last_n_p2[cohort])
            self.last_n_p2[cohort] = 0
            h_rec = None if nh == 0 else np.asarray(h, dtype=np.int32)[:nh].tolist()
            o_rec = None if no == 0 else np.asarray(o, dtype=np.int32)[:no].tolist()
            p2_rec = (
                None
                if (p2 is None or np2 == 0)
                else np.asarray(p2, dtype=np.int32).reshape(-1)[:np2].tolist()
            )
            step_log.append((cohort, t, h_rec, o_rec, p2_rec))
            self.ticks[cohort] += 1
            return self._prep(cohort)

        def step_and_prepare_mortal(
            self, c: int, h: Any, o: Any, p2: Any, _hb: Any, _ob: Any
        ) -> dict[str, Any]:
            return self._step(c, h, o, p2)

        def step_and_prepare_v72(
            self, c: int, h: Any, o: Any, _hb: Any, _ob: Any
        ) -> dict[str, Any]:
            return self._step(c, h, o, None)

        def get_finished_quad_aivat_and_combat(self) -> dict[str, Any]:
            return {
                "quads_1v3_p": np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
                "quads_1v3_score": np.array([35000.0], dtype=np.float64),
                "quads_1v3_cv": np.zeros((1, 20), dtype=np.float64),
                "quads_3v1_p": np.empty((0, 4), dtype=np.float64),
                "quads_3v1_score": np.empty((0,), dtype=np.float64),
                "quads_3v1_cv": np.zeros((0, 20), dtype=np.float64),
                "combat_1v3": np.zeros((15,), dtype=np.int64),
                "combat_3v1": np.zeros((15,), dtype=np.int64),
                "games_finished": 4,
                "games_timed_out": 0,
            }

    class _MockOppAdapter:
        def __init__(self) -> None:
            self.opp_type = opp_type
            self.use_pallas = False
            self.use_packed_mortal = True
            self.opp_wire_version = 6
            self.opp_v72_cfg = None

        def warmup_buckets(self, _b: Any, _p2b: Any) -> None:
            return None

        def stage_to_device(self, prep: dict[str, Any], _is_cpu: bool) -> tuple[int, np.ndarray]:
            n_o = int(prep.get("n_opp", 0))
            assert n_o <= max_bucket, f"Opponent launch overflowed max_bucket: {n_o} > {max_bucket}"
            if opp_type == "mortal0308":
                if "opp_obs_bin" in prep:
                    arr = (np.asarray(prep["opp_obs_bin"])[:, 0, 0] % 46).astype(np.int32)
                else:
                    arr = (np.asarray(prep["opp_obs"])[:, 0, 0].astype(np.int64) % 46).astype(
                        np.int32
                    )
            else:
                arr = (np.asarray(prep["opp_tok_pad128_u16"])[:, 0, 0] % 32).astype(np.int32)
            assert int(arr.shape[0]) <= max_bucket
            return n_o, arr

        def launch_staged(self, staged: tuple[int, np.ndarray]) -> np.ndarray:
            n_o, arr = staged
            opp_launch_sizes.append(n_o)
            return arr

        def put_and_launch(self, prep: dict[str, Any], is_cpu: bool) -> np.ndarray:
            return self.launch_staged(self.stage_to_device(prep, is_cpu))

        def launch_mortal_p2(self, p2: dict[str, Any], _is_cpu: bool) -> np.ndarray:
            p2_launch_sizes.append(int(p2.get("n_pass2", 0)))
            return (np.asarray(p2["obs_bin"])[:, 0, 0] % 46).astype(np.int32)

    class _SingleOnlySelector:
        def __call__(self, cohort: int, prep: dict[str, Any]) -> np.ndarray:
            nh = int(prep["n_hero"])
            assert nh <= max_bucket, f"Single hero selector overflow: {nh} > {max_bucket}"
            single_hero_calls.append((cohort, nh))
            return (np.asarray(prep["hero_tok_pad128_u16"])[:nh, 0, 0] % 4).astype(np.int32)

    class _MergedSelector(_SingleOnlySelector):
        def select_merged_cohort_actions(
            self, cohort_preps: list[tuple[int, dict[str, Any]]]
        ) -> list[np.ndarray]:
            nh0 = int(cohort_preps[0][1]["n_hero"])
            nh1 = int(cohort_preps[1][1]["n_hero"])
            assert nh0 + nh1 <= max_bucket, (
                f"Merged hero selector called with n_h0+n_h1={nh0}+{nh1} > {max_bucket}"
            )
            merged_hero_calls.append((nh0, nh1))
            return [
                (np.asarray(p["hero_tok_pad128_u16"])[: int(p["n_hero"]), 0, 0] % 4).astype(
                    np.int32
                )
                for _, p in cohort_preps
            ]

    selector: Any = None
    if selector_mode == "merged":
        selector = _MergedSelector()
    elif selector_mode == "single_only":
        selector = _SingleOnlySelector()
    elif selector_mode != "none":
        raise ValueError(f"Unknown selector_mode={selector_mode!r}")

    def _fake_hero_jit(_cfg: Any, _ops: Any, **_kw: Any) -> Any:
        def _run(_inf: Any, tok_flat: np.ndarray, *_rest: Any) -> np.ndarray:
            tok3 = np.asarray(tok_flat).reshape(-1, 39, 128)
            bsz = int(tok3.shape[0])
            assert bsz <= max_bucket, f"0-ply hero JIT overflow: {bsz} > {max_bucket}"
            zero_ply_hero_batches.append(bsz)
            return (tok3[:, 0, 0] % 4).astype(np.int32)

        return _run

    cfg_e = ext_mod.ExtEvalConfig(
        cand_ckpt="c.st",
        cand_arch="5m",
        opp_type=opp_type,
        opp_ckpt="",
        games=4,
        cohort_batch=cohort_batch,
        nn_buckets=nn_buckets,
        p2_buckets=(8, 16),
        bidirectional=False,
        use_aivat=False,
        warmup_on_cpu=False,
    )
    mock_dev = types.SimpleNamespace(platform="cpu", device_kind="cpu")
    with (
        patch.object(ext_mod, "_resolve_v72_cfg_from_ckpt", return_value=tiny_cfg),
        patch.object(ext_mod, "_load_v72_infer_params", return_value=(tiny_cfg, {"tag": 0})),
        patch.object(ext_mod, "_make_v72_greedy_jit", side_effect=_fake_hero_jit),
        patch.object(ext_mod, "make_kernel_ops", return_value=({}, {})),
        patch.object(ext_mod.jax, "jit", side_effect=lambda fn, **_kw: fn),
        patch.object(ext_mod.jax, "device_put", side_effect=lambda x, *_a, **_kw: x),
        patch.object(ext_mod.jax, "device_get", side_effect=lambda x: x),
        patch.object(ext_mod.jax, "block_until_ready", side_effect=lambda x: x),
        patch.object(ext_mod.jax.sharding, "SingleDeviceSharding", side_effect=lambda d: d),
    ):
        ext_mod.evaluate_ext_tpu(
            cfg_e,
            pool=_MockPool(),
            opp_adapter_override=_MockOppAdapter(),
            device=mock_dev,
            hero_action_selector=selector,
        )

    per_cohort = {
        0: [(t, h, o, p2) for c, t, h, o, p2 in step_log if c == 0],
        1: [(t, h, o, p2) for c, t, h, o, p2 in step_log if c == 1],
    }
    return {
        "per_cohort": per_cohort,
        "opp_launch_sizes": opp_launch_sizes,
        "p2_launch_sizes": p2_launch_sizes,
        "single_hero_calls": single_hero_calls,
        "merged_hero_calls": merged_hero_calls,
        "zero_ply_hero_batches": zero_ply_hero_batches,
    }


def test_resolve_tail_merge_alive_cap_modes() -> None:
    """0-ply stays capped at 256; merged search selector scales up to 2 * min(max_b, cfg, pool)."""
    buckets_1024 = (32, 64, 128, 256, 512, 1024)
    buckets_512 = (32, 64, 128, 256, 512)
    buckets_128 = (32, 64, 128)

    # 0-ply (or selector without select_merged_cohort_actions) keeps 256 cap unchanged.
    assert (
        ext_mod._resolve_tail_merge_alive_cap(
            buckets_1024, 1024, 1024, has_merged_hero_selector=False
        )
        == 256
    )
    assert (
        ext_mod._resolve_tail_merge_alive_cap(buckets_128, 128, 128, has_merged_hero_selector=False)
        == 128
    )
    assert (
        ext_mod._resolve_tail_merge_alive_cap(buckets_512, 192, 256, has_merged_hero_selector=False)
        == 192
    )

    # Search mode with merged dual-cohort selector raises cap to 2 * min(buckets[-1], cfg, pool).
    assert (
        ext_mod._resolve_tail_merge_alive_cap(
            buckets_1024, 1024, 1024, has_merged_hero_selector=True
        )
        == 2048
    )
    assert (
        ext_mod._resolve_tail_merge_alive_cap(
            buckets_1024, 768, 1024, has_merged_hero_selector=True
        )
        == 1536
    )
    assert (
        ext_mod._resolve_tail_merge_alive_cap(
            buckets_512, 1024, 1024, has_merged_hero_selector=True
        )
        == 1024
    )
    assert (
        ext_mod._resolve_tail_merge_alive_cap(
            buckets_1024, 1024, 512, has_merged_hero_selector=True
        )
        == 1024
    )


def test_early_tail_merge_1024_search_vs_256_zero_ply() -> None:
    """At n_alive_0 + n_alive_1 == 800 (in (256, 2048]), search merges while 0-ply does not."""
    buckets = (32, 64, 128, 256, 512, 1024)

    # Use small b_s=8 arrays while reporting realistic n_alive=400 per cohort (sum=800).
    def _prep_800(cohort: int, tick: int) -> dict[str, Any]:
        return _make_mortal_prep(
            cohort,
            tick,
            b_s=8,
            n_alive=400,
            n_hero=3,
            n_opp=4,
        )

    def _prep_high(cohort: int, tick: int) -> dict[str, Any]:
        return _make_mortal_prep(
            cohort,
            tick,
            b_s=8,
            n_alive=1025,
            n_hero=3,
            n_opp=4,
        )

    # 1) Search mode with merged selector: 400 + 400 = 800 <= 2048 -> merges immediately!
    res_search = _run_mock_eval(
        opp_type="mortal0308",
        cohort_batch=1024,
        nn_buckets=buckets,
        prep_fn=_prep_800,
        selector_mode="merged",
        max_ticks_by_cohort=(5, 4),
    )
    res_unmerged_ref = _run_mock_eval(
        opp_type="mortal0308",
        cohort_batch=1024,
        nn_buckets=buckets,
        prep_fn=_prep_high,
        selector_mode="merged",
        max_ticks_by_cohort=(5, 4),
    )
    assert res_search["per_cohort"] == res_unmerged_ref["per_cohort"]
    assert len(res_search["merged_hero_calls"]) == 4
    assert res_search["opp_launch_sizes"] == [8, 8, 8, 8, 4]
    assert not res_unmerged_ref["merged_hero_calls"]
    assert len(res_unmerged_ref["opp_launch_sizes"]) == 9

    # 2) 0-ply mode: 400 + 400 = 800 > 256 -> stays unmerged in ping-pong overlap!
    res_0ply = _run_mock_eval(
        opp_type="mortal0308",
        cohort_batch=1024,
        nn_buckets=buckets,
        prep_fn=_prep_800,
        selector_mode="none",
        max_ticks_by_cohort=(5, 4),
    )
    assert res_0ply["opp_launch_sizes"] == [4] * 9
    assert len(res_0ply["zero_ply_hero_batches"]) == 9

    # 3) Search selector without select_merged_cohort_actions: stays at 256 cap -> unmerged!
    res_single_sel = _run_mock_eval(
        opp_type="mortal0308",
        cohort_batch=1024,
        nn_buckets=buckets,
        prep_fn=_prep_800,
        selector_mode="single_only",
        max_ticks_by_cohort=(5, 4),
    )
    assert res_single_sel["opp_launch_sizes"] == [4] * 9
    assert len(res_single_sel["single_hero_calls"]) == 9


def test_early_tail_merge_2048_search_enforces_max_bucket_guards() -> None:
    """Search merges at n_alive_0 + n_alive_1 == 2048 while rejecting >1024 hero or opp ticks."""
    buckets = (32, 64, 128, 256, 512, 1024)

    # Direct guard checks at max_bucket=1024 (bidirectional 1v3/3v1 split around 512/512).
    assert ext_mod._can_merge_hero_counts({"n_hero": 512}, {"n_hero": 512}, 1024)
    assert not ext_mod._can_merge_hero_counts({"n_hero": 513}, {"n_hero": 512}, 1024)
    p_opp_ok0 = _make_mortal_prep(0, 0, b_s=513, n_alive=1024, n_hero=512, n_opp=512)
    p_opp_ok1 = _make_mortal_prep(1, 0, b_s=513, n_alive=1024, n_hero=512, n_opp=512)
    p_opp_hi1 = _make_mortal_prep(1, 0, b_s=513, n_alive=1024, n_hero=511, n_opp=513)
    assert ext_mod._can_merge_opp_preps(p_opp_ok0, p_opp_ok1, "mortal0308", 1024)
    assert not ext_mod._can_merge_opp_preps(p_opp_ok0, p_opp_hi1, "mortal0308", 1024)

    # End-to-end at cohort_batch=1024, n_alive=1024+1024=2048:
    # - tick 0: n_hero=500+500=1000 <= 1024, n_opp=500+500=1000 <= 1024 -> merges!
    # - tick 1: n_hero=520+520=1040 > 1024 -> _can_merge_hero_counts rejects cleanly!
    # - tick 2: n_opp=520+520=1040 > 1024 -> _can_merge_opp_preps rejects cleanly!
    # - ticks 3..5: n_hero=480+480=960 <= 1024, n_opp=480+480=960 <= 1024 -> resumes merge!
    def _prep_2048(cohort: int, tick: int) -> dict[str, Any]:
        if tick == 0:
            nh, no = 500, 500
        elif tick == 1:
            nh, no = 520, 480
        elif tick == 2:
            nh, no = 480, 520
        else:
            nh, no = 480, 480
        return _make_mortal_prep(
            cohort,
            tick,
            b_s=520,
            n_alive=1024,
            n_hero=nh,
            n_opp=no,
        )

    res_merged = _run_mock_eval(
        opp_type="mortal0308",
        cohort_batch=1024,
        nn_buckets=buckets,
        prep_fn=_prep_2048,
        selector_mode="merged",
        max_ticks_by_cohort=(6, 5),
    )
    res_ref = _run_mock_eval(
        opp_type="mortal0308",
        cohort_batch=1024,
        nn_buckets=buckets,
        prep_fn=_prep_2048,
        selector_mode="single_only",
        max_ticks_by_cohort=(6, 5),
    )
    assert res_merged["per_cohort"] == res_ref["per_cohort"]
    assert len(res_merged["merged_hero_calls"]) >= 3
    assert all(h0 + h1 <= 1024 for h0, h1 in res_merged["merged_hero_calls"])
    assert all(sz <= 1024 for sz in res_merged["opp_launch_sizes"])
    assert len(res_merged["opp_launch_sizes"]) < len(res_ref["opp_launch_sizes"])
    assert len(res_merged["single_hero_calls"]) >= 2

    # 0-ply remains strictly unmerged at n_alive=1024+1024=2048 (cap stays 256).
    res_0ply = _run_mock_eval(
        opp_type="mortal0308",
        cohort_batch=1024,
        nn_buckets=buckets,
        prep_fn=_prep_2048,
        selector_mode="none",
        max_ticks_by_cohort=(6, 5),
    )
    assert res_0ply["per_cohort"] == res_ref["per_cohort"]
    assert len(res_0ply["opp_launch_sizes"]) == 11
    assert len(res_0ply["zero_ply_hero_batches"]) == 11
    assert all(bsz <= 1024 for bsz in res_0ply["zero_ply_hero_batches"])


def test_transient_n_opp_spike_falls_back_once_and_resumes() -> None:
    """Transient n_opp0 + n_opp1 > buckets[-1] never latches tail_merge_disabled permanently."""
    # Unit checks distinguishing structural compatibility from transient bucket capacity.
    p_ok0 = _make_mortal_prep(0, 0, b_s=32, n_alive=10, n_hero=4, n_opp=20)
    p_ok1 = _make_mortal_prep(1, 0, b_s=32, n_alive=10, n_hero=4, n_opp=20)
    assert ext_mod._opp_preps_structurally_mergeable(p_ok0, p_ok1, "mortal0308")
    assert not ext_mod._can_merge_opp_preps(p_ok0, p_ok1, "mortal0308", 32)
    assert ext_mod._can_merge_opp_preps(p_ok0, p_ok1, "mortal0308", 40)

    buckets = (8, 16, 32)
    for opp_type, spike_n, spike_tick in (
        ("mortal0308", 20, 1),
        ("mortal0308", 30, 1),
        ("mortal0308", 20, 0),
        ("v72", 24, 1),
    ):

        def _make_fn(
            *,
            ot: str = opp_type,
            sn: int = spike_n,
            st: int = spike_tick,
            high_alive: bool = False,
        ) -> Callable[[int, int], dict[str, Any]]:
            def _fn(cohort: int, tick: int) -> dict[str, Any]:
                n_o = sn if tick == st else 4
                n_al = 36 if high_alive else 10
                if ot == "mortal0308":
                    return _make_mortal_prep(
                        cohort, tick, b_s=32, n_alive=n_al, n_hero=4, n_opp=n_o
                    )
                return _make_v72_prep(cohort, tick, b_s=32, n_alive=n_al, n_hero=4, n_opp=n_o)

            return _fn

        for sel_mode in ("merged", "none"):
            res = _run_mock_eval(
                opp_type=opp_type,
                cohort_batch=32,
                nn_buckets=buckets,
                prep_fn=_make_fn(high_alive=False),
                selector_mode=sel_mode,
                max_ticks_by_cohort=(6, 5),
                enable_p2=(opp_type == "mortal0308"),
            )
            ref = _run_mock_eval(
                opp_type=opp_type,
                cohort_batch=32,
                nn_buckets=buckets,
                prep_fn=_make_fn(high_alive=True),
                selector_mode=sel_mode,
                max_ticks_by_cohort=(6, 5),
                enable_p2=(opp_type == "mortal0308"),
            )
            # 100% bit-exact per-cohort parity with unmerged baseline across all ticks.
            assert res["per_cohort"] == ref["per_cohort"], (
                f"Parity mismatch for opp={opp_type}, spike_n={spike_n}, "
                f"spike_tick={spike_tick}, sel_mode={sel_mode}"
            )
            # Merged execution MUST resume after the transient spike (fewer total opp launches).
            assert len(res["opp_launch_sizes"]) < len(ref["opp_launch_sizes"]), (
                "Expected tail merge to resume after transient n_opp spike "
                f"(got {res['opp_launch_sizes']} vs unmerged {ref['opp_launch_sizes']})"
            )
            assert all(sz <= 32 for sz in res["opp_launch_sizes"])
            if sel_mode == "merged":
                # Even after tick-1 spike (whether 1-cohort or 2-cohort fallback), at least
                # 3 merged hero calls must occur across the 6/5-tick run (proving resume!).
                assert len(res["merged_hero_calls"]) >= 3, (
                    "Expected merged search calls to resume after spike, got "
                    f"{res['merged_hero_calls']}"
                )


def test_structural_incompatibility_permanently_disables_tail_merge() -> None:
    """Missing required opponent keys or packed/unpacked mismatch cleanly disables tail merge."""
    p_m_bin = _make_mortal_prep(0, 0, b_s=16, n_alive=6, n_hero=3, n_opp=4)
    p_m_unp = _make_mortal_prep(1, 0, b_s=16, n_alive=6, n_hero=3, n_opp=4, unpacked_mortal=True)
    p_m_nomask = _make_mortal_prep(0, 0, b_s=16, n_alive=6, n_hero=3, n_opp=4, drop_opp_mask=True)
    assert not ext_mod._opp_preps_structurally_mergeable(p_m_bin, p_m_unp, "mortal0308")
    assert not ext_mod._opp_preps_structurally_mergeable(p_m_nomask, p_m_bin, "mortal0308")

    p_v72_ok = _make_v72_prep(0, 0, b_s=16, n_alive=6, n_hero=3, n_opp=4)
    p_v72_bad = _make_v72_prep(
        1, 0, b_s=16, n_alive=6, n_hero=3, n_opp=4, drop_opp_key="opp_legal_counts"
    )
    assert ext_mod._opp_preps_structurally_mergeable(p_v72_ok, p_v72_ok, "v72")
    assert not ext_mod._opp_preps_structurally_mergeable(p_v72_ok, p_v72_bad, "v72")

    p_v71_ok = {
        "n_opp": 2,
        "opp_tokens": np.zeros((16, 39, 64), dtype=np.uint16),
        "opp_cands": np.zeros((16, 40, 16), dtype=np.int8),
        "opp_n_legal": np.ones((16,), dtype=np.int32),
    }
    p_v71_bad = {"n_opp": 2, "opp_tokens": p_v71_ok["opp_tokens"]}
    assert ext_mod._opp_preps_structurally_mergeable(p_v71_ok, p_v71_ok, "v71")
    assert not ext_mod._opp_preps_structurally_mergeable(p_v71_ok, p_v71_bad, "v71")

    # End-to-end: tick 0 omits opp_mask46 (structural failure), ticks 1..4 include it.
    # Because structural failure latches tail_merge_disabled=True, merged selector stays off.
    def _struct_bad_fn(cohort: int, tick: int) -> dict[str, Any]:
        return _make_mortal_prep(
            cohort,
            tick,
            b_s=16,
            n_alive=6,
            n_hero=3,
            n_opp=4,
            drop_opp_mask=(tick == 0),
        )

    def _struct_high_alive_fn(cohort: int, tick: int) -> dict[str, Any]:
        return _make_mortal_prep(
            cohort,
            tick,
            b_s=16,
            n_alive=20,
            n_hero=3,
            n_opp=4,
            drop_opp_mask=(tick == 0),
        )

    res = _run_mock_eval(
        opp_type="mortal0308",
        cohort_batch=16,
        nn_buckets=(8, 16),
        prep_fn=_struct_bad_fn,
        selector_mode="merged",
        max_ticks_by_cohort=(5, 4),
    )
    ref = _run_mock_eval(
        opp_type="mortal0308",
        cohort_batch=16,
        nn_buckets=(8, 16),
        prep_fn=_struct_high_alive_fn,
        selector_mode="merged",
        max_ticks_by_cohort=(5, 4),
    )
    assert res["per_cohort"] == ref["per_cohort"]
    assert res["merged_hero_calls"] == []
    assert len(res["single_hero_calls"]) == 9
    assert res["opp_launch_sizes"] == [4] * 9


def test_n_hero_sum_guards_lockstep_entry_and_continuation() -> None:
    """n_hero0 + n_hero1 > buckets[-1] guards entry/continuation and resumes once counts fit."""
    assert ext_mod._can_merge_hero_counts({"n_hero": 16}, {"n_hero": 16}, 32)
    assert not ext_mod._can_merge_hero_counts({"n_hero": 17}, {"n_hero": 16}, 32)

    buckets = (8, 16, 32)
    for spike_n, spike_tick in ((20, 1), (30, 1), (20, 0)):

        def _make_fn(
            *,
            sn: int = spike_n,
            st: int = spike_tick,
            high_alive: bool = False,
        ) -> Callable[[int, int], dict[str, Any]]:
            def _fn(cohort: int, tick: int) -> dict[str, Any]:
                n_h = sn if tick == st else 4
                n_al = 36 if high_alive else 10
                return _make_mortal_prep(cohort, tick, b_s=32, n_alive=n_al, n_hero=n_h, n_opp=4)

            return _fn

        for sel_mode in ("merged", "none"):
            res = _run_mock_eval(
                opp_type="mortal0308",
                cohort_batch=32,
                nn_buckets=buckets,
                prep_fn=_make_fn(high_alive=False),
                selector_mode=sel_mode,
                max_ticks_by_cohort=(6, 5),
                enable_p2=True,
            )
            ref = _run_mock_eval(
                opp_type="mortal0308",
                cohort_batch=32,
                nn_buckets=buckets,
                prep_fn=_make_fn(high_alive=True),
                selector_mode=sel_mode,
                max_ticks_by_cohort=(6, 5),
                enable_p2=True,
            )
            assert res["per_cohort"] == ref["per_cohort"], (
                f"Parity mismatch for hero spike_n={spike_n}, spike_tick={spike_tick}, "
                f"sel_mode={sel_mode}"
            )
            assert len(res["opp_launch_sizes"]) < len(ref["opp_launch_sizes"]), (
                "Expected tail merge to resume after n_hero spike "
                f"(got {res['opp_launch_sizes']} vs {ref['opp_launch_sizes']})"
            )
            if sel_mode == "merged":
                assert len(res["merged_hero_calls"]) >= 3
                assert all(h0 + h1 <= 32 for h0, h1 in res["merged_hero_calls"])
            else:
                assert all(bsz <= 32 for bsz in res["zero_ply_hero_batches"])


def test_pingpong_drain_into_transient_spike_resumes_lockstep() -> None:
    """High-alive ping-pong -> drain into transient n_opp spike -> fallback -> lockstep resume."""
    buckets = (8, 16, 32)

    def _make_fn(*, high_alive_always: bool) -> Callable[[int, int], dict[str, Any]]:
        def _fn(cohort: int, tick: int) -> dict[str, Any]:
            # Ticks 0..1: above merge_alive_cap (36 + 36 = 72 > 64) so ping-pong runs with
            # host_future / staged_handle / tpu_pending in flight.
            # Tick 2: n_alive drops <= 32 right on a transient n_opp spike (20 + 20 = 40 > 32).
            # Ticks 3..6: normal tail counts -> must enter merged lockstep cleanly.
            n_al = 36 if (high_alive_always or tick <= 1) else 10
            n_o = 20 if tick == 2 else 4
            return _make_mortal_prep(cohort, tick, b_s=32, n_alive=n_al, n_hero=4, n_opp=n_o)

        return _fn

    for sel_mode in ("merged", "none"):
        res = _run_mock_eval(
            opp_type="mortal0308",
            cohort_batch=32,
            nn_buckets=buckets,
            prep_fn=_make_fn(high_alive_always=False),
            selector_mode=sel_mode,
            max_ticks_by_cohort=(7, 6),
            enable_p2=True,
        )
        ref = _run_mock_eval(
            opp_type="mortal0308",
            cohort_batch=32,
            nn_buckets=buckets,
            prep_fn=_make_fn(high_alive_always=True),
            selector_mode=sel_mode,
            max_ticks_by_cohort=(7, 6),
            enable_p2=True,
        )
        assert res["per_cohort"] == ref["per_cohort"]
        assert len(res["opp_launch_sizes"]) < len(ref["opp_launch_sizes"])
        assert all(sz <= 32 for sz in res["opp_launch_sizes"])
        if sel_mode == "merged":
            assert len(res["merged_hero_calls"]) >= 3


def _make_synth_dir_quads(
    rng: np.random.Generator,
    nq: int,
    bias_logits: np.ndarray,
    *,
    shared_seed_effect: np.ndarray | None = None,
    cv_override: np.ndarray | None = None,
    cv_bias: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate simplex rank-rate quads + zero-mean CVs for directional AIVAT testing."""
    if cv_override is None:
        cv = rng.normal(0.0, 1.0, size=(nq, ext_mod.AIVAT_CHANNELS))
        cv -= np.mean(cv, axis=0, keepdims=True)
        if cv_bias != 0.0:
            cv[:, 0] += cv_bias
    else:
        cv = np.array(cv_override, dtype=np.float64, copy=True)
    seed_eff = (
        np.zeros((nq, 4), dtype=np.float64)
        if shared_seed_effect is None
        else np.asarray(shared_seed_effect, dtype=np.float64)
    )
    cv_eff = 0.32 * np.column_stack((cv[:, 0], 0.45 * cv[:, 1], -0.45 * cv[:, 1], -cv[:, 0]))
    logits = bias_logits[None, :] + seed_eff + cv_eff + rng.normal(0.0, 0.04, size=(nq, 4))
    logits -= np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    scores = 25000.0 + 4000.0 * (probs[:, 0] - probs[:, 3])
    return probs, scores, cv


def test_per_direction_quad_pl120_export_and_identities() -> None:
    """Verify exact per-direction AIVAT & raw quad PL120 arrays and algebraic identities."""
    rng = np.random.default_rng(12901)
    nq = 128
    p1, sc1, cv1 = _make_synth_dir_quads(rng, nq, np.array([0.14, 0.04, -0.05, -0.13]))
    p3, sc3, cv3 = _make_synth_dir_quads(rng, nq, np.array([-0.10, -0.03, 0.04, 0.09]))
    combat = ext_mod.EvalCombatCounts(
        kyokus=512, wins=110, tsumos=40, dealins=55, riichis=88, calls=140
    )

    # Confirm backward-compatible 8-tuple return from combine_bidirectional_quads_with_diag.
    comb = ext_mod.combine_bidirectional_quads_with_diag(
        p1, sc1, cv1, p3, sc3, cv3, uma_lambda=8.5, use_aivat=True, indep_directions=True
    )
    assert len(comb) == 8

    cfg_bi = ext_mod.ExtEvalConfig(
        cand_ckpt="__synthetic__",
        opp_type="mortal0308",
        opp_ckpt="__synthetic__",
        games=nq * 8,
        cohort_batch=32,
        seed=91000,
        bidirectional=True,
        use_aivat=True,
    )
    rec = ext_mod.build_eval_json_summary(
        cfg_bi,
        quads_1v3_p=p1,
        quads_1v3_score=sc1,
        quads_1v3_cv=cv1,
        quads_3v1_p=p3,
        quads_3v1_score=sc3,
        quads_3v1_cv=cv3,
        combat_1v3=combat,
        combat_3v1=combat,
        eval_wall_s=1.25,
    )
    assert rec["aivat_applied"] is True

    # JSON round-trip and plain list[float] schema check.
    rec_rt = json.loads(json.dumps(rec))
    for k in (
        "quad_pl120_net",
        "quad_raw_pl120_net",
        "quad_pl120_1v3",
        "quad_raw_pl120_1v3",
        "quad_pl120_3v1_opp",
        "quad_raw_pl120_3v1_opp",
    ):
        arr_l = rec[k]
        assert isinstance(arr_l, list) and len(arr_l) == nq
        assert all(type(x) is float and math.isfinite(x) for x in arr_l)
        assert rec_rt[k] == arr_l

    q1 = np.asarray(rec["quad_pl120_1v3"], dtype=np.float64)
    q3 = np.asarray(rec["quad_pl120_3v1_opp"], dtype=np.float64)
    q_net = np.asarray(rec["quad_pl120_net"], dtype=np.float64)
    q1_raw = np.asarray(rec["quad_raw_pl120_1v3"], dtype=np.float64)
    q3_raw = np.asarray(rec["quad_raw_pl120_3v1_opp"], dtype=np.float64)
    q_net_raw = np.asarray(rec["quad_raw_pl120_net"], dtype=np.float64)

    # Ensure AIVAT actually adjusted both directional vectors.
    assert not np.allclose(q1, q1_raw)
    assert not np.allclose(q3, q3_raw)

    # (a) mean(quad_pl120_1v3) == dir_1v3["arena_pl_raw"] * 120.0 (and exact SE + raw parity).
    assert abs(float(np.mean(q1)) - float(rec["dir_1v3"]["arena_pl_raw"]) * 120.0) < 1.0e-12
    assert (
        abs(
            float(np.std(q1, ddof=1) / math.sqrt(nq))
            - float(rec["dir_1v3"]["arena_pl_raw_se"]) * 120.0
        )
        < 1.0e-12
    )
    assert abs(float(np.mean(q1_raw)) - float(rec["dir_1v3"]["raw_arena_pl_raw"]) * 120.0) < 1.0e-12

    # (b) mean(quad_pl120_3v1_opp) == dir_3v1_opp["arena_pl_raw"] * 120.0 (and exact SE + raw).
    assert abs(float(np.mean(q3)) - float(rec["dir_3v1_opp"]["arena_pl_raw"]) * 120.0) < 1.0e-12
    assert (
        abs(
            float(np.std(q3, ddof=1) / math.sqrt(nq))
            - float(rec["dir_3v1_opp"]["arena_pl_raw_se"]) * 120.0
        )
        < 1.0e-12
    )
    assert (
        abs(float(np.mean(q3_raw)) - float(rec["dir_3v1_opp"]["raw_arena_pl_raw"]) * 120.0)
        < 1.0e-12
    )

    # (c) Exact elementwise bidirectional identity for both AIVAT and raw quad arrays.
    assert float(np.max(np.abs(0.5 * (q1 - q3) - q_net))) < 1.0e-11
    assert float(np.max(np.abs(0.5 * (q1_raw - q3_raw) - q_net_raw))) < 1.0e-11

    # Asymmetric Hotelling circuit breaker: dir_1v3 passes AIVAT while dir_3v1_opp trips bias guard.
    p3_bias, sc3_bias, cv3_bias = _make_synth_dir_quads(
        rng, nq, np.array([-0.10, -0.03, 0.04, 0.09]), cv_bias=1.5
    )
    rec_trip = ext_mod.build_eval_json_summary(
        cfg_bi,
        quads_1v3_p=p1,
        quads_1v3_score=sc1,
        quads_1v3_cv=cv1,
        quads_3v1_p=p3_bias,
        quads_3v1_score=sc3_bias,
        quads_3v1_cv=cv3_bias,
        combat_1v3=combat,
        combat_3v1=combat,
        eval_wall_s=1.25,
    )
    assert rec_trip["aivat_applied"] is False
    assert rec_trip["dir_1v3"]["aivat_applied"] is True
    assert rec_trip["dir_3v1_opp"]["aivat_applied"] is False
    assert (
        abs(
            float(np.mean(rec_trip["quad_pl120_1v3"]))
            - float(rec_trip["dir_1v3"]["arena_pl_raw"]) * 120.0
        )
        < 1.0e-12
    )
    assert (
        abs(
            float(np.mean(rec_trip["quad_pl120_3v1_opp"]))
            - float(rec_trip["dir_3v1_opp"]["arena_pl_raw"]) * 120.0
        )
        < 1.0e-12
    )
    assert (
        float(
            np.max(
                np.abs(
                    0.5
                    * (
                        np.asarray(rec_trip["quad_raw_pl120_1v3"])
                        - np.asarray(rec_trip["quad_raw_pl120_3v1_opp"])
                    )
                    - np.asarray(rec_trip["quad_raw_pl120_net"])
                )
            )
        )
        < 1.0e-11
    )

    # Non-bidirectional mode exports 1v3 arrays (independent list copy) and omits 3v1 arrays.
    cfg_1v3 = ext_mod.ExtEvalConfig(
        cand_ckpt="__synthetic__",
        opp_type="mortal0308",
        opp_ckpt="__synthetic__",
        games=nq * 4,
        cohort_batch=32,
        seed=91000,
        bidirectional=False,
        use_aivat=True,
    )
    rec_1v3 = ext_mod.build_eval_json_summary(
        cfg_1v3,
        quads_1v3_p=p1,
        quads_1v3_score=sc1,
        quads_1v3_cv=cv1,
        quads_3v1_p=np.empty((0, 4), dtype=np.float64),
        quads_3v1_score=np.empty((0,), dtype=np.float64),
        quads_3v1_cv=np.empty((0, ext_mod.AIVAT_CHANNELS), dtype=np.float64),
        combat_1v3=combat,
        combat_3v1=ext_mod.EvalCombatCounts(),
        eval_wall_s=0.5,
    )
    assert rec_1v3["quad_pl120_1v3"] == rec_1v3["quad_pl120_net"]
    assert rec_1v3["quad_pl120_1v3"] is not rec_1v3["quad_pl120_net"]
    assert rec_1v3["quad_raw_pl120_1v3"] == rec_1v3["quad_raw_pl120_net"]
    assert "quad_pl120_3v1_opp" not in rec_1v3
    assert "quad_raw_pl120_3v1_opp" not in rec_1v3

    # Empty quads emit no quad_* arrays.
    rec_empty = ext_mod.build_eval_json_summary(
        cfg_1v3,
        quads_1v3_p=np.empty((0, 4), dtype=np.float64),
        quads_1v3_score=np.empty((0,), dtype=np.float64),
        quads_1v3_cv=np.empty((0, ext_mod.AIVAT_CHANNELS), dtype=np.float64),
        quads_3v1_p=np.empty((0, 4), dtype=np.float64),
        quads_3v1_score=np.empty((0,), dtype=np.float64),
        quads_3v1_cv=np.empty((0, ext_mod.AIVAT_CHANNELS), dtype=np.float64),
        combat_1v3=ext_mod.EvalCombatCounts(),
        combat_3v1=ext_mod.EvalCombatCounts(),
        eval_wall_s=0.1,
    )
    for k in (
        "quad_pl120_net",
        "quad_raw_pl120_net",
        "quad_pl120_1v3",
        "quad_raw_pl120_1v3",
        "quad_pl120_3v1_opp",
        "quad_raw_pl120_3v1_opp",
    ):
        assert k not in rec_empty


def test_per_direction_quad_pl120_report8_gate_integration() -> None:
    """End-to-end Report #8 gate integration: paired directional flags + paired SE reduction."""
    r8_path = _REPO_ROOT / "v8/infra/run_v8_correlated_vs_indep_league_tpu.py"
    spec = importlib.util.spec_from_file_location("_test_r8_corr_vs_indep", str(r8_path))
    assert spec is not None and spec.loader is not None
    r8_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r8_mod)

    rng = np.random.default_rng(12902)
    nq = 128
    bots = ("mortal0308", "epsilon760", "hydra711")
    combat = ext_mod.EvalCombatCounts(
        kyokus=512, wins=110, tsumos=40, dealins=55, riichis=88, calls=140
    )

    indep_recs: dict[str, dict[str, Any]] = {}
    corr_recs: dict[str, dict[str, Any]] = {}
    for bot in bots:
        # Large matched-seed difficulty component shared by indep & corr quads.
        z1 = rng.normal(0.0, 0.55, size=nq)
        shared_1 = np.column_stack((z1, 0.3 * z1, -0.3 * z1, -z1))
        z3 = rng.normal(0.0, 0.55, size=nq)
        shared_3 = np.column_stack((z3, 0.3 * z3, -0.3 * z3, -z3))

        cv1 = rng.normal(0.0, 1.0, size=(nq, ext_mod.AIVAT_CHANNELS))
        cv1 -= np.mean(cv1, axis=0, keepdims=True)
        cv3 = rng.normal(0.0, 1.0, size=(nq, ext_mod.AIVAT_CHANNELS))
        cv3 -= np.mean(cv3, axis=0, keepdims=True)

        # Treatment (corr) improves 1v3 (candidate +bias) and 3v1 (lone opp -bias).
        p1_i, sc1_i, cv1_i = _make_synth_dir_quads(
            rng,
            nq,
            np.array([0.00, 0.00, 0.00, 0.00]),
            shared_seed_effect=shared_1,
            cv_override=cv1,
        )
        p3_i, sc3_i, cv3_i = _make_synth_dir_quads(
            rng,
            nq,
            np.array([0.00, 0.00, 0.00, 0.00]),
            shared_seed_effect=shared_3,
            cv_override=cv3,
        )
        p1_c, sc1_c, cv1_c = _make_synth_dir_quads(
            rng,
            nq,
            np.array([0.05, 0.01, -0.01, -0.05]),
            shared_seed_effect=shared_1,
            cv_override=cv1,
        )
        p3_c, sc3_c, cv3_c = _make_synth_dir_quads(
            rng,
            nq,
            np.array([-0.04, -0.01, 0.01, 0.04]),
            shared_seed_effect=shared_3,
            cv_override=cv3,
        )

        cfg = ext_mod.ExtEvalConfig(
            cand_ckpt="__synthetic__",
            opp_type="v71" if bot == "hydra711" else bot,
            opp_ckpt="__synthetic__",
            games=nq * 8,
            cohort_batch=32,
            seed=91000,
            bidirectional=True,
            use_aivat=True,
        )
        rec_i = ext_mod.build_eval_json_summary(
            cfg,
            quads_1v3_p=p1_i,
            quads_1v3_score=sc1_i,
            quads_1v3_cv=cv1_i,
            quads_3v1_p=p3_i,
            quads_3v1_score=sc3_i,
            quads_3v1_cv=cv3_i,
            combat_1v3=combat,
            combat_3v1=combat,
            eval_wall_s=1.0,
        )
        rec_c = ext_mod.build_eval_json_summary(
            cfg,
            quads_1v3_p=p1_c,
            quads_1v3_score=sc1_c,
            quads_1v3_cv=cv1_c,
            quads_3v1_p=p3_c,
            quads_3v1_score=sc3_c,
            quads_3v1_cv=cv3_c,
            combat_1v3=combat,
            combat_3v1=combat,
            eval_wall_s=1.0,
        )
        # Round-trip through JSON exactly as evaluate_report8_gate consumes disk files.
        indep_recs[bot] = json.loads(json.dumps(rec_i))
        corr_recs[bot] = json.loads(json.dumps(rec_c))

    def _strip_quads(recs: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        drop = {"quad_pl120_net", "quad_pl120_1v3", "quad_pl120_3v1_opp"}
        return {b: {k: v for k, v in r.items() if k not in drop} for b, r in recs.items()}

    gate_paired = r8_mod.evaluate_report8_gate(indep_recs, corr_recs, solo_share=0.25)
    gate_unpaired = r8_mod.evaluate_report8_gate(
        _strip_quads(indep_recs), _strip_quads(corr_recs), solo_share=0.25
    )

    assert gate_paired["complete"] is True
    assert gate_unpaired["complete"] is True
    assert gate_paired["verdict"] == "PROMOTE_CORRELATED_LEAGUE"

    for bot in bots:
        pb = gate_paired["per_bot"][bot]
        ub = gate_unpaired["per_bot"][bot]
        assert pb["paired_1v3"] is True
        assert pb["paired_3v1"] is True
        assert pb["paired_pooled"] is True
        assert ub["paired_1v3"] is False
        assert ub["paired_3v1"] is False
        assert ub["paired_pooled"] is False

        # Identical point estimates; dramatic paired SE reduction on correlated quads.
        assert pb["delta_1v3"] == ub["delta_1v3"] and pb["delta_1v3"] > 0.0
        assert pb["delta_3v1"] == ub["delta_3v1"] and pb["delta_3v1"] > 0.0
        assert pb["delta_pooled"] == ub["delta_pooled"] and pb["delta_pooled"] > 0.0
        assert pb["se_1v3"] < 0.3 * ub["se_1v3"]
        assert pb["se_3v1"] < 0.3 * ub["se_3v1"]
        assert pb["se_pooled"] < 0.3 * ub["se_pooled"]

        # Exact manual paired SE check for 1v3, 3v1_opp, and net.
        for qk, sek in (
            ("quad_pl120_1v3", "se_1v3"),
            ("quad_pl120_3v1_opp", "se_3v1"),
            ("quad_pl120_net", "se_pooled"),
        ):
            diff = np.asarray(corr_recs[bot][qk]) - np.asarray(indep_recs[bot][qk])
            exp_se = float(np.std(diff, ddof=1) / math.sqrt(nq))
            assert pb[sek] == round(exp_se, 3)

    assert gate_paired["se_strong2_1v3"] < 0.3 * gate_unpaired["se_strong2_1v3"]
    assert gate_paired["se_pooled_3bot"] < 0.3 * gate_unpaired["se_pooled_3bot"]
    assert gate_paired["lcb90_strong2_1v3"] > gate_unpaired["lcb90_strong2_1v3"]


if __name__ == "__main__":
    for _fn in (
        test_resolve_tail_merge_alive_cap_modes,
        test_early_tail_merge_1024_search_vs_256_zero_ply,
        test_early_tail_merge_2048_search_enforces_max_bucket_guards,
        test_transient_n_opp_spike_falls_back_once_and_resumes,
        test_structural_incompatibility_permanently_disables_tail_merge,
        test_n_hero_sum_guards_lockstep_entry_and_continuation,
        test_pingpong_drain_into_transient_spike_resumes_lockstep,
        test_per_direction_quad_pl120_export_and_identities,
        test_per_direction_quad_pl120_report8_gate_integration,
    ):
        _fn()
        print(f"[PASS] {_fn.__name__}")
