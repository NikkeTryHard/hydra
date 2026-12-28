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


def _make_epsilon_batch(
    cohort: int,
    tick: int,
    *,
    b_s: int,
    n_opp: int,
    ev_m: int = 112,
    tr_m: int = 96,
    act_m: int = 48,
    row_offset: int = 0,
) -> dict[str, np.ndarray]:
    rc = np.zeros((b_s, 21), dtype=np.int32)
    for i in range(n_opp):
        rc[i, 0] = np.int32((cohort + 1) * 41 + tick * 17 + row_offset + i + 1)
    rel_attr = np.zeros((b_s, 39 + ev_m, 9), dtype=np.int16)
    rel_attr[:, 0, 2] = ev_m + 1
    return {
        "round_cat": rc,
        "event_cat": np.zeros((b_s, ev_m, 12), dtype=np.int32),
        "event_scalar": np.zeros((b_s, ev_m, 1), dtype=np.float32),
        "n_events": np.full((b_s,), ev_m, dtype=np.int32),
        "rel_attr": rel_attr,
        "trans_cat": np.zeros((b_s, tr_m, 18), dtype=np.int32),
        "action_col": np.zeros((b_s, act_m, 6), dtype=np.int32),
        "n_actions": np.full((b_s,), min(act_m, 14), dtype=np.int32),
    }


def _make_epsilon_prep(
    cohort: int,
    tick: int,
    *,
    b_s: int,
    n_alive: int,
    n_hero: int,
    n_opp: int,
    ev_m: int = 112,
    tr_m: int = 96,
    act_m: int = 48,
    n_strag: int = 0,
) -> dict[str, Any]:
    tok = np.zeros((b_s, 39, 128), dtype=np.uint16)
    for i in range(n_hero):
        tok[i, 0, 0] = np.uint16(((cohort + 1) * 79 + tick * 19 + i + 1) & 0xFFFF)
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
        ns = max(0, min(int(n_strag), int(n_opp) - 1))
        nm = int(n_opp) - ns
        prep["n_opp_main"] = nm
        prep["n_opp_strag"] = ns
        prep["opp_batch"] = _make_epsilon_batch(
            cohort, tick, b_s=b_s, n_opp=nm, ev_m=ev_m, tr_m=tr_m, act_m=act_m, row_offset=0
        )
        if ns > 0:
            prep["opp_batch_strag"] = _make_epsilon_batch(
                cohort,
                tick,
                b_s=min(b_s, 64) if b_s >= 64 else b_s,
                n_opp=ns,
                ev_m=112,
                tr_m=96,
                act_m=48,
                row_offset=nm,
            )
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
    warmup_on_cpu: bool = False,
    use_patched_adapter: bool = False,
    has_eps_force_max_bucket: bool = True,
) -> dict[str, Any]:
    """Run `evaluate_ext_tpu` against a deterministic mock pool and capture call traces."""
    tiny_cfg = V72ModelConfig.from_preset("5m", is_priv_qcritic=False, wire_version=6)
    resolved_default = (
        nn_buckets if nn_buckets else ext_mod.default_nn_buckets(cohort_batch, opp_type)
    )
    max_bucket = int(resolved_default[-1])

    step_log: list[tuple[int, int, Any, Any, Any]] = []
    opp_launch_sizes: list[int] = []
    opp_launch_batches: list[int] = []
    opp_shapes: list[tuple[int, int, int, int]] = []
    eps_warmup_shapes: list[tuple[int, int, int, int]] = []
    warmup_buckets_seen: list[tuple[int, ...]] = []
    p2_launch_sizes: list[int] = []
    single_hero_calls: list[tuple[int, int]] = []
    merged_hero_calls: list[tuple[int, int]] = []
    zero_ply_hero_batches: list[int] = []
    seen_init_opp_buckets: list[tuple[int, ...]] = []
    seen_step_opp_buckets: list[tuple[int, ...]] = []

    class _MockPool:
        def __init__(self) -> None:
            self.batch_per_cohort = int(cohort_batch)
            self.num_cohorts = 2
            self.packed_mortal = True
            self.ticks = [0, 0]
            self.last_n_p2 = [0, 0]
            if has_eps_force_max_bucket:
                self.epsilon_force_max_bucket = False

        def reset_ext_eval(self, **_kw: Any) -> None:
            self.ticks = [0, 0]
            self.last_n_p2 = [0, 0]

        def _prep(self, cohort: int) -> dict[str, Any]:
            t = self.ticks[cohort]
            if t >= int(max_ticks_by_cohort[cohort]):
                return {"cohort_done": True, "n_hero": 0, "n_opp": 0, "n_alive": 0}
            return prep_fn(cohort, t)

        def prepare_cohort_initial(self, cohort: int, _hb: Any, ob: Any) -> dict[str, Any]:
            seen_init_opp_buckets.append(tuple(int(x) for x in ob))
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
            ob: Any,
        ) -> dict[str, Any]:
            seen_step_opp_buckets.append(tuple(int(x) for x in ob))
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
            self, c: int, h: Any, o: Any, p2: Any, _hb: Any, ob: Any
        ) -> dict[str, Any]:
            return self._step(c, h, o, p2, ob)

        def step_and_prepare_epsilon(
            self, c: int, h: Any, o: Any, _hb: Any, ob: Any
        ) -> dict[str, Any]:
            return self._step(c, h, o, None, ob)

        def step_and_prepare_v72(self, c: int, h: Any, o: Any, _hb: Any, ob: Any) -> dict[str, Any]:
            return self._step(c, h, o, None, ob)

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

    class _MockArrayResult:
        """Thin wrapper supporting `.block_until_ready()` for warmup tests."""

        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def block_until_ready(self) -> np.ndarray:
            return self._arr

        def __array__(self, dtype: Any = None) -> np.ndarray:
            return np.asarray(self._arr, dtype=dtype)

    class _MockOppAdapter:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self.opp_type = opp_type
            self.use_pallas = False
            self.use_packed_mortal = True
            self.opp_wire_version = 6
            self.opp_v72_cfg = None
            self.eps_jit_2d = None
            self.eps_jit_flat = None
            self._max_allowed_opp_b = max_bucket

        def warmup_buckets(self, b_seq: Any, _p2b: Any) -> None:
            b_tup = tuple(int(x) for x in b_seq)
            warmup_buckets_seen.append(b_tup)
            if b_tup:
                self._max_allowed_opp_b = max(self._max_allowed_opp_b, b_tup[-1])

        def _eps_batch_to_act(
            self, ob: dict[str, Any]
        ) -> tuple[tuple[int, int, int, int], np.ndarray]:
            rc = np.asarray(ob["round_cat"])
            ev_m = int(np.asarray(ob["event_cat"]).shape[1])
            tr_m = int(np.asarray(ob["trans_cat"]).shape[1])
            act_m = int(np.asarray(ob["action_col"]).shape[1])
            shp = (int(rc.shape[0]), ev_m, tr_m, act_m)
            return shp, (rc[:, 0] % 48).astype(np.int32)

        def stage_to_device(self, prep: dict[str, Any], _is_cpu: bool) -> Any:
            n_o = int(prep.get("n_opp", 0))
            if n_o <= 0:
                return None
            assert n_o <= self._max_allowed_opp_b, (
                f"Opponent launch overflowed max_bucket: {n_o} > {self._max_allowed_opp_b}"
            )
            if opp_type == "epsilon760":
                ob_main = prep["opp_batch"]
                shp_m, arr_m = self._eps_batch_to_act(ob_main)
                raw_strag = prep.get("opp_batch_strag")
                n_strag = int(prep.get("n_opp_strag", 0))
                if raw_strag is not None and n_strag > 0:
                    n_main = int(prep.get("n_opp_main", n_o - n_strag))
                    shp_s, arr_s = self._eps_batch_to_act(raw_strag)
                    return ("split", n_o, shp_m, arr_m, n_main, shp_s, arr_s, n_strag)
                is_warmup = bool(
                    int(np.asarray(ob_main["round_cat"])[:, 0].sum()) == 0
                    and n_o == int(np.asarray(ob_main["round_cat"]).shape[0])
                )
                return ("eps", n_o, shp_m, arr_m, is_warmup)
            if opp_type == "mortal0308":
                if "opp_obs_bin" in prep:
                    arr = (np.asarray(prep["opp_obs_bin"])[:, 0, 0] % 46).astype(np.int32)
                else:
                    arr = (np.asarray(prep["opp_obs"])[:, 0, 0].astype(np.int64) % 46).astype(
                        np.int32
                    )
            else:
                arr = (np.asarray(prep["opp_tok_pad128_u16"])[:, 0, 0] % 32).astype(np.int32)
            assert int(arr.shape[0]) <= self._max_allowed_opp_b
            return ("std", n_o, int(arr.shape[0]), arr)

        def launch_staged(self, staged: Any) -> Any:
            if staged is None:
                return None
            tag = staged[0]
            if tag == "split":
                _, n_o, shp_m, arr_m, n_main, shp_s, arr_s, n_strag = staged
                opp_launch_sizes.append(n_o)
                opp_shapes.append(shp_m)
                opp_shapes.append(shp_s)
                return ("split", arr_m, n_main, arr_s, n_strag)
            if tag == "eps":
                _, n_o, shp_m, arr_m, is_warmup = staged
                if is_warmup:
                    eps_warmup_shapes.append(shp_m)
                    return _MockArrayResult(arr_m)
                opp_launch_sizes.append(n_o)
                opp_shapes.append(shp_m)
                return arr_m
            _, n_o, b_o, arr = staged
            opp_launch_sizes.append(n_o)
            opp_launch_batches.append(b_o)
            return arr

        def put_and_launch(self, prep: dict[str, Any], is_cpu: bool) -> Any:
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
        warmup_on_cpu=warmup_on_cpu,
    )
    mock_pool = _MockPool()
    mock_dev = types.SimpleNamespace(platform="cpu", device_kind="cpu")
    adapter_ctx = (
        patch.object(ext_mod, "_OpponentAdapter", _MockOppAdapter)
        if use_patched_adapter
        else patch.object(ext_mod, "_OpponentAdapter", ext_mod._OpponentAdapter)
    )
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
        adapter_ctx,
    ):
        ext_mod.evaluate_ext_tpu(
            cfg_e,
            pool=mock_pool,
            opp_adapter_override=None if use_patched_adapter else _MockOppAdapter(),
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
        "opp_launch_batches": opp_launch_batches,
        "opp_shapes": opp_shapes,
        "eps_warmup_shapes": eps_warmup_shapes,
        "warmup_buckets_seen": warmup_buckets_seen,
        "p2_launch_sizes": p2_launch_sizes,
        "single_hero_calls": single_hero_calls,
        "merged_hero_calls": merged_hero_calls,
        "zero_ply_hero_batches": zero_ply_hero_batches,
        "seen_init_opp_buckets": seen_init_opp_buckets,
        "seen_step_opp_buckets": seen_step_opp_buckets,
        "pool_epsilon_force_max_bucket": getattr(mock_pool, "epsilon_force_max_bucket", None),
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


def test_epsilon760_search_lockstep_hero_merge_and_unmerged_opp_parity() -> None:
    """Epsilon-760 search merges Hero in lockstep, keeps Opp unmerged (0 new shapes), bit-exact."""
    buckets = (32, 64, 128, 256, 384, 512, 576, 1024)

    # Scenario 1: realistic 1024-per-cohort search with:
    # - tick 0: n_hero=500+500=1000 <= 1024, n_opp=524+524=1048 > 1024 (unmerged opp stays <= 1024,
    #   so Hero MUST stay merged!)
    # - tick 1: transient n_hero=530+530=1060 > 1024 spike -> unmerged fallback, automatic resume!
    # - tick 2: empty-hero on cohort 0 + empty-opp on cohort 1 edge tick inside lockstep
    # - ticks 3..5: merged lockstep until cohort 1 finishes early at tick 4, then clean single drain
    def _prep_eps_1024(cohort: int, tick: int) -> dict[str, Any]:
        if tick == 0:
            nh, no, bs = 500, 524, 576
        elif tick == 1:
            nh, no, bs = 530, 470, 576
        elif tick == 2:
            nh = 0 if cohort == 0 else 400
            no = 400 if cohort == 0 else 0
            bs = 512
        else:
            nh, no, bs = 450, 450, 512
        return _make_epsilon_prep(
            cohort,
            tick,
            b_s=bs,
            n_alive=1024,
            n_hero=nh,
            n_opp=no,
            ev_m=112,
            tr_m=96,
            act_m=48,
        )

    res_search = _run_mock_eval(
        opp_type="epsilon760",
        cohort_batch=1024,
        nn_buckets=buckets,
        prep_fn=_prep_eps_1024,
        selector_mode="merged",
        max_ticks_by_cohort=(6, 4),
    )
    res_unm_ref = _run_mock_eval(
        opp_type="epsilon760",
        cohort_batch=1024,
        nn_buckets=buckets,
        prep_fn=_prep_eps_1024,
        selector_mode="single_only",
        max_ticks_by_cohort=(6, 4),
    )

    # 100% bit-exact per-cohort actions across every tick including early cohort-1 completion.
    assert res_search["per_cohort"] == res_unm_ref["per_cohort"]
    mrg_hero_calls = len(res_search["merged_hero_calls"]) + len(res_search["single_hero_calls"])
    unm_hero_calls = len(res_unm_ref["single_hero_calls"])
    assert len(res_search["merged_hero_calls"]) >= 3
    assert mrg_hero_calls < unm_hero_calls
    assert all(h0 + h1 <= 1024 for h0, h1 in res_search["merged_hero_calls"])
    # Tick 0 (n_opp=524+524=1048 > 1024) MUST merge Hero while keeping opp unmerged!
    assert (500, 500) in res_search["merged_hero_calls"]
    # Epsilon opp stays strictly unmerged: exact same launch count and 0 new opp shapes!
    assert len(res_search["opp_launch_sizes"]) == len(res_unm_ref["opp_launch_sizes"])
    assert sorted(res_search["opp_launch_sizes"]) == sorted(res_unm_ref["opp_launch_sizes"])
    assert set(res_search["opp_shapes"]) == set(res_unm_ref["opp_shapes"])
    assert res_search["pool_epsilon_force_max_bucket"] is True
    assert all(b == (64, 256, 512, 1024) for b in res_search["seen_init_opp_buckets"])
    assert all(b == (64, 256, 512, 1024) for b in res_search["seen_step_opp_buckets"])

    # 0-ply Epsilon AND single-only selector MUST remain 100% unchanged (no lockstep, no fmb).
    res_0ply = _run_mock_eval(
        opp_type="epsilon760",
        cohort_batch=1024,
        nn_buckets=buckets,
        prep_fn=_prep_eps_1024,
        selector_mode="none",
        max_ticks_by_cohort=(6, 4),
    )
    assert res_0ply["per_cohort"] == res_unm_ref["per_cohort"]
    assert res_0ply["merged_hero_calls"] == []
    assert len(res_0ply["zero_ply_hero_batches"]) == unm_hero_calls
    assert res_0ply["pool_epsilon_force_max_bucket"] is False
    assert res_unm_ref["pool_epsilon_force_max_bucket"] is False
    assert all(b == buckets for b in res_0ply["seen_init_opp_buckets"])
    assert all(b == buckets for b in res_0ply["seen_step_opp_buckets"])
    assert all(b == buckets for b in res_unm_ref["seen_init_opp_buckets"])

    # Scenario 2: tick-0 transient n_hero spike + split straggler opp batch inside lockstep.
    def _prep_eps_tick0_spike_and_split(cohort: int, tick: int) -> dict[str, Any]:
        nh = 20 if tick == 0 else 4
        return _make_epsilon_prep(
            cohort,
            tick,
            b_s=32,
            n_alive=10,
            n_hero=nh,
            n_opp=6,
            ev_m=64 if tick == 2 else 112,
            tr_m=64 if tick == 2 else 96,
            act_m=48,
            n_strag=2 if tick == 2 else 0,
        )

    res_split_m = _run_mock_eval(
        opp_type="epsilon760",
        cohort_batch=32,
        nn_buckets=(8, 16, 32),
        prep_fn=_prep_eps_tick0_spike_and_split,
        selector_mode="merged",
        max_ticks_by_cohort=(5, 4),
    )
    res_split_ref = _run_mock_eval(
        opp_type="epsilon760",
        cohort_batch=32,
        nn_buckets=(8, 16, 32),
        prep_fn=_prep_eps_tick0_spike_and_split,
        selector_mode="single_only",
        max_ticks_by_cohort=(5, 4),
    )
    assert res_split_m["per_cohort"] == res_split_ref["per_cohort"]
    assert len(res_split_m["merged_hero_calls"]) >= 3
    assert all(h0 + h1 <= 32 for h0, h1 in res_split_m["merged_hero_calls"])
    assert len(res_split_m["opp_launch_sizes"]) == len(res_split_ref["opp_launch_sizes"])
    assert set(res_split_m["opp_shapes"]) == set(res_split_ref["opp_shapes"])


def test_epsilon760_search_cold_warmup_cut_vs_zero_ply() -> None:
    """Search mode cuts Epsilon cold warmup 24 -> 4 compiles while 0-ply stays 24 compiles."""
    # Direct helper checks across cohort sizes (including extra 1152 hero bucket).
    assert ext_mod._resolve_eps_search_opp_buckets(
        (32, 64, 128, 256, 384, 512, 576, 1024), 1024
    ) == (64, 256, 512, 1024)
    assert ext_mod._resolve_eps_search_opp_buckets(
        (32, 64, 128, 256, 384, 512, 576, 1024, 1152), 1024
    ) == (64, 256, 512, 1024)
    assert ext_mod._resolve_eps_search_opp_buckets(
        (32, 64, 128, 256, 384, 512, 576, 1024, 2048), 2048
    ) == (64, 256, 512, 1024, 2048)
    assert ext_mod._resolve_eps_search_opp_buckets((32, 64, 128, 256, 384, 512), 512) == (
        64,
        256,
        512,
    )
    assert ext_mod._resolve_eps_search_opp_buckets((8, 16, 32), 32) == (8, 16, 32)

    assert ext_mod._resolve_eps_warmup_plan((64, 256, 512, 1024), force_max_bucket=True) == (
        (64, 256, 512, 1024),
        ((112, 96, 48),),
    )
    assert ext_mod._resolve_eps_warmup_plan(
        (32, 64, 128, 256, 384, 512, 576, 1024), force_max_bucket=False
    ) == (
        (32, 64, 128, 256, 384, 512, 576, 1024),
        ((32, 48, 48), (64, 64, 48), (112, 96, 48)),
    )

    def _prep_warm(cohort: int, tick: int) -> dict[str, Any]:
        return _make_epsilon_prep(cohort, tick, b_s=64, n_alive=32, n_hero=12, n_opp=12)

    # 1) Search mode (merged selector, cohort_batch=1024, default buckets): 4 warmup compiles!
    res_search = _run_mock_eval(
        opp_type="epsilon760",
        cohort_batch=1024,
        nn_buckets=(),
        prep_fn=_prep_warm,
        selector_mode="merged",
        max_ticks_by_cohort=(3, 3),
        warmup_on_cpu=True,
        use_patched_adapter=True,
    )
    assert res_search["pool_epsilon_force_max_bucket"] is True
    assert res_search["eps_warmup_shapes"] == [
        (64, 112, 96, 48),
        (256, 112, 96, 48),
        (512, 112, 96, 48),
        (1024, 112, 96, 48),
    ]

    # 2) 0-ply mode (cohort_batch=1024, default buckets): 24 warmup compiles (100% unchanged)!
    res_0ply = _run_mock_eval(
        opp_type="epsilon760",
        cohort_batch=1024,
        nn_buckets=(),
        prep_fn=_prep_warm,
        selector_mode="none",
        max_ticks_by_cohort=(3, 3),
        warmup_on_cpu=True,
        use_patched_adapter=True,
    )
    assert res_0ply["pool_epsilon_force_max_bucket"] is False
    expected_0ply = [
        (bi, ev, tr, act)
        for bi in (32, 64, 128, 256, 384, 512, 576, 1024)
        for ev, tr, act in ((32, 48, 48), (64, 64, 48), (112, 96, 48))
    ]
    assert res_0ply["eps_warmup_shapes"] == expected_0ply

    # 3) Legacy pool without `epsilon_force_max_bucket`: fail-safe 4 x 3 = 12 warmup compiles.
    res_legacy = _run_mock_eval(
        opp_type="epsilon760",
        cohort_batch=1024,
        nn_buckets=(),
        prep_fn=_prep_warm,
        selector_mode="merged",
        max_ticks_by_cohort=(3, 3),
        warmup_on_cpu=True,
        use_patched_adapter=True,
        has_eps_force_max_bucket=False,
    )
    assert res_legacy["pool_epsilon_force_max_bucket"] is None
    assert len(res_legacy["eps_warmup_shapes"]) == 12


def test_search_merged_opp_1152_headroom_and_hero_bucket_alignment() -> None:
    """Default search Mortal adds internal 1152 opp headroom while keeping hero_buckets aligned."""
    # `default_nn_buckets` stays aligned with `search_v8_tpu.py` `hero_buckets` (no XLA mismatch).
    assert ext_mod.default_nn_buckets(1024, "mortal0308") == (
        32,
        64,
        128,
        256,
        384,
        512,
        640,
        1024,
    )
    assert ext_mod.default_nn_buckets(1024, "v72") == (32, 64, 128, 256, 384, 512, 576, 1024)

    base_m = ext_mod.default_nn_buckets(1024, "mortal0308")
    assert ext_mod._resolve_merged_opp_buckets(
        base_m,
        1024,
        "mortal0308",
        has_merged_hero_selector=True,
        explicit_nn_buckets=False,
        has_opp_adapter_override=False,
    ) == (*base_m, 1152)
    assert (
        ext_mod._resolve_merged_opp_buckets(
            base_m,
            1024,
            "mortal0308",
            has_merged_hero_selector=False,
            explicit_nn_buckets=False,
            has_opp_adapter_override=False,
        )
        == base_m
    )
    assert (
        ext_mod._resolve_merged_opp_buckets(
            base_m,
            1024,
            "mortal0308",
            has_merged_hero_selector=True,
            explicit_nn_buckets=True,
            has_opp_adapter_override=False,
        )
        == base_m
    )
    assert (
        ext_mod._resolve_merged_opp_buckets(
            base_m,
            1024,
            "epsilon760",
            has_merged_hero_selector=True,
            explicit_nn_buckets=False,
            has_opp_adapter_override=False,
        )
        == base_m
    )

    # End-to-end Mortal search with default `nn_buckets=()` and patched `_OpponentAdapter`:
    # - tick 0: n_hero=500+500=1000 <= 1024, n_opp=524+524=1048 in (1024, 1152] -> STAYS MERGED!
    # - tick 1: n_hero=520+520=1040 > 1024 -> safely respects max_hero_bucket=1024!
    # - ticks 2..4: resumes lockstep cleanly with 100% bit-exact parity.
    def _prep_mortal_1152(cohort: int, tick: int) -> dict[str, Any]:
        if tick == 0:
            nh, no = 500, 524
        elif tick == 1:
            nh, no = 520, 480
        else:
            nh, no = 490, 510
        return _make_mortal_prep(cohort, tick, b_s=524, n_alive=1024, n_hero=nh, n_opp=no)

    res_m = _run_mock_eval(
        opp_type="mortal0308",
        cohort_batch=1024,
        nn_buckets=(),
        prep_fn=_prep_mortal_1152,
        selector_mode="merged",
        max_ticks_by_cohort=(5, 4),
        warmup_on_cpu=True,
        use_patched_adapter=True,
    )
    res_ref = _run_mock_eval(
        opp_type="mortal0308",
        cohort_batch=1024,
        nn_buckets=(),
        prep_fn=_prep_mortal_1152,
        selector_mode="single_only",
        max_ticks_by_cohort=(5, 4),
        warmup_on_cpu=True,
        use_patched_adapter=True,
    )
    assert res_m["per_cohort"] == res_ref["per_cohort"]
    assert res_m["warmup_buckets_seen"] == [(*base_m, 1152)]
    assert (500, 500) in res_m["merged_hero_calls"]
    assert 1048 in res_m["opp_launch_sizes"]
    assert 1152 in res_m["opp_launch_batches"]
    assert all(h0 + h1 <= 1024 for h0, h1 in res_m["merged_hero_calls"])


def _run_hard_accum_sim(
    *,
    opp_type: str,
    cohort_scripts: list[list[list[tuple[str, bool, int]]]],
    cohort_batch: int = 16,
    nn_buckets: tuple[int, ...] = (8, 16),
    flush_threshold: int = 5,
    hard_accum_enabled: bool = True,
    legacy_selector: bool = False,
    omit_flush_method: bool = False,
    enable_p2: bool = False,
    with_replay_logger: bool = False,
    max_ticks: int = 0,
    spike_hero_on_step: dict[tuple[int, int], int] | None = None,
) -> dict[str, Any]:
    """Run `evaluate_ext_tpu` on a stateful pause/unpause mock pool enforcing C++ invariants."""
    tiny_cfg = V72ModelConfig.from_preset("5m", is_priv_qcritic=False, wire_version=6)
    n_cohorts = len(cohort_scripts)
    max_bucket = int(nn_buckets[-1])
    total_games_cfg = 4

    allow_pause_true_calls = 0
    allow_pause_kw_passed = 0
    unpause_calls: list[tuple[int, list[int], list[int]]] = []
    event_log: list[tuple[str, int, int]] = []
    max_paused_observed = 0
    n_paused_on_unmerged_call: list[int] = []
    step_counts = [0] * n_cohorts
    accum_call_sizes: list[int] = []
    accum_force_flushes: list[bool] = []
    exit_flush_calls = 0
    paused_total = 0
    flushed_waves = 0
    baseline_hard_waves = 0
    per_game_actions: list[list[list[tuple[int, str, int]]]] = [
        [[] for _ in cohort_scripts[c]] for c in range(n_cohorts)
    ]

    class _StatefulAccumPool:
        def __init__(self) -> None:
            self.batch_per_cohort = int(cohort_batch)
            self.num_cohorts = int(n_cohorts)
            self.packed_mortal = True
            self.epsilon_force_max_bucket = False
            self.turn_idx: list[list[int]] = []
            self.paused: list[list[bool]] = []
            self.pending_unpause_act: list[dict[int, int]] = []
            self.cur_hero_lanes: list[list[int]] = []
            self.cur_opp_lanes: list[list[int]] = []
            self.last_p2_slots: list[list[int]] = []
            self.reset_ext_eval()

        def reset_ext_eval(self, **_kw: Any) -> None:
            self.turn_idx = [[0 for _ in cohort_scripts[c]] for c in range(n_cohorts)]
            self.paused = [[False for _ in cohort_scripts[c]] for c in range(n_cohorts)]
            self.pending_unpause_act = [{} for _ in range(n_cohorts)]
            self.cur_hero_lanes = [[] for _ in range(n_cohorts)]
            self.cur_opp_lanes = [[] for _ in range(n_cohorts)]
            self.last_p2_slots = [[] for _ in range(n_cohorts)]

        def n_paused_of(self, cohort: int) -> int:
            return sum(1 for p in self.paused[cohort] if p)

        def unpause_lanes_with_actions(
            self, cohort_idx: int, lanes_i32: np.ndarray, mahcu_actions_i32: np.ndarray
        ) -> None:
            c = int(cohort_idx)
            lanes_l = np.asarray(lanes_i32, dtype=np.int32).reshape(-1).tolist()
            acts_l = np.asarray(mahcu_actions_i32, dtype=np.int32).reshape(-1).tolist()
            assert len(lanes_l) == len(acts_l)
            unpause_calls.append((c, lanes_l, acts_l))
            event_log.append(("unpause", c, self.n_paused_of(c)))
            for g, a in zip(lanes_l, acts_l):
                assert self.paused[c][g], f"Unpausing non-paused lane c={c}, g={g}"
                assert g not in self.cur_hero_lanes[c], f"Paused lane leaked into hero_nn: {g}"
                self.paused[c][g] = False
                self.pending_unpause_act[c][g] = int(a)

        def _build_prep(self, cohort: int) -> dict[str, Any]:
            nonlocal max_paused_observed
            scripts = cohort_scripts[cohort]
            alive_lanes = [g for g, sc in enumerate(scripts) if self.turn_idx[cohort][g] < len(sc)]
            n_alive = len(alive_lanes)
            n_paused = self.n_paused_of(cohort)
            max_paused_observed = max(max_paused_observed, n_paused)
            if n_alive == 0:
                assert n_paused == 0, f"cohort_done with n_paused={n_paused}"
                self.cur_hero_lanes[cohort] = []
                self.cur_opp_lanes[cohort] = []
                return {"cohort_done": True, "n_alive": 0, "n_paused": 0, "n_hero": 0, "n_opp": 0}

            h_lanes: list[int] = []
            o_lanes: list[int] = []
            for g in alive_lanes:
                if self.paused[cohort][g]:
                    continue
                kind, _is_hard, _val = scripts[g][self.turn_idx[cohort][g]]
                if kind == "hero":
                    h_lanes.append(g)
                else:
                    o_lanes.append(g)
            self.cur_hero_lanes[cohort] = h_lanes
            self.cur_opp_lanes[cohort] = o_lanes

            extra_h = (
                int(spike_hero_on_step.get((cohort, step_counts[cohort]), 0))
                if spike_hero_on_step is not None
                else 0
            )
            n_h_real = len(h_lanes)
            n_h_rep = n_h_real + extra_h
            n_o = len(o_lanes)
            b_s = max(max_bucket, n_h_rep, n_o, 1)

            tok = np.zeros((b_s, 39, 128), dtype=np.uint16)
            for slot, g in enumerate(h_lanes):
                _k, is_hard, val = scripts[g][self.turn_idx[cohort][g]]
                tok[slot, 0, 0] = np.uint16(val & 0xFFFF)
                tok[slot, 0, 1] = np.uint16(1 if is_hard else 0)
            for slot in range(n_h_real, n_h_rep):
                tok[slot, 0, 0] = np.uint16(1)
                tok[slot, 0, 1] = np.uint16(0)

            h_nn_arr = np.full((n_h_rep,), -1, dtype=np.int32)
            for slot, g in enumerate(h_lanes):
                h_nn_arr[slot] = np.int32(g)

            prep: dict[str, Any] = {
                "cohort_done": False,
                "n_alive": int(n_alive),
                "n_paused": int(n_paused),
                "n_hero": int(n_h_rep),
                "n_opp": int(n_o),
                "b_hero": int(b_s),
                "b_opp": int(b_s),
                "hero_nn_lanes": h_nn_arr,
                "hero_tok_pad128_u16": tok,
                "hero_events_u32": np.zeros((b_s, 72), dtype=np.uint32),
                "hero_event_lens": np.zeros((b_s,), dtype=np.int32),
                "hero_desc_bk": np.full((b_s, 32, 16), -1, dtype=np.int8),
                "hero_legal_counts": np.full((b_s,), 4, dtype=np.int32),
            }
            if n_o > 0:
                if opp_type == "mortal0308":
                    ob = np.zeros((b_s, 34, 15), dtype=np.uint32)
                    oc = np.zeros((b_s, 34, 14), dtype=np.float32)
                    for slot, g in enumerate(o_lanes):
                        _k, _h, val = scripts[g][self.turn_idx[cohort][g]]
                        ob[slot, 0, 0] = np.uint32(val)
                    prep["opp_obs_bin"] = ob
                    prep["opp_obs_cont"] = oc
                    prep["opp_mask46"] = np.ones((b_s, 46), dtype=np.uint8)
                else:
                    rc = np.zeros((b_s, 21), dtype=np.int32)
                    for slot, g in enumerate(o_lanes):
                        _k, _h, val = scripts[g][self.turn_idx[cohort][g]]
                        rc[slot, 0] = np.int32(val)
                    rel_attr = np.zeros((b_s, 39 + 112, 9), dtype=np.int16)
                    rel_attr[:, 0, 2] = 113
                    prep["opp_batch"] = {
                        "round_cat": rc,
                        "event_cat": np.zeros((b_s, 112, 12), dtype=np.int32),
                        "event_scalar": np.zeros((b_s, 112, 1), dtype=np.float32),
                        "n_events": np.full((b_s,), 112, dtype=np.int32),
                        "rel_attr": rel_attr,
                        "trans_cat": np.zeros((b_s, 96, 18), dtype=np.int32),
                        "action_col": np.zeros((b_s, 48, 6), dtype=np.int32),
                        "n_actions": np.full((b_s,), 14, dtype=np.int32),
                    }
            return prep

        def prepare_cohort_initial(self, cohort: int, _hb: Any, _ob: Any) -> dict[str, Any]:
            return self._build_prep(cohort)

        def check_mortal_pass2(self, cohort: int, opp_act: np.ndarray, _p2b: Any) -> dict[str, Any]:
            event_log.append(("check_p2", int(cohort), self.n_paused_of(int(cohort))))
            if enable_p2 and opp_act.size > 0:
                p2_slots = [i for i in range(int(opp_act.size)) if (int(opp_act[i]) % 2) == 1]
                if p2_slots:
                    n_p2 = len(p2_slots)
                    self.last_p2_slots[cohort] = p2_slots
                    b_p2 = max(8, n_p2)
                    ob = np.zeros((b_p2, 34, 15), dtype=np.uint32)
                    oc = np.zeros((b_p2, 34, 14), dtype=np.float32)
                    for idx_p2, slot in enumerate(p2_slots):
                        ob[idx_p2, 0, 0] = np.uint32(int(opp_act[slot]) + 17 * (cohort + 1))
                    return {
                        "n_pass2": n_p2,
                        "b_pass2": b_p2,
                        "obs_bin": ob,
                        "obs_cont": oc,
                        "mask46": np.ones((b_p2, 46), dtype=np.uint8),
                    }
            self.last_p2_slots[cohort] = []
            return {"n_pass2": 0, "b_pass2": 0}

        def _step_impl(
            self,
            cohort: int,
            h: np.ndarray | None,
            o: np.ndarray | None,
            p2: np.ndarray | None,
            allow_pause_neg1: bool,
        ) -> dict[str, Any]:
            nonlocal allow_pause_true_calls
            event_log.append(("step", int(cohort), self.n_paused_of(int(cohort))))
            if allow_pause_neg1:
                allow_pause_true_calls += 1
            h_lanes = list(self.cur_hero_lanes[cohort])
            o_lanes = list(self.cur_opp_lanes[cohort])

            # Strictly mirror C++ ExtEvalPool null-pointer guards.
            if h_lanes:
                assert h is not None and int(np.asarray(h).size) >= len(h_lanes), (
                    f"C++ contract violation: h is None/short for n_hero={len(h_lanes)}"
                )
                h_arr = np.asarray(h, dtype=np.int32).reshape(-1)
                for slot, g in enumerate(h_lanes):
                    act = int(h_arr[slot])
                    if act == -1:
                        assert allow_pause_neg1, (
                            f"C++ contract violation: -1 passed with allow_pause_neg1=False (c={cohort}, g={g})"
                        )
                        self.paused[cohort][g] = True
                    else:
                        t_i = self.turn_idx[cohort][g]
                        per_game_actions[cohort][g].append((t_i, "hero", act))
                        self.turn_idx[cohort][g] = t_i + 1

            if o_lanes:
                assert o is not None and int(np.asarray(o).size) >= len(o_lanes), (
                    f"C++ contract violation: o is None/short for n_opp={len(o_lanes)}"
                )
                o_arr = np.asarray(o, dtype=np.int32).reshape(-1)
                p2_slots = list(self.last_p2_slots[cohort])
                self.last_p2_slots[cohort] = []
                p2_by_slot: dict[int, int] = {}
                if p2_slots:
                    assert p2 is not None and int(np.asarray(p2).size) >= len(p2_slots), (
                        f"C++ contract violation: p2 is None/short for n_p2={len(p2_slots)}"
                    )
                    p2_arr = np.asarray(p2, dtype=np.int32).reshape(-1)
                    for idx_p2, slot in enumerate(p2_slots):
                        p2_by_slot[slot] = int(p2_arr[idx_p2])
                for slot, g in enumerate(o_lanes):
                    act = int(o_arr[slot])
                    if slot in p2_by_slot:
                        act = act * 100 + p2_by_slot[slot]
                    t_i = self.turn_idx[cohort][g]
                    per_game_actions[cohort][g].append((t_i, "opp", act))
                    self.turn_idx[cohort][g] = t_i + 1
            else:
                self.last_p2_slots[cohort] = []

            # Commit any lanes unpaused via `unpause_lanes_with_actions` right before this step.
            unp_map = self.pending_unpause_act[cohort]
            if unp_map:
                for g, act in sorted(unp_map.items()):
                    t_i = self.turn_idx[cohort][g]
                    per_game_actions[cohort][g].append((t_i, "hero", int(act)))
                    self.turn_idx[cohort][g] = t_i + 1
                self.pending_unpause_act[cohort] = {}

            step_counts[cohort] += 1
            return self._build_prep(cohort)

        def step_and_prepare_mortal(
            self,
            c: int,
            h: Any,
            o: Any,
            p2: Any,
            _hb: Any,
            _ob: Any,
            **kw: Any,
        ) -> dict[str, Any]:
            nonlocal allow_pause_kw_passed
            if "allow_pause_neg1" in kw:
                allow_pause_kw_passed += 1
            return self._step_impl(c, h, o, p2, bool(kw.get("allow_pause_neg1", False)))

        def step_and_prepare_epsilon(
            self,
            c: int,
            h: Any,
            o: Any,
            _hb: Any,
            _ob: Any,
            **kw: Any,
        ) -> dict[str, Any]:
            nonlocal allow_pause_kw_passed
            if "allow_pause_neg1" in kw:
                allow_pause_kw_passed += 1
            return self._step_impl(c, h, o, None, bool(kw.get("allow_pause_neg1", False)))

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
                "games_finished": total_games_cfg,
                "games_timed_out": 0,
            }

    mock_pool = _StatefulAccumPool()

    class _SimOppAdapter:
        def __init__(self) -> None:
            self.opp_type = opp_type
            self.use_pallas = False
            self.use_packed_mortal = True
            self.opp_wire_version = 6
            self.opp_v72_cfg = None

        def warmup_buckets(self, _b: Any, _p2b: Any) -> None:
            return None

        def stage_to_device(self, prep: dict[str, Any], _is_cpu: bool) -> np.ndarray | None:
            n_o = int(prep.get("n_opp", 0))
            if n_o <= 0:
                return None
            if opp_type == "mortal0308":
                return (np.asarray(prep["opp_obs_bin"])[:, 0, 0] % 46).astype(np.int32)
            return (np.asarray(prep["opp_batch"]["round_cat"])[:, 0] % 48).astype(np.int32)

        def launch_staged(self, staged: np.ndarray | None) -> np.ndarray | None:
            return staged

        def put_and_launch(self, prep: dict[str, Any], is_cpu: bool) -> np.ndarray | None:
            return self.launch_staged(self.stage_to_device(prep, is_cpu))

        def launch_mortal_p2(self, p2: dict[str, Any], _is_cpu: bool) -> np.ndarray:
            return (np.asarray(p2["obs_bin"])[:, 0, 0] % 46).astype(np.int32)

    def _eval_hero_prep_immediate(prep: dict[str, Any]) -> tuple[np.ndarray, int]:
        nh = int(prep["n_hero"])
        tok = np.asarray(prep["hero_tok_pad128_u16"])
        out = np.zeros((nh,), dtype=np.int32)
        n_hard = 0
        for i in range(nh):
            val = int(tok[i, 0, 0])
            is_h = int(tok[i, 0, 1]) != 0
            if is_h:
                out[i] = (val % 4) + 10
                n_hard += 1
            else:
                out[i] = val % 4
        return out, n_hard

    class _BaseMergedSelector:
        def __call__(self, cohort: int, prep: dict[str, Any]) -> np.ndarray:
            nonlocal baseline_hard_waves
            n_p_now = mock_pool.n_paused_of(cohort)
            n_paused_on_unmerged_call.append(n_p_now)
            event_log.append(("hero_call", int(cohort), n_p_now))
            acts, n_h = _eval_hero_prep_immediate(prep)
            if n_h > 0:
                baseline_hard_waves += 1
            return acts

        def select_merged_cohort_actions(
            self, cohort_preps: list[tuple[int, dict[str, Any]]]
        ) -> list[np.ndarray]:
            nonlocal baseline_hard_waves
            res: list[np.ndarray] = []
            any_hard = False
            for _c, prep in cohort_preps:
                acts, n_h = _eval_hero_prep_immediate(prep)
                if n_h > 0:
                    any_hard = True
                res.append(acts)
            if any_hard:
                baseline_hard_waves += 1
            return res

    class _AccumSelector(_BaseMergedSelector):
        def __init__(self) -> None:
            self.hard_root_accum_enabled = bool(hard_accum_enabled)
            self.pending: dict[int, list[tuple[int, int]]] = {}

        def _drain_pending(self) -> dict[int, tuple[np.ndarray, np.ndarray]]:
            out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for c_i, items in list(self.pending.items()):
                if items:
                    lanes = np.array([g for g, _a in items], dtype=np.int32)
                    acts = np.array([a for _g, a in items], dtype=np.int32)
                    out[c_i] = (lanes, acts)
            self.pending.clear()
            return out

        def step_or_accumulate_merged(
            self,
            cohort_preps: list[tuple[int, dict[str, Any]]],
            *,
            force_flush: bool = False,
            allow_pause: bool = True,
        ) -> tuple[list[np.ndarray], dict[int, tuple[np.ndarray, np.ndarray]]]:
            nonlocal paused_total, flushed_waves
            accum_call_sizes.append(len(cohort_preps))
            accum_force_flushes.append(bool(force_flush))

            new_hard_count = 0
            for _c, prep in cohort_preps:
                nh = int(prep.get("n_hero", 0))
                tok = np.asarray(prep["hero_tok_pad128_u16"])
                for i in range(nh):
                    if int(tok[i, 0, 1]) != 0:
                        new_hard_count += 1
            cur_pend = sum(len(v) for v in self.pending.values())
            should_flush = (
                bool(force_flush)
                or (not bool(allow_pause))
                or ((cur_pend + new_hard_count) >= int(flush_threshold))
            )

            h_acts_list: list[np.ndarray] = []
            unpause_by_cohort: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            if should_flush:
                if cur_pend > 0 or new_hard_count > 0:
                    flushed_waves += 1
                unpause_by_cohort = self._drain_pending()
                for _c, prep in cohort_preps:
                    acts, _nh = _eval_hero_prep_immediate(prep)
                    h_acts_list.append(acts)
            else:
                for c_idx, prep in cohort_preps:
                    nh = int(prep.get("n_hero", 0))
                    tok = np.asarray(prep["hero_tok_pad128_u16"])
                    lanes = np.asarray(prep["hero_nn_lanes"], dtype=np.int32)
                    out = np.zeros((nh,), dtype=np.int32)
                    for i in range(nh):
                        val = int(tok[i, 0, 0])
                        is_h = int(tok[i, 0, 1]) != 0
                        if is_h:
                            out[i] = -1
                            self.pending.setdefault(int(c_idx), []).append(
                                (int(lanes[i]), (val % 4) + 10)
                            )
                            paused_total += 1
                        else:
                            out[i] = val % 4
                    h_acts_list.append(out)
            return h_acts_list, unpause_by_cohort

        def flush_pending_hard_actions(self) -> dict[int, tuple[np.ndarray, np.ndarray]]:
            nonlocal exit_flush_calls, flushed_waves
            exit_flush_calls += 1
            event_log.append(
                ("exit_flush", -1, sum(mock_pool.n_paused_of(c) for c in range(n_cohorts)))
            )
            cur_pend = sum(len(v) for v in self.pending.values())
            if cur_pend > 0:
                flushed_waves += 1
            return self._drain_pending()

    class _NoFlushAccumSelector(_BaseMergedSelector):
        """Malformed selector with `step_or_accumulate_merged` but missing exit flush method."""

        def __init__(self) -> None:
            self.hard_root_accum_enabled = True

        def step_or_accumulate_merged(
            self,
            cohort_preps: list[tuple[int, dict[str, Any]]],
            *,
            force_flush: bool = False,
            allow_pause: bool = True,
        ) -> tuple[list[np.ndarray], dict[int, tuple[np.ndarray, np.ndarray]]]:
            del cohort_preps, force_flush, allow_pause
            raise AssertionError(
                "use_hard_accum must stay disabled without flush_pending_hard_actions"
            )

    class _DummyReplayLogger:
        def __init__(self, **_kw: Any) -> None:
            self.finalized = False
            self.num_tracked = 0

        def on_cohort_prepared(self, *_a: Any, **_kw: Any) -> None:
            return None

        def on_hero_actions(self, *_a: Any, **_kw: Any) -> None:
            return None

        def clear_pending_hero_slots(self, *_a: Any, **_kw: Any) -> None:
            return None

        def has_pending_hero_slots(self, *_a: Any, **_kw: Any) -> bool:
            return False

        def finalize(self, **_kw: Any) -> None:
            self.finalized = True

    selector: Any = (
        _BaseMergedSelector()
        if legacy_selector
        else (_NoFlushAccumSelector() if omit_flush_method else _AccumSelector())
    )
    cfg_e = ext_mod.ExtEvalConfig(
        cand_ckpt="c.st",
        cand_arch="5m",
        opp_type=opp_type,
        opp_ckpt="",
        games=total_games_cfg,
        cohort_batch=cohort_batch,
        nn_buckets=nn_buckets,
        p2_buckets=(8, 16),
        bidirectional=False,
        use_aivat=False,
        warmup_on_cpu=False,
        max_ticks=max_ticks,
        dump_replays_out="dummy_replay.jsonl" if with_replay_logger else "",
        dump_replays_games=1 if with_replay_logger else 0,
    )
    mock_dev = types.SimpleNamespace(platform="cpu", device_kind="cpu")
    replay_ctx = (
        patch.object(ext_mod, "ReplayLogger", _DummyReplayLogger)
        if with_replay_logger
        else patch.object(ext_mod, "ReplayLogger", ext_mod.ReplayLogger)
    )
    with (
        patch.object(ext_mod, "_resolve_v72_cfg_from_ckpt", return_value=tiny_cfg),
        patch.object(ext_mod, "_load_v72_infer_params", return_value=(tiny_cfg, {"tag": 0})),
        patch.object(ext_mod, "_make_v72_greedy_jit", return_value=lambda *_a, **_kw: None),
        patch.object(ext_mod, "make_kernel_ops", return_value=({}, {})),
        patch.object(ext_mod.jax, "jit", side_effect=lambda fn, **_kw: fn),
        patch.object(ext_mod.jax, "device_put", side_effect=lambda x, *_a, **_kw: x),
        patch.object(ext_mod.jax, "device_get", side_effect=lambda x: x),
        patch.object(ext_mod.jax, "block_until_ready", side_effect=lambda x: x),
        patch.object(ext_mod.jax.sharding, "SingleDeviceSharding", side_effect=lambda d: d),
        replay_ctx,
    ):
        summary = ext_mod.evaluate_ext_tpu(
            cfg_e,
            pool=mock_pool,
            opp_adapter_override=_SimOppAdapter(),
            device=mock_dev,
            hero_action_selector=selector,
        )

    final_n_paused = [mock_pool.n_paused_of(c) for c in range(n_cohorts)]
    return {
        "summary": summary,
        "per_game_actions": per_game_actions,
        "final_n_paused": final_n_paused,
        "max_paused_observed": max_paused_observed,
        "allow_pause_true_calls": allow_pause_true_calls,
        "allow_pause_kw_passed": allow_pause_kw_passed,
        "unpause_calls": unpause_calls,
        "event_log": event_log,
        "n_paused_on_unmerged_call": n_paused_on_unmerged_call,
        "step_counts": step_counts,
        "accum_call_sizes": accum_call_sizes,
        "accum_force_flushes": accum_force_flushes,
        "exit_flush_calls": exit_flush_calls,
        "paused_total": paused_total,
        "flushed_waves": flushed_waves,
        "baseline_hard_waves": baseline_hard_waves,
    }


def test_hard_root_accum_lockstep_and_single_cohort_parity() -> None:
    """Lockstep + 1-cohort tail accumulation pauses hard lanes, flushes in batches, bit-exact."""
    # Cohort 0 has longer games (10-12 turns) while Cohort 1 finishes in 4-5 turns, exercising:
    # 1) dual-cohort lockstep accumulation + threshold flush across Mortal(P2) & Epsilon
    # 2) lockstep exit flush when Cohort 1 finishes while Cohort 0 has paused lanes
    # 3) 1-cohort tail accumulation loop draining Cohort 0 down to n_alive = 1
    c0_scripts = [
        [
            ("hero", True, 11),
            ("opp", False, 12),
            ("hero", False, 13),
            ("hero", True, 14),
            ("opp", False, 15),
            ("hero", False, 16),
            ("hero", True, 17),
            ("opp", False, 18),
            ("hero", True, 19),
            ("hero", False, 20),
        ],
        [
            ("opp", False, 21),
            ("hero", False, 22),
            ("hero", True, 23),
            ("opp", False, 24),
            ("hero", False, 25),
            ("hero", True, 26),
            ("opp", False, 27),
            ("hero", True, 28),
        ],
        [
            ("hero", False, 31),
            ("hero", True, 32),
            ("opp", False, 33),
            ("hero", False, 34),
            ("opp", False, 35),
            ("hero", True, 36),
            ("hero", False, 37),
            ("hero", True, 38),
            ("opp", False, 39),
        ],
    ]
    c1_scripts = [
        [("hero", True, 41), ("opp", False, 42), ("hero", False, 43), ("hero", True, 44)],
        [("opp", False, 51), ("hero", False, 52), ("hero", True, 53), ("opp", False, 54)],
        [("hero", False, 61), ("opp", False, 62), ("hero", True, 63)],
    ]
    scripts = [c0_scripts, c1_scripts]

    for opp_t, p2_flag in (("mortal0308", True), ("epsilon760", False)):
        res_acc = _run_hard_accum_sim(
            opp_type=opp_t,
            cohort_scripts=scripts,
            cohort_batch=16,
            nn_buckets=(8, 16),
            flush_threshold=4,
            hard_accum_enabled=True,
            enable_p2=p2_flag,
        )
        res_ref = _run_hard_accum_sim(
            opp_type=opp_t,
            cohort_scripts=scripts,
            cohort_batch=16,
            nn_buckets=(8, 16),
            flush_threshold=4,
            hard_accum_enabled=False,
            enable_p2=p2_flag,
        )
        # 100% bit-exact per-game action sequence across both cohorts and opp types.
        assert res_acc["per_game_actions"] == res_ref["per_game_actions"], (
            f"Bit-exact parity failed for opp_type={opp_t}"
        )
        assert res_acc["final_n_paused"] == [0, 0]
        assert res_acc["paused_total"] > 0
        assert res_acc["unpause_calls"]
        assert res_acc["allow_pause_true_calls"] > 0
        assert res_acc["flushed_waves"] < res_ref["baseline_hard_waves"]
        # Confirm both 2-cohort lockstep AND 1-cohort tail accumulation executed!
        assert 2 in res_acc["accum_call_sizes"]
        assert 1 in res_acc["accum_call_sizes"]


def test_hard_root_accum_exit_flush_on_transient_unmerge_spike() -> None:
    """Deadlock guard #2 flushes & steps paused lanes cleanly on transient lockstep unmerge."""
    c0_scripts = [
        [("hero", True, 101), ("hero", False, 102), ("opp", False, 103), ("hero", True, 104)],
        [("hero", False, 111), ("hero", False, 112), ("hero", True, 113), ("opp", False, 114)],
        [("hero", False, 121), ("opp", False, 123), ("hero", False, 124), ("opp", False, 125)],
    ]
    c1_scripts = [
        [("hero", True, 201), ("opp", False, 202), ("hero", False, 203), ("hero", True, 204)],
        [("opp", False, 211), ("hero", False, 212), ("hero", True, 213), ("hero", False, 214)],
        [("hero", False, 221), ("opp", False, 223), ("hero", False, 224), ("opp", False, 225)],
    ]
    # On steps 1 AND 2 (right after tick 0 pauses 1 hard lane in Cohort 0 and 1 in Cohort 1),
    # inject a transient n_hero spike (10 + 10 = 20 > max_bucket=16) so:
    # - step 1 exits lockstep with paused lanes active in BOTH cohorts -> exit flush runs
    # - step 2 ALSO stays unmerged in ping-pong -> proves post-flush unmerged calls see n_paused==0!
    spike = {(0, 1): 9, (1, 1): 9, (0, 2): 9, (1, 2): 9}
    res_acc = _run_hard_accum_sim(
        opp_type="mortal0308",
        cohort_scripts=[c0_scripts, c1_scripts],
        cohort_batch=16,
        nn_buckets=(8, 16),
        flush_threshold=8,
        hard_accum_enabled=True,
        enable_p2=True,
        spike_hero_on_step=spike,
    )
    res_ref = _run_hard_accum_sim(
        opp_type="mortal0308",
        cohort_scripts=[c0_scripts, c1_scripts],
        cohort_batch=16,
        nn_buckets=(8, 16),
        flush_threshold=8,
        hard_accum_enabled=False,
        enable_p2=True,
        spike_hero_on_step=spike,
    )
    assert res_acc["per_game_actions"] == res_ref["per_game_actions"]
    assert res_acc["final_n_paused"] == [0, 0]
    assert res_acc["exit_flush_calls"] >= 1
    assert res_acc["paused_total"] >= 2
    assert len(res_acc["unpause_calls"]) >= 2

    # Verify strict call ordering inside exit flush AND n_paused == 0 on all post-flush unmerged
    # ping-pong calls: for each flushed cohort `u_c`, `hero_call` and `check_p2` must occur
    # strictly BEFORE `unpause`, and `unpause` must occur immediately BEFORE `step`!
    ev_log = res_acc["event_log"]
    flush_idx = next(i for i, (ev, _c, _np) in enumerate(ev_log) if ev == "exit_flush")
    post_flush = ev_log[flush_idx + 1 :]
    unp_indices = [i for i, (ev, _c, _np) in enumerate(post_flush) if ev == "unpause"]
    assert len(unp_indices) >= 2
    seg_start = 0
    for u_i in unp_indices[:2]:
        _, u_c, _ = post_flush[u_i]
        seg_before = [(ev, c) for ev, c, _np in post_flush[seg_start:u_i]]
        assert ("hero_call", u_c) in seg_before, (
            f"Expected hero_call({u_c}) before unpause({u_c}), got {seg_before}"
        )
        assert ("check_p2", u_c) in seg_before, (
            f"Expected check_p2({u_c}) before unpause({u_c}), got {seg_before}"
        )
        nxt_ev, nxt_c, nxt_np = post_flush[u_i + 1]
        assert (nxt_ev, nxt_c, nxt_np) == ("step", u_c, 0), (
            f"Expected ('step', {u_c}, 0) immediately after unpause, got {post_flush[u_i + 1]}"
        )
        seg_start = u_i + 2
    # After both cohorts' exit-flush steps complete, EVERY subsequent unmerged ping-pong
    # `hero_call` MUST observe `n_paused == 0`!
    last_exit_step_idx = unp_indices[1] + 1
    post_flush_unmerged_hero = [
        np_v for ev, _c, np_v in post_flush[last_exit_step_idx + 1 :] if ev == "hero_call"
    ]
    assert post_flush_unmerged_hero, "Expected post-flush unmerged ping-pong hero calls on step 2"
    assert all(p == 0 for p in post_flush_unmerged_hero)


def test_hard_root_accum_all_paused_forces_immediate_flush() -> None:
    """All-paused cohorts (n_hero=0, n_opp=0, n_paused>0) force immediate flush without spin."""
    # Case 1: Dual-cohort lockstep where ALL alive lanes across BOTH cohorts pause on tick 0
    # (2 hard roots < flush_threshold=16 -> tick 1 sees n_hero=0, n_opp=0, n_paused=2).
    scripts_2c = [
        [[("hero", True, 71), ("hero", True, 72)]],
        [[("hero", True, 81), ("hero", True, 82)]],
    ]
    res_2c = _run_hard_accum_sim(
        opp_type="epsilon760",
        cohort_scripts=scripts_2c,
        cohort_batch=8,
        nn_buckets=(8,),
        flush_threshold=16,
        hard_accum_enabled=True,
    )
    ref_2c = _run_hard_accum_sim(
        opp_type="epsilon760",
        cohort_scripts=scripts_2c,
        cohort_batch=8,
        nn_buckets=(8,),
        flush_threshold=16,
        hard_accum_enabled=False,
    )
    assert res_2c["per_game_actions"] == ref_2c["per_game_actions"]
    assert res_2c["final_n_paused"] == [0, 0]
    assert any(res_2c["accum_force_flushes"]), "Expected all-paused guard to force flush in 2c"
    assert max(res_2c["step_counts"]) <= 6, f"Unexpected spin ticks: {res_2c['step_counts']}"

    # Case 2: Single-cohort (`num_cohorts=1`) where the lone lane pauses on tick 0
    # -> tick 1 sees n_hero=0, n_opp=0, n_paused=1 -> forces immediate flush without spinning.
    scripts_1c = [[("hero", True, 91), ("opp", False, 92), ("hero", True, 93)]]
    res_1c = _run_hard_accum_sim(
        opp_type="mortal0308",
        cohort_scripts=[scripts_1c],
        cohort_batch=8,
        nn_buckets=(8,),
        flush_threshold=16,
        hard_accum_enabled=True,
        enable_p2=True,
    )
    ref_1c = _run_hard_accum_sim(
        opp_type="mortal0308",
        cohort_scripts=[scripts_1c],
        cohort_batch=8,
        nn_buckets=(8,),
        flush_threshold=16,
        hard_accum_enabled=False,
        enable_p2=True,
    )
    assert res_1c["per_game_actions"] == ref_1c["per_game_actions"]
    assert res_1c["final_n_paused"] == [0]
    assert any(res_1c["accum_force_flushes"]), "Expected all-paused guard to force flush in 1c"
    assert res_1c["step_counts"][0] <= 7, f"Unexpected spin ticks: {res_1c['step_counts']}"


def test_hard_root_accum_legacy_disabled_and_replay_untouched() -> None:
    """Legacy selector, hard_root_accum_enabled=False, and replay logging stay 100% untouched."""
    scripts = [
        [[("hero", True, 1), ("opp", False, 2), ("hero", False, 3), ("hero", True, 4)]],
        [[("opp", False, 5), ("hero", True, 6), ("hero", False, 7)]],
    ]
    res_legacy = _run_hard_accum_sim(
        opp_type="mortal0308",
        cohort_scripts=scripts,
        flush_threshold=8,
        legacy_selector=True,
    )
    res_disabled = _run_hard_accum_sim(
        opp_type="mortal0308",
        cohort_scripts=scripts,
        flush_threshold=8,
        hard_accum_enabled=False,
    )
    res_replay = _run_hard_accum_sim(
        opp_type="mortal0308",
        cohort_scripts=scripts,
        flush_threshold=8,
        hard_accum_enabled=True,
        with_replay_logger=True,
    )
    res_no_flush = _run_hard_accum_sim(
        opp_type="mortal0308",
        cohort_scripts=scripts,
        flush_threshold=8,
        omit_flush_method=True,
    )
    for tag, res in (
        ("legacy", res_legacy),
        ("disabled", res_disabled),
        ("replay", res_replay),
        ("no_flush", res_no_flush),
    ):
        assert res["per_game_actions"] == res_legacy["per_game_actions"], f"Mismatch on {tag}"
        assert res["accum_call_sizes"] == [], f"Unexpected accum call on {tag}"
        assert res["exit_flush_calls"] == 0, f"Unexpected exit flush on {tag}"
        assert res["unpause_calls"] == [], f"Unexpected unpause call on {tag}"
        assert res["allow_pause_kw_passed"] == 0, f"allow_pause_neg1 leaked on {tag}"
        assert res["final_n_paused"] == [0, 0]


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
        test_epsilon760_search_lockstep_hero_merge_and_unmerged_opp_parity,
        test_epsilon760_search_cold_warmup_cut_vs_zero_ply,
        test_search_merged_opp_1152_headroom_and_hero_bucket_alignment,
        test_hard_root_accum_lockstep_and_single_cohort_parity,
        test_hard_root_accum_exit_flush_on_transient_unmerge_spike,
        test_hard_root_accum_all_paused_forces_immediate_flush,
        test_hard_root_accum_legacy_disabled_and_replay_untouched,
    ):
        _fn()
        print(f"[PASS] {_fn.__name__}")
