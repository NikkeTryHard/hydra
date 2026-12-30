from __future__ import annotations

try:
    from _eval_ext_tail_merge_common import Any, Callable, V72ModelConfig, ext_mod, np, patch, types
except ModuleNotFoundError:
    from tests._eval_ext_tail_merge_common import (
        Any,
        Callable,
        V72ModelConfig,
        ext_mod,
        np,
        patch,
        types,
    )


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
