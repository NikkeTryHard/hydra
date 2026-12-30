"""Canonical TPU external evaluator entrypoint and multi-checkpoint driver."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import jax
import numpy as np

from hydra3_tpu.config import (
    WIRE_VERSION_V72,
    KernelBackend,
    V72ModelConfig,
    detect_tpu_kernel_config,
)
from hydra3_tpu.eval_tpu import (
    EvalInferParams,
)
from hydra3_tpu.ext.eval_ext.config import (
    ExtEvalConfig,
    ExtEvalPool,
)
from hydra3_tpu.ext.eval_ext.eval_setup import prepare_eval_setup
from hydra3_tpu.ext.eval_ext.json_summary import (
    atomic_write_json,
)
from hydra3_tpu.ext.eval_ext.ktest_diag import _run_ktest_diagnostics
from hydra3_tpu.ext.eval_ext.model_loaders import (
    _apply_rec_loops_override,
    _load_v72_infer_params,
    _make_v72_greedy_jit,
    _resolve_v72_cfg_from_ckpt,
)
from hydra3_tpu.ext.eval_ext.pass_runner import _EvalPassRunner
from hydra3_tpu.ext.eval_ext.pass_state import _EvalSession
from hydra3_tpu.ext.eval_ext.pool_runner import _OpponentAdapter, create_ext_eval_pool
from hydra3_tpu.ext.eval_ext.tail_merge import (
    _resolve_eps_search_opp_buckets,
    _resolve_merged_opp_buckets,
)
from hydra3_tpu.ext.replay_logger import ReplayLogger
from hydra3_tpu.kernels.dispatch import make_kernel_ops
from hydra3_tpu.model import ParamsDict


def evaluate_ext_tpu(
    cfg: ExtEvalConfig,
    pool: ExtEvalPool | None = None,
    *,
    device: jax.Device | None = None,
    hero_params_override: ParamsDict | None = None,
    hero_cfg_override: V72ModelConfig | None = None,
    opp_adapter_override: Any = None,
    hero_action_selector: Callable[[int, dict[str, Any]], np.ndarray] | None = None,
    replay_search_meta_fn: Callable[[], dict[str, np.ndarray] | None] | None = None,
) -> dict[str, Any]:
    """Run double-buffered ping/pong canonical external evaluation on TPU v6e-1 (or CPU tests).

    Overlaps C++ multi-threaded host step + obs/SP encoding on Cohort B via a dedicated
    `ThreadPoolExecutor(max_workers=1)` strictly in parallel with async TPU JIT execution of
    Hero v7.2 + Opponent (`mortal0308` / `epsilon760` / `v71` / `v72`) on Cohort A.
    """
    cfg.validate()
    opp_type = str(cfg.opp_type).strip().lower()
    opp_prec, _ = cfg.resolve_opp_prec()

    dev = device or jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)
    is_cpu = dev.platform == "cpu"
    tpu_info = detect_tpu_kernel_config("xla" if is_cpu else cfg.kernel_backend)
    eff_backend: KernelBackend = tpu_info.backend
    rkops_by_directed: dict[bool, dict[str, Any]] = {}

    def _get_rkops(directed: bool) -> dict[str, Any]:
        key = bool(directed)
        ops = rkops_by_directed.get(key)
        if ops is None:
            _, ops = make_kernel_ops(eff_backend, directed_graph_bias=key)
            rkops_by_directed[key] = ops
        return ops

    setup = prepare_eval_setup(
        cfg,
        dev,
        sh,
        is_cpu,
        eff_backend,
        opp_type,
        opp_prec,
        hero_params_override,
        hero_cfg_override,
        opp_adapter_override,
        hero_action_selector,
        replay_search_meta_fn,
        _get_rkops,
    )
    multi_ckpts = setup.multi_ckpts
    first_ckpt = setup.first_ckpt
    want_ktest_diag = setup.want_ktest_diag
    hero_params_raw_for_diag = setup.hero_params_raw_for_diag
    pack_hero_weights_jit = setup.pack_hero_weights_jit
    pack_hero_infer_jit = setup.pack_hero_infer_jit
    hero_ckpt_cfg = setup.hero_ckpt_cfg
    hero_cfg = setup.hero_cfg
    hero_rkops = setup.hero_rkops
    hero_inf = setup.hero_inf
    replay_enabled = setup.replay_enabled
    dual_agari = setup.dual_agari
    first_pass_cert = setup.first_pass_cert
    hero_jit = setup.hero_jit
    opp_adapter = setup.opp_adapter
    eff_cfg = setup.eff_cfg
    eff_cand_wv = setup.eff_cand_wv
    eff_opp_wv = setup.eff_opp_wv

    eval_pool = pool if pool is not None else create_ext_eval_pool(eff_cfg, is_cpu=is_cpu)
    cohort_b = int(eval_pool.batch_per_cohort)
    n_cohorts = min(2, int(eval_pool.num_cohorts))
    buckets = cfg.resolve_buckets(cohort_b)
    p2_buckets = cfg.resolve_p2_buckets()
    merged_hero_selector = (
        getattr(hero_action_selector, "select_merged_cohort_actions", None)
        if hero_action_selector is not None
        else None
    )
    has_merged_hero_selector = hero_action_selector is not None and merged_hero_selector is not None
    eps_unmerged_opp_lockstep = (opp_type == "epsilon760") and has_merged_hero_selector
    pool_opp_buckets = (
        _resolve_eps_search_opp_buckets(
            buckets,
            cohort_b,
            explicit_nn_buckets=bool(cfg.nn_buckets),
        )
        if eps_unmerged_opp_lockstep
        else buckets
    )
    merged_opp_buckets = _resolve_merged_opp_buckets(
        buckets,
        cohort_b,
        opp_type,
        has_merged_hero_selector=has_merged_hero_selector,
        explicit_nn_buckets=bool(cfg.nn_buckets),
        has_opp_adapter_override=(opp_adapter_override is not None),
    )

    # Exact target game count matching C++ ExtEvalPool::reset_ext_eval quad rounding.
    dir_games = max(4, (int(cfg.games) + 1) // 2) if cfg.bidirectional else max(1, int(cfg.games))
    dir_quads = max(1, (dir_games + 3) // 4)
    expected_games = dir_quads * (2 if cfg.bidirectional else 1) * 4
    replay_logger: ReplayLogger | None = (
        ReplayLogger(
            out_path=str(cfg.dump_replays_out).strip(),
            max_games=int(cfg.dump_replays_games),
            opp_type=opp_type,
            expected_1v3_games=dir_quads * 4,
            expected_3v1_games=(dir_quads * 4 if cfg.bidirectional else 0),
        )
        if replay_enabled
        else None
    )
    n_waves = max(1, (expected_games + cohort_b * n_cohorts - 1) // (cohort_b * n_cohorts))
    auto_max_ticks = max(16384, n_cohorts * n_waves * 4096)
    req_max_ticks = int(cfg.max_ticks)
    if req_max_ticks == 0:
        eff_max_ticks = auto_max_ticks
    elif req_max_ticks >= 16384:
        eff_max_ticks = max(req_max_ticks, auto_max_ticks)
    else:
        eff_max_ticks = req_max_ticks

    # Enable lossless bit-packed Mortal observations and compact Epsilon rel_attr + 2-way split.
    # In Epsilon-760 search mode, also enable C++ `epsilon_force_max_bucket=True` so cold warmup
    # compiles only the 1 canonical `(112, 96, 48)` shape across `pool_opp_buckets` (4 graphs vs
    # 24), leaving 0-ply Epsilon eval 100% untouched.
    eval_pool_any: Any = eval_pool
    if opp_type == "mortal0308" and hasattr(eval_pool_any, "packed_mortal"):
        eval_pool_any.packed_mortal = True
    if opp_type == "epsilon760" and hasattr(eval_pool_any, "epsilon_rel_attr"):
        eval_pool_any.epsilon_rel_attr = True
    if opp_type == "epsilon760" and hasattr(eval_pool_any, "epsilon_2d_pack"):
        eval_pool_any.epsilon_2d_pack = bool(
            isinstance(opp_adapter, _OpponentAdapter) and opp_adapter.use_pallas
        )
    if eps_unmerged_opp_lockstep and hasattr(eval_pool_any, "epsilon_force_max_bucket"):
        eval_pool_any.epsilon_force_max_bucket = True
    eps_force_max_bucket = opp_type == "epsilon760" and bool(
        getattr(eval_pool_any, "epsilon_force_max_bucket", False)
    )
    use_packed_mortal = opp_type == "mortal0308" and bool(
        getattr(eval_pool_any, "packed_mortal", False)
    )
    if isinstance(opp_adapter, _OpponentAdapter):
        opp_adapter.use_packed_mortal = use_packed_mortal

    reset_need_v73 = eff_cand_wv != WIRE_VERSION_V72 or eff_opp_wv != WIRE_VERSION_V72

    session = _EvalSession(
        cfg=cfg,
        opp_type=opp_type,
        is_cpu=is_cpu,
        sh=sh,
        eval_pool=eval_pool,
        cohort_b=cohort_b,
        n_cohorts=n_cohorts,
        buckets=buckets,
        p2_buckets=p2_buckets,
        merged_hero_selector=merged_hero_selector,
        has_merged_hero_selector=has_merged_hero_selector,
        eps_unmerged_opp_lockstep=eps_unmerged_opp_lockstep,
        pool_opp_buckets=pool_opp_buckets,
        merged_opp_buckets=merged_opp_buckets,
        expected_games=expected_games,
        eff_max_ticks=eff_max_ticks,
        hero_cfg=hero_cfg,
        opp_adapter=opp_adapter,
        hero_action_selector=hero_action_selector,
        replay_search_meta_fn=replay_search_meta_fn,
        opp_adapter_override=opp_adapter_override,
        eps_force_max_bucket=eps_force_max_bucket,
        reset_need_v73=reset_need_v73,
        tpu_info=tpu_info,
        hero_rkops=hero_rkops,
        hero_ckpt_cfg=hero_ckpt_cfg,
        want_ktest_diag=want_ktest_diag,
        hero_params_raw_for_diag=hero_params_raw_for_diag,
        multi_ckpts=multi_ckpts,
        first_ckpt=first_ckpt,
        pack_hero_weights_jit=pack_hero_weights_jit,
        pack_hero_infer_jit=pack_hero_infer_jit,
        dual_agari=dual_agari,
        first_pass_cert=first_pass_cert,
        eff_cand_wv=eff_cand_wv,
        eff_opp_wv=eff_opp_wv,
    )
    runner = _EvalPassRunner(session)

    first_pass_cfg = (
        replace(eff_cfg, enable_agari_certified=first_pass_cert)
        if bool(eff_cfg.enable_agari_certified) != first_pass_cert
        else eff_cfg
    )
    hero_jit_cert: Callable[..., Any] | None = (
        _make_v72_greedy_jit(hero_cfg, hero_rkops, apply_agari_certified=True)
        if dual_agari
        else None
    )

    def _eval_single_ckpt(
        cur_ckpt_path: str,
        cur_inf: EvalInferParams,
        cur_replay_logger: ReplayLogger | None,
        cur_xprof_dir: str,
    ) -> dict[str, Any]:
        cur_base_cfg = (
            replace(first_pass_cfg, cand_ckpt=cur_ckpt_path)
            if cur_ckpt_path != first_pass_cfg.cand_ckpt
            else first_pass_cfg
        )
        res = runner.run_pass(hero_jit, cur_inf, cur_base_cfg, cur_replay_logger, cur_xprof_dir)
        res["cand_rec_loops"] = int(hero_cfg.rec_loops)
        res["cand_eff_depth"] = int(hero_cfg.eff_depth)
        if dual_agari and hero_jit_cert is not None:
            cert_cfg = replace(cur_base_cfg, enable_agari_certified=True, profile_xprof_dir="")
            cert_summary = runner.run_pass(hero_jit_cert, cur_inf, cert_cfg, None, "")
            res["agari_certified_eval"] = cert_summary
            res["agari_certified_delta_pl120"] = float(cert_summary["aivat_arena_pl120"]) - float(
                res["aivat_arena_pl120"]
            )
            res["agari_certified_cert_bottom_win_share"] = float(
                cert_summary["cert_bottom_win_share"]
            )
        return res

    if multi_ckpts and hero_params_override is None:
        multi_results: list[dict[str, Any]] = []
        for idx, ckpt_p in enumerate(multi_ckpts):
            if idx == 0:
                cur_inf = hero_inf
            else:
                ckpt_i_raw_cfg = _resolve_v72_cfg_from_ckpt(
                    ckpt_p,
                    cfg.cand_arch,
                    wire_version=cfg.cand_wire_version,
                )
                ckpt_i_cfg = _apply_rec_loops_override(ckpt_i_raw_cfg, cfg.cand_rec_loops)
                if ckpt_i_cfg != hero_cfg:
                    raise ValueError(
                        f"--cand-ckpts entry {ckpt_p!r} resolved config {ckpt_i_cfg!r} != "
                        f"first checkpoint config {hero_cfg!r}; all --cand-ckpts must share one arch."
                    )
                _, cur_inf = _load_v72_infer_params(
                    ckpt_p,
                    cfg.cand_arch,
                    hero_rkops,
                    dev,
                    wire_version=cfg.cand_wire_version,
                    cfg_override=ckpt_i_raw_cfg,
                    cand_rec_loops=cfg.cand_rec_loops,
                    pack_weights_jit=pack_hero_weights_jit,
                    pack_infer_jit=pack_hero_infer_jit,
                )
            res_i = _eval_single_ckpt(
                ckpt_p,
                cur_inf,
                replay_logger if idx == 0 else None,
                str(cfg.profile_xprof_dir) if idx == 0 else "",
            )
            multi_results.append(res_i)
        summary = dict(multi_results[0])
        summary["multi_ckpt_results"] = multi_results
    else:
        summary = _eval_single_ckpt(
            first_ckpt,
            hero_inf,
            replay_logger,
            str(cfg.profile_xprof_dir),
        )

    if want_ktest_diag and hero_ckpt_cfg.rec_core_len > 0 and hero_params_raw_for_diag is not None:
        diag_payload = _run_ktest_diagnostics(
            hero_params_raw=hero_params_raw_for_diag,
            hero_ckpt_cfg=hero_ckpt_cfg,
            hero_rkops=hero_rkops,
            hero_jit=hero_jit,
            hero_inf=hero_inf,
            opp_adapter=opp_adapter,
            opp_type=opp_type,
            eval_pool=eval_pool,
            buckets=buckets,
            p2_buckets=p2_buckets,
            device=dev,
            is_cpu=is_cpu,
            diag_out_path=str(cfg.ktest_diag_json).strip(),
            eff_cand_wv=eff_cand_wv,
            eff_opp_wv=eff_opp_wv,
        )
        summary["ktest_diag_json"] = str(cfg.ktest_diag_json).strip()
        summary["ktest_diag"] = diag_payload

    if cfg.json_out:
        atomic_write_json(cfg.json_out, summary)
    return summary
