"""CPU regression tests for Report #12 dashboard & credit-probe hardening fixes."""

# ruff: noqa: E402
from __future__ import annotations

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

import json
import math
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

from hydra3_tpu.cli.train_rl import r12_credit_probe as _cp
from hydra3_tpu.cli.train_rl.r12_dashboard import (
    R12DashboardRunner,
    _filter_finite_metrics,
    compute_part3_plasticity,
    load_r12_panel,
)
from hydra3_tpu.config import PUBLIC_WIRE_WIDTH, SEQ_LEN, V72ModelConfig, V72RlConfig
from hydra3_tpu.safetensors_io import init_model_params, save_safetensors_params


def _bf16_u16(arr: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(arr, np.float32).view(np.uint32) >> np.uint32(16)).astype(
        np.uint16
    )


def _tiny_cfg(**extra: Any) -> V72ModelConfig:
    return V72ModelConfig(width=64, depth=2, heads=1, ff_dim=128, wire_version=6, **extra)


def _make_panel(path: Path, *, n: int = 24, seed: int = 71) -> Path:
    rng = np.random.default_rng(seed)
    tf = rng.uniform(0.0, 0.25, (n, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32)
    tf[:, 38, [100, 102]] = 0.0
    dbk, lcs = np.full((n, 32, 16), -1, np.int8), np.full((n,), 4, np.int32)
    for i in range(n):
        dbk[i, :4, 1] = (
            [0, 4, 5, 6] if i % 4 == 1 else ([1, 3, 2, 1] if i % 4 == 2 else [1, 1, 2, 2])
        )
        dbk[i, :4, 3] = np.arange(4, dtype=np.int8)
    d = {"tok_pub_u16": _bf16_u16(tf), "events_u32": rng.integers(0, 64, (n, 72), np.uint32)}
    d |= {"event_lens": rng.integers(1, 6, (n,), np.int32), "desc_bk": dbk, "legal_counts": lcs}
    np.savez(path, **d, lane=np.arange(n, dtype=np.int32) % 6)
    return path


def _perturb(params: dict[str, jax.Array], delta: float) -> dict[str, jax.Array]:
    return {
        k: (v + jnp.float32(delta) if k in ("stem.w", "scorer.w_out", "layers.0.w_o") else v)
        for k, v in params.items()
    }


def _jsonl_gens(path: Path) -> list[int]:
    if not path.is_file():
        return []
    return [
        int(json.loads(ln)["gen"])
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def test_1_preemption_recovery_and_same_gen_retry() -> None:
    """Verify 2-slot prev_cut backup, dashboard.jsonl pruning on preemption, and same-gen retry."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        cfg = _tiny_cfg(enable_attn_res=True)
        panel_p = _make_panel(tmp / "panel.npz", n=24, seed=101)
        out_dir = tmp / "run_preempt"
        dash_dir = out_dir / "r12_dashboard"
        ap10 = init_model_params(cfg, seed=11)
        ap20, ap20_rep = _perturb(ap10, 0.25), _perturb(ap10, -0.30)

        dkw: dict[str, Any] = {"out_dir": out_dir, "panel_path": panel_p, "actor_cfg": cfg}
        dkw |= {"every": 10, "explicit_gens": "", "rank_rows": 12, "credit_audit": False}
        dkw["chunk_size"] = 12
        r1 = R12DashboardRunner(init_actor_params=ap10, **dkw)
        r1.run_cut(gen=10, actor_params=ap10, total_decisions=100)
        r1.run_cut(gen=20, actor_params=ap20, total_decisions=200)
        assert _jsonl_gens(dash_dir / "dashboard.jsonl") == [10, 20]
        with np.load(dash_dir / "prev_cut_logits.npz", allow_pickle=False) as zc:
            assert int(zc["cut_gen"]) == 20 and int(zc["gen"]) == 20
        with np.load(dash_dir / "prev_cut_logits.prev.npz", allow_pickle=False) as zb:
            assert int(zb["cut_gen"]) == 10 and int(zb["gen"]) == 10

        # Simulate preemption before gen=20 checkpoint: restart at start_gen=20.
        r2 = R12DashboardRunner(init_actor_params=ap20_rep, start_gen=20, **dkw)
        assert _jsonl_gens(dash_dir / "dashboard.jsonl") == [10]
        assert r2.prev_cut_gen == 10 and r2.prev_cut_logits is not None
        r2.run_cut(gen=20, actor_params=ap20_rep, total_decisions=205)
        assert _jsonl_gens(dash_dir / "dashboard.jsonl") == [10, 20]
        p4 = json.loads((dash_dir / "gen00020.json").read_text(encoding="utf-8"))[
            "part4_strategic_drift"
        ]
        assert p4["prev_cut_gen"] == 10 and p4["vs_prev"] is not None
        assert p4["vs_prev"]["kl_ref_to_cur_mean"] > 1.0e-4
        with np.load(dash_dir / "prev_cut_logits.prev.npz", allow_pickle=False) as zb2:
            assert int(zb2["cut_gen"]) == 10

        # Second consecutive preemption + in-process same-gen retry must preserve gen=10 backup.
        r3 = R12DashboardRunner(init_actor_params=ap20_rep, start_gen=20, **dkw)
        assert r3.prev_cut_gen == 10 and _jsonl_gens(dash_dir / "dashboard.jsonl") == [10]
        r3.run_cut(gen=20, actor_params=ap20_rep, total_decisions=210)
        r3.run_cut(gen=20, actor_params=_perturb(ap10, 0.35), total_decisions=215)
        assert _jsonl_gens(dash_dir / "dashboard.jsonl") == [10, 20]
        p4_r = json.loads((dash_dir / "gen00020.json").read_text(encoding="utf-8"))[
            "part4_strategic_drift"
        ]
        assert p4_r["prev_cut_gen"] == 10 and p4_r["vs_prev"]["kl_ref_to_cur_mean"] > 1.0e-4
        with np.load(dash_dir / "prev_cut_logits.prev.npz", allow_pickle=False) as zb3:
            assert int(zb3["cut_gen"]) == 10

        # Rollback to first cut (start_gen=10) clears prev_cut and prunes all rows.
        r4 = R12DashboardRunner(init_actor_params=ap10, start_gen=10, **dkw)
        assert r4.prev_cut_gen is None and r4.prev_cut_logits is None
        assert _jsonl_gens(dash_dir / "dashboard.jsonl") == []


def test_2_bc_cfg_inference_and_ref_p_baseline() -> None:
    """Verify bc_ckpt_p uses _infer_ckpt_model_cfg (mismatched scorer flags) and sets Part 3 ref."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        panel_p = _make_panel(tmp / "panel_4m.npz", n=16, seed=202)
        bc_ff = V72ModelConfig.from_preset(
            "4m_nogru", enable_scorer_pre_rmsnorm=False, scorer_fp32_head=False
        )
        act_tt = V72ModelConfig.from_preset(
            "4m_nogru", enable_scorer_pre_rmsnorm=True, scorer_fp32_head=True
        )
        bc_params = init_model_params(bc_ff, seed=21)
        bc_ckpt = tmp / "bc_ff.safetensors"
        save_safetensors_params(bc_ckpt, bc_params, cfg=bc_ff)

        rl_params = {
            k: (
                v * jnp.float32(1.5) + jnp.float32(0.05)
                if k.startswith(("stem.", "layers."))
                else v
            )
            for k, v in bc_params.items()
        }
        pan_tt = load_r12_panel(panel_p, act_tt)
        z_true = _cp.run_panel_logits_batched(bc_params, bc_ff, pan_tt, None, 16)
        z_wrong = _cp.run_panel_logits_batched(bc_params, act_tt, pan_tt, None, 16)
        vm = np.arange(32, dtype=np.int32)[None, :] < pan_tt["legal_counts"][:, None]
        assert float(np.max(np.abs(z_true[vm] - z_wrong[vm]))) > 1.0e-2

        common: dict[str, Any] = {"panel_path": panel_p, "init_actor_params": rl_params, "every": 1}
        common |= {"explicit_gens": "", "rank_rows": 12, "credit_audit": False, "chunk_size": 16}
        r_bc = R12DashboardRunner(
            out_dir=tmp / "run_mid", actor_cfg=act_tt, bc_ckpt_path=str(bc_ckpt), **common
        )
        assert np.allclose(r_bc.bc_logits[vm], z_true[vm], atol=1.0e-5)

        f_bc = _cp.compute_layerwise_frob_norms(bc_params)
        f_rl = _cp.compute_layerwise_frob_norms(rl_params)
        assert abs(f_bc["total"] - f_rl["total"]) > 1.0 and r_bc.init_frob_norms == f_bc
        gb, fb = _cp.run_panel_backbone_probes_batched(
            bc_params, bc_ff, pan_tt, r_bc.rank_row_indices, 16
        )
        exp_ranks = compute_part3_plasticity(gb, fb, f_bc, f_bc, [])["eff_ranks"]
        assert np.allclose(r_bc.init_eff_ranks, exp_ranks, atol=1.0e-5)

        # Reverse direction: BC ckpt has (True, True), active actor_cfg has (False, False).
        bc_ckpt_tt = tmp / "bc_tt.safetensors"
        save_safetensors_params(bc_ckpt_tt, bc_params, cfg=act_tt)
        r_rev = R12DashboardRunner(
            out_dir=tmp / "run_rev", actor_cfg=bc_ff, bc_ckpt_path=str(bc_ckpt_tt), **common
        )
        assert np.allclose(r_rev.bc_logits[vm], z_wrong[vm], atol=1.0e-5)

        # Fallback when bc_ckpt_path is empty: init_frob_norms comes from init_actor_params.
        r_fb = R12DashboardRunner(
            out_dir=tmp / "run_fb", actor_cfg=act_tt, bc_ckpt_path="", **common
        )
        assert r_fb.init_frob_norms == f_rl


def test_3_nonfinite_out_summary_filtering() -> None:
    """Verify non-finite summary floats are stripped from run_cut return dict while JSON stays valid."""
    cleaned = _filter_finite_metrics(
        {
            "r12/ok": 1.25,
            "r12/nan": float("nan"),
            "r12/inf": float("inf"),
            "r12/none": None,
            "r12/zero": 0.0,
        }
    )
    assert cleaned == {"r12/ok": 1.25, "r12/zero": 0.0}
    assert _filter_finite_metrics({"r12/ninf": float("-inf")}) == {}

    with tempfile.TemporaryDirectory() as td:
        tmp, cfg = Path(td), _tiny_cfg()
        panel_p = _make_panel(tmp / "panel_nan.npz", n=16, seed=303)
        out_dir, ap = tmp / "run_nan", init_model_params(cfg, seed=31)
        rkw: dict[str, Any] = {"out_dir": out_dir, "panel_path": panel_p, "actor_cfg": cfg}
        rkw |= {"init_actor_params": ap, "every": 1, "explicit_gens": "", "rank_rows": 8}
        runner = R12DashboardRunner(**rkw, credit_audit=False, chunk_size=8)
        nan_ap = {
            **ap,
            "scorer.w_out": jnp.full_like(ap["scorer.w_out"], jnp.float32(float("nan"))),
        }
        runner._pending_credit_audit = {
            "cos_exact_vs_98_98": float("nan"),
            "cos_exact_vs_98_85": float("inf"),
            "cos_98_98_vs_98_85": 0.5,
            "traces": {
                "exact": {
                    "split_half_cos": float("-inf"),
                    "grad_norm": float("nan"),
                    "grad_var_x_gen_s": 0.125,
                }
            },
        }
        runner._pending_audit_s = 0.01
        out = runner.run_cut(gen=1, actor_params=nan_ap, total_decisions=16)
        assert out and all(isinstance(v, float) and math.isfinite(v) for v in out.values())
        assert "r12/cos_exact_vs_98_98" not in out and "r12/cos_exact_vs_98_85" not in out
        assert "r12/split_half_cos_exact" not in out and "r12/grad_norm_exact" not in out
        assert math.isclose(out["r12/cos_98_98_vs_98_85"], 0.5)
        assert math.isclose(out["r12/grad_var_x_gen_s_exact"], 0.125)
        rec = json.loads((out_dir / "r12_dashboard" / "gen00001.json").read_text(encoding="utf-8"))
        assert rec["part5_numeric_support"]["nonfinite_logit_count"] > 0
        assert rec["part2_credit_quality"]["cos_exact_vs_98_98"] is None


def test_4_three_way_gae_cache_key_completeness() -> None:
    """Verify _get_three_way_gae_fn distinguishes all 5 newly added config/u4 dimensions."""
    pc, rkops = _tiny_cfg(is_priv_qcritic=True), {}

    def _tr(
        *,
        sh_w: float = 0.0,
        vgrp_b: float = 1.0,
        unify: bool = False,
        max_ev: int = 72,
        u4: tuple[float, float, float, float] = (1.0, 0.3, -0.3, -1.0),
    ) -> Any:
        rc = V72RlConfig(
            num_cohorts=2,
            horizon=4,
            batch_per_cohort=8,
            score_shaping_weight=sh_w,
            vgrp_blend=vgrp_b,
            unify_trunc_head=unify,
        )
        return SimpleNamespace(
            rl_cfg=rc,
            privq_cfg=pc,
            pack_steps=2,
            _use_multi_utility=False,
            _mu_u4_table_d=None,
            u4=jnp.asarray(u4, dtype=jnp.float32),
            _max_events=max_ev,
            rollout_kernel_ops=rkops,
        )

    base, same = _tr(), _tr()
    variants = [
        ("score_shaping_weight", _tr(sh_w=0.05)),
        ("vgrp_blend", _tr(vgrp_b=0.5)),
        ("unify_trunc_head", _tr(unify=True)),
        ("_max_events", _tr(max_ev=96)),
        ("u4", _tr(u4=(1.0, 0.2, -0.2, -1.0))),
    ]
    k_base = _cp._three_way_gae_cache_key(base)
    assert k_base == _cp._three_way_gae_cache_key(same)
    fn_base = _cp._get_three_way_gae_fn(base)
    assert _cp._get_three_way_gae_fn(same) is fn_base

    seen_keys, seen_fns = {k_base}, {id(fn_base)}
    for label, tr_v in variants:
        kv = _cp._three_way_gae_cache_key(tr_v)
        assert kv not in seen_keys, f"Cache key collision for {label}"
        seen_keys.add(kv)
        fn_v = _cp._get_three_way_gae_fn(tr_v)
        assert id(fn_v) not in seen_fns, f"Stale compiled fn reused for {label}"
        seen_fns.add(id(fn_v))


def test_5_layer_groups_and_jitted_tree_ops() -> None:
    """Verify attnres/loop_emb layer groups and jitted _tree_dot_norm2 accuracy + single D2H transfer."""
    rec_cfg = V72ModelConfig.from_preset("5m_rec")
    p_pre = dict(init_model_params(rec_cfg, seed=51))
    p_pre["rec.loop_emb.1"] = jnp.full_like(p_pre["rec.loop_emb.1"], 2.0)
    p_pre["attnres.q.0"] = jnp.full_like(p_pre["attnres.q.0"], 3.0)
    p_post = {
        **p_pre,
        "rec.loop_emb.1": p_pre["rec.loop_emb.1"] + jnp.float32(0.5),
        "attnres.q.0": p_pre["attnres.q.0"] + jnp.float32(0.3),
    }

    frobs = _cp.compute_layerwise_frob_norms(p_pre)
    rels = _cp.compute_layerwise_rel_update_ratios(p_pre, p_post)
    assert "attnres" in frobs and "loop_emb" in frobs and "attnres" in rels and "loop_emb" in rels
    assert math.isclose(frobs["loop_emb"], 2.0 * math.sqrt(rec_cfg.width), rel_tol=1.0e-5)
    assert math.isclose(rels["loop_emb"], 0.25, rel_tol=1.0e-5) and rels["attnres"] > 0.0

    syn = {
        "loop_emb.0": np.array([3.0, 4.0], np.float32),
        "attnres.q.0": np.array([5.0], np.float32),
    }
    syn_f = _cp.compute_layerwise_frob_norms(syn)
    assert math.isclose(syn_f["loop_emb"], 5.0, rel_tol=1.0e-6)
    assert math.isclose(syn_f["attnres"], 5.0, rel_tol=1.0e-6)

    rng = np.random.default_rng(505)
    ga = {
        k: jnp.asarray(rng.normal(0.0, 0.2, v.shape).astype(np.float32)) for k, v in p_pre.items()
    }
    gb = {
        k: jnp.asarray(rng.normal(0.0, 0.2, v.shape).astype(np.float32)) for k, v in p_pre.items()
    }
    ga["_ignored"] = gb["_ignored"] = jnp.ones((4,), jnp.float32)

    ref_dot = ref_na2 = ref_nb2 = 0.0
    for k in sorted(k for k in ga if not k.startswith("_")):
        a64, b64 = np.asarray(ga[k], dtype=np.float64), np.asarray(gb[k], dtype=np.float64)
        ref_dot += float(np.sum(a64 * b64))
        ref_na2 += float(np.sum(a64 * a64))
        ref_nb2 += float(np.sum(b64 * b64))

    orig_dg, dg_calls = jax.device_get, 0

    def _counting_dg(x: Any) -> Any:
        nonlocal dg_calls
        dg_calls += 1
        return orig_dg(x)

    jax.device_get = _counting_dg  # type: ignore[assignment]
    try:
        dot, na2, nb2 = _cp._tree_dot_norm2(ga, gb)
    finally:
        jax.device_get = orig_dg  # type: ignore[assignment]

    assert dg_calls == 1, f"Expected single 3-scalar D2H transfer, got {dg_calls}"
    assert abs(dot - ref_dot) / max(abs(ref_dot), 1.0) < 1.0e-5
    assert abs(na2 - ref_na2) / max(abs(ref_na2), 1.0) < 1.0e-5
    assert abs(nb2 - ref_nb2) / max(abs(ref_nb2), 1.0) < 1.0e-5

    t_a = {"w": jnp.array([1.0, -2.0, 3.0], jnp.float32)}
    t_b = {"w": jnp.array([4.0, 5.0, -6.0], jnp.float32)}
    comb = _cp._tree_add_scaled_fn(t_a, t_b, jnp.float32(0.5), jnp.float32(0.25))
    scaled = _cp._tree_scale_fn(t_a, jnp.float32(0.5))
    assert np.allclose(np.asarray(comb["w"]), [1.5, 0.25, 0.0], atol=1.0e-6)
    assert np.allclose(np.asarray(scaled["w"]), [0.5, -1.0, 1.5], atol=1.0e-6)


if __name__ == "__main__":
    for _name, _fn in sorted(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _t0 = time.perf_counter()
            _fn()
            print(f"[PASS] {_name} ({time.perf_counter() - _t0:.2f}s)", flush=True)
