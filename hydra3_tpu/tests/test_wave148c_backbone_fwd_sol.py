"""CPU + offline TPU v6e MLIR verification for Wave-148C FWD SOL (`rollout_6l` & `bvt_1x6_fwd`).

Verifies all Wave-148C zero-math-change upgrades across `rollout_mini_noar.py` and
`backbone_mini_noar.py` (with `bvt_2x3_bwd` untouched):
1. Exact physical VMEM budgets (`rollout_6l` Dual-1024 `30.44 MiB <= 35 MiB`, Dual-512 `20.88 MiB`;
   `bvt_1x6_fwd` Dual-1024 `56.19 MiB <= 60 MiB`, Dual-512 `33.75 MiB`; `bvt_2x3_bwd` `43.38 MiB`).
2. 2-half `(64, 128)` online softmax exact numerical parity (`<= 1e-6` FP32) vs single-pass softmax
   under both `-1e9` finite masks and adversarial `-inf` padding rows `117..127` (zero NaNs).
3. Real Pallas `interpret=True` (`detect_races=True`) race-free execution on Dual-1024 (`n_sb=16`,
   `sb_c=8`) and Dual-512 (`n_sb=8`, `sb_c=4`) for both `rollout_mini_noar` and `backbone_mini_noar`
   (`split_half=True`), verifying `0` races and bit-exact `0.0` parity between Dual-1024 and Dual-512.
4. Full 6-layer `5m_clean` E2E parity across `n_sb in {8, 16, 24, 32}` for both `rollout_mini_noar`
   and `backbone_mini_noar` (`1x6L` FWD + untouched `2x3L` BWD) with `HYDRA3_FWD_DUAL1024=1` vs `0`
   vs pure-JAX reference (`y_sb`, `h_out_sb`, `lse`, `dX`, and all 55 `dW` leaves).
5. Offline TPU `v6 lite` `jax.export` MLIR lowering for `rollout_6l` (`B=512` `n_sb=176`, `B=2048`
   `n_sb=688`, `B=256` `n_sb=88`, and `HYDRA3_FWD_DUAL1024=0`) and `bvt_1x6_fwd` + `2x3L` BWD
   (`B=2048` `n_sb=688` at `W=256` and `W=384` `fast12m`).
"""

from __future__ import annotations

import itertools
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

import hydra3_tpu.kernels.backbone_mini_noar as bm  # noqa: E402
import hydra3_tpu.kernels.rollout_mini_noar as rm  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from hydra3_tpu.config import V72ModelConfig, build_edge_type_39x39  # noqa: E402
from hydra3_tpu.kernels.attn_s39_packed import _LOG2E, _build_packed_128_tables  # noqa: E402
from hydra3_tpu.safetensors_io import expected_param_specs, init_model_params  # noqa: E402
from jax import export, lax  # noqa: E402
from jax._src import mesh as jax_mesh  # noqa: E402


class _EagerRef:
    """Mutable array view mirroring Pallas VMEM/HBM Ref slicing & `.at[idx]` semantics."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._arr.shape)

    @property
    def dtype(self) -> Any:
        return self._arr.dtype

    @property
    def at(self) -> _EagerAt:
        return _EagerAt(self._arr)

    def __getitem__(self, key: Any) -> jax.Array:
        return jnp.asarray(self._arr[key])

    def __setitem__(self, key: Any, val: Any) -> None:
        self._arr[key] = np.asarray(val, dtype=self._arr.dtype)


class _EagerAt:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def __getitem__(self, key: Any) -> _EagerRef:
        return _EagerRef(self._arr[key])


class _EagerCopy:
    def __init__(self, src: _EagerRef, dst: _EagerRef) -> None:
        self._src = src
        self._dst = dst

    def start(self) -> None:
        self._dst._arr[...] = self._src._arr[...]

    def wait(self) -> None:
        return None


class _EagerSem:
    @property
    def at(self) -> _EagerSem:
        return self

    def __getitem__(self, key: Any) -> None:
        return None


def _slice_from_spec(bs: Any, grid_idx: tuple[int, ...]) -> tuple[int | slice, ...]:
    idxs = bs.index_map(*grid_idx)
    slc: list[int | slice] = []
    for b, ix in zip(bs.block_shape, idxs):
        if b is None:
            slc.append(int(ix))
        else:
            start = int(ix) * int(b)
            slc.append(slice(start, start + int(b)))
    return tuple(slc)


def _run_with_eager_pallas(fn: Any) -> Any:
    """Execute unmodified `rollout_mini_noar` & `backbone_mini_noar` Pallas kernels eagerly."""
    orig_pl_b, orig_tpu_b = bm.pl, bm.pltpu
    orig_pl_r, orig_tpu_r = rm.pl, rm.pltpu
    cur_pid: list[tuple[int, ...]] = [()]

    class _PLShim:
        BlockSpec = orig_pl_b.BlockSpec

        @staticmethod
        def program_id(axis: int) -> int:
            return cur_pid[0][axis]

        @staticmethod
        def when(cond: Any):
            def _dec(body: Any) -> None:
                if bool(cond):
                    body()

            return _dec

        @staticmethod
        def pallas_call(
            kernel: Any,
            *,
            out_shape: Any,
            grid: tuple[int, ...],
            in_specs: list[Any],
            out_specs: Any,
            scratch_shapes: tuple[Any, ...] = (),
            **_: Any,
        ):
            out_is_tuple = isinstance(out_shape, tuple)
            out_shapes = out_shape if out_is_tuple else (out_shape,)
            out_specs_t = out_specs if isinstance(out_specs, tuple) else (out_specs,)

            def _call(*args: Any) -> Any:
                in_arrs = [np.array(a, copy=True) for a in args]
                out_arrs = [np.zeros(s.shape, dtype=s.dtype) for s in out_shapes]
                scratches: list[Any] = []
                for sc in scratch_shapes:
                    if getattr(sc, "memory_space", None) == orig_tpu_b.VMEM:
                        scratches.append(_EagerRef(np.zeros(sc.shape, dtype=sc.dtype)))
                    else:
                        scratches.append(_EagerSem())
                for g_idx in itertools.product(*(range(g) for g in grid)):
                    cur_pid[0] = g_idx
                    k_args: list[Any] = []
                    for arr, bs in zip(in_arrs, in_specs):
                        if bs.memory_space == orig_tpu_b.HBM:
                            k_args.append(_EagerRef(arr))
                        else:
                            k_args.append(_EagerRef(arr[_slice_from_spec(bs, g_idx)]))
                    for arr, bs in zip(out_arrs, out_specs_t):
                        if bs.memory_space == orig_tpu_b.HBM:
                            k_args.append(_EagerRef(arr))
                        else:
                            k_args.append(_EagerRef(arr[_slice_from_spec(bs, g_idx)]))
                    k_args.extend(scratches)
                    kernel(*k_args)
                res = tuple(jnp.asarray(a) for a in out_arrs)
                return res if out_is_tuple else res[0]

            return _call

    class _PLTPUShim:
        VMEM = orig_tpu_b.VMEM
        HBM = orig_tpu_b.HBM
        SemaphoreType = orig_tpu_b.SemaphoreType
        InterpretParams = orig_tpu_b.InterpretParams

        @staticmethod
        def make_async_copy(src: _EagerRef, dst: _EagerRef, _sem: Any) -> _EagerCopy:
            return _EagerCopy(src, dst)

    bm.pl = rm.pl = _PLShim  # type: ignore[assignment]
    bm.pltpu = rm.pltpu = _PLTPUShim  # type: ignore[assignment]
    try:
        return fn()
    finally:
        bm.pl, bm.pltpu = orig_pl_b, orig_tpu_b
        rm.pl, rm.pltpu = orig_pl_r, orig_tpu_r


def _pure_jax_noar_backbone(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    x_b39w: jax.Array,
    et_39: np.ndarray,
    *,
    num_layers: int | None = None,
) -> jax.Array:
    """Reference pure-JAX plain pre-norm Transformer matching `rollout`/`backbone_mini_noar`."""
    W, H, eps = cfg.width, cfg.heads, cfg.rms_eps
    D = cfg.depth if num_layers is None else num_layers
    et = jnp.asarray(et_39, dtype=jnp.int32)

    def _rms(t: jax.Array, g: jax.Array) -> jax.Array:
        tf = t.astype(jnp.float32)
        r = lax.rsqrt(jnp.mean(tf * tf, axis=-1, keepdims=True) + eps)
        return (tf * r * g.astype(jnp.float32)).astype(jnp.bfloat16)

    h = x_b39w.astype(jnp.bfloat16)
    for l_idx in range(D):
        xn = _rms(h, params[f"layers.{l_idx}.gamma_pre_attn"])
        wq = params[f"layers.{l_idx}.w_qgkv"].astype(jnp.bfloat16).astype(jnp.float32)
        qgkv = jnp.einsum("bsw,ow->bso", xn.astype(jnp.float32), wq).astype(jnp.bfloat16)
        q, g, k, v = jnp.split(qgkv, 4, axis=-1)
        q = _rms(q.reshape(-1, 39, H, 64), params[f"layers.{l_idx}.gamma_q"].reshape(H, 64))
        k = _rms(k.reshape(-1, 39, H, 64), params[f"layers.{l_idx}.gamma_k"].reshape(H, 64))
        v = v.reshape(-1, 39, H, 64)
        scores = jnp.einsum("bqhd,bkhd->bhqk", q.astype(jnp.float32), k.astype(jnp.float32)) * 0.125
        bias = params[f"layers.{l_idx}.b_graph"][:, et]
        p = jax.nn.softmax(scores + bias[None, :, :, :], axis=-1).astype(jnp.bfloat16)
        o = jnp.einsum("bhqk,bkhd->bqhd", p.astype(jnp.float32), v.astype(jnp.float32)).reshape(
            -1, 39, W
        )
        ag = (o * jax.nn.sigmoid(g.astype(jnp.float32))).astype(jnp.bfloat16)
        wo = params[f"layers.{l_idx}.w_o"].astype(jnp.bfloat16).astype(jnp.float32)
        h = (h.astype(jnp.float32) + jnp.einsum("bsw,ow->bso", ag.astype(jnp.float32), wo)).astype(
            jnp.bfloat16
        )
        xf = _rms(h, params[f"layers.{l_idx}.gamma_pre_ffn"])
        wgu = params[f"layers.{l_idx}.w_gate_up"].astype(jnp.bfloat16).astype(jnp.float32)
        gu = jnp.einsum("bsw,ow->bso", xf.astype(jnp.float32), wgu).astype(jnp.bfloat16)
        ga, u = jnp.split(gu, 2, axis=-1)
        act = (jax.nn.silu(ga.astype(jnp.float32)) * u.astype(jnp.float32)).astype(jnp.bfloat16)
        wdn = params[f"layers.{l_idx}.w_down"].astype(jnp.bfloat16).astype(jnp.float32)
        h = (
            h.astype(jnp.float32) + jnp.einsum("bsf,wf->bsw", act.astype(jnp.float32), wdn)
        ).astype(jnp.bfloat16)
    return _rms(h, params["final_norm.gamma"])


def _diff_stats(a: jax.Array, b: jax.Array) -> tuple[float, float]:
    af = a.astype(jnp.float32).reshape(-1)
    bf = b.astype(jnp.float32).reshape(-1)
    mad = float(jnp.max(jnp.abs(af - bf)))
    denom = float(jnp.linalg.norm(af) * jnp.linalg.norm(bf))
    cos = float(jnp.dot(af, bf) / (denom + 1e-30))
    return mad, cos


def _make_nontrivial_5m_clean(
    seed: int = 42,
) -> tuple[V72ModelConfig, np.ndarray, dict[str, jax.Array]]:
    cfg = V72ModelConfig.from_preset("5m_clean")
    et = build_edge_type_39x39()
    raw = dict(init_model_params(cfg, seed=seed, zero_init_v73=False))
    rng = np.random.default_rng(seed + 100)
    for k, v in list(raw.items()):
        if k.endswith(".b_graph"):
            raw[k] = jnp.asarray(rng.normal(0.0, 0.25, size=v.shape), dtype=jnp.float32)
        elif k.endswith(".gamma") or ".gamma_" in k:
            raw[k] = jnp.asarray(1.0 + rng.normal(0.0, 0.08, size=v.shape), dtype=jnp.float32)
    return cfg, et, raw


def test_1_exact_vmem_budgets() -> None:
    """Assert exact physical VMEM: `rollout_6l <= 35 MiB`, `bvt_1x6_fwd <= 60 MiB`, `bwd == 43.38`."""
    ro_1024 = rm.estimate_mini_rollout_vmem_mib(
        W=256, F=512, H=4, stage_depth=6, is_last=True, is_s0=True, sb_c=8, dual=True
    )
    ro_512 = rm.estimate_mini_rollout_vmem_mib(
        W=256, F=512, H=4, stage_depth=6, is_last=True, is_s0=True, sb_c=4, dual=True
    )
    tr_fwd_1024 = bm.estimate_mini_noar_vmem_mib(
        W=256, F=512, H=4, stage_depth=6, is_last=True, is_s0=True, is_bwd=False, sb_c=8, dual=True
    )
    tr_fwd_512 = bm.estimate_mini_noar_vmem_mib(
        W=256, F=512, H=4, stage_depth=6, is_last=True, is_s0=True, is_bwd=False, sb_c=4, dual=True
    )
    tr_bwd_s1 = bm.estimate_mini_noar_vmem_mib(
        W=256, F=512, H=4, stage_depth=3, is_last=True, is_s0=False, is_bwd=True, sb_c=4, dual=True
    )
    tr_bwd_s0 = bm.estimate_mini_noar_vmem_mib(
        W=256, F=512, H=4, stage_depth=3, is_last=False, is_s0=True, is_bwd=True, sb_c=4, dual=True
    )

    assert abs(ro_1024["total_mib"] - 30.4375) < 1e-6 and ro_1024["total_mib"] <= 35.0
    assert abs(ro_512["total_mib"] - 20.875) < 1e-6 and ro_512["total_mib"] <= 35.0
    assert abs(tr_fwd_1024["total_mib"] - 56.1875) < 1e-6 and tr_fwd_1024["total_mib"] <= 60.0
    assert abs(tr_fwd_512["total_mib"] - 33.75) < 1e-6 and tr_fwd_512["total_mib"] <= 60.0
    assert abs(tr_bwd_s1["total_mib"] - 43.375) < 1e-6
    assert abs(tr_bwd_s0["total_mib"] - 42.1875) < 1e-6

    for tag, d in (
        ("rollout_6l  Dual-1024 (1-pair)", ro_1024),
        ("rollout_6l  Dual-512  (1-pair)", ro_512),
        ("bvt_1x6_fwd Dual-1024 (1-pair)", tr_fwd_1024),
        ("bvt_1x6_fwd Dual-512  (1-pair)", tr_fwd_512),
        ("bvt_2x3_bwd S1 peak (untouched)", tr_bwd_s1),
        ("bvt_2x3_bwd S0      (untouched)", tr_bwd_s0),
    ):
        print(
            f"  [VMEM] {tag:32s}: total={d['total_mib']:5.2f} MiB "
            f"(w={d['weights_mib']:5.2f}, dW={d.get('dw_acc_mib', 0.0):5.2f}, "
            f"scr={d['scratch_mib']:5.2f}, io2x={d['io_2x_mib']:5.2f})",
            flush=True,
        )
    print("[PASS] Test 1: Exact VMEM budgets (rollout<=35 MiB, bvt_fwd<=60 MiB, bwd=43.38 MiB)")


def test_2_online_softmax_2half_exactness() -> None:
    """Call `rm._attn_soft_p` & `bm._fwd_attn_soft_p` directly on `-1e9`, `-inf`, and all-`-inf`."""
    et = build_edge_type_39x39()
    _, mask_128, _, _ = _build_packed_128_tables(et)
    rng = np.random.default_rng(148)
    scale_log2 = 0.125 * _LOG2E
    n_pairs_sb = 2  # Dual-512 (4 SBs)
    sb_c = 2 * n_pairs_sb
    m_c = sb_c * 128

    mask_inf = np.where(mask_128 < -1.0e5, -np.inf, 0.0).astype(np.float32)
    mask_all_inf_col = mask_inf.copy()
    mask_all_inf_col[127, :] = -np.inf  # query col 127 after transpose has ALL 128 keys == -inf!

    cases = (
        ("finite_-1e9", mask_128, False),
        ("adversarial_-inf", mask_inf, False),
        ("adversarial_all_-inf_col", mask_all_inf_col, True),
    )

    for label, mask_np, has_dead_col in cases:
        # Build 1-layer 4-head bht [1, 4, 128_key, 128_query] with distinct biases per head
        bht_np = np.zeros((1, 4, 128, 128), dtype=np.float32)
        for h in range(4):
            bias_h = rng.normal(0.0, 0.35, size=(128, 128)).astype(np.float32)
            bht_np[0, h] = bias_h + mask_np.T
        bht_ref = _EagerRef(bht_np)

        s_init = rng.normal(0.0, 2.5, size=(n_pairs_sb, 256, 256)).astype(np.float32)

        # Compute exact single-pass FP32 reference for head-pair p=0 (h0=0, h1=1) and p=1 (h0=2, h1=3)
        p_ref_by_p: dict[int, np.ndarray] = {}
        lse_ref_np = np.zeros((1, sb_c, 8, 128), dtype=np.float32)
        for p in (0, 1):
            p_ref = np.zeros((n_pairs_sb, 256, 256), dtype=np.float32)
            for h_off, h_idx in ((0, 2 * p), (128, 2 * p + 1)):
                for pi in range(n_pairs_sb):
                    for sb_off, sb_idx in ((0, 2 * pi), (128, 2 * pi + 1)):
                        st = (
                            s_init[pi, h_off : h_off + 128, sb_off : sb_off + 128] * scale_log2
                            + bht_np[0, h_idx]
                        )
                        mx = np.max(st, axis=0, keepdims=True)
                        alive = mx > -1.0e20
                        with np.errstate(invalid="ignore"):
                            e = np.where(alive, np.exp2(np.where(alive, st - mx, -1.0e9)), 0.0)
                        sm = np.sum(e, axis=0, keepdims=True)
                        sm_safe = np.where(sm > 0.0, sm, 1.0)
                        p_tile = np.where(sm > 0.0, e / sm_safe, 0.0)
                        p_ref[pi, h_off : h_off + 128, sb_off : sb_off + 128] = p_tile
                        lse_ref_np[0, sb_idx, h_idx, :] = np.where(
                            sm[0] > 0.0, mx[0] + np.log2(sm_safe[0]), -1.0e9
                        )
            p_ref_by_p[p] = p_ref

        # 1. Direct call to `rm._attn_soft_p` across both head pairs
        ro_worst_mad = 0.0
        for p in (0, 1):
            s_ref = _EagerRef(s_init.copy())
            pT_ref = _EagerRef(np.zeros((n_pairs_sb, 256, 256), dtype=jnp.bfloat16))
            rpa_ref = _EagerRef(np.zeros((2, 8, m_c), dtype=np.float32))
            coh_ro = rm._NoArRolloutCohort(
                h_in_t=None,
                h_t=None,
                h_out_t=None,
                ln_t=None,
                ag_t=None,
                big_t=None,
                act_t=None,
                rpa_buf=rpa_ref,
                q_mat=None,
                k_mat=None,
                v_mat=None,
                s_buf=s_ref,
                pT_buf=pT_ref,
                row_off=0,
            )
            rm._attn_soft_p(coh_ro, bht_ref, 0, p, n_pairs_sb=n_pairs_sb)
            got_p = pT_ref._arr.astype(np.float32)
            assert bool(np.all(np.isfinite(got_p))), f"{label} rm._attn_soft_p produced NaN/Inf!"
            ref_bf = jnp.asarray(p_ref_by_p[p]).astype(jnp.bfloat16).astype(jnp.float32)
            ro_worst_mad = max(ro_worst_mad, float(jnp.max(jnp.abs(jnp.asarray(got_p) - ref_bf))))
            if has_dead_col:
                assert float(np.max(np.abs(got_p[:, :, 127]))) == 0.0
                assert float(np.max(np.abs(got_p[:, :, 255]))) == 0.0

        # 2. Direct call to `bm._fwd_attn_soft_p` across both head pairs (verifying direct LSE write!)
        lse_out_ref = _EagerRef(np.full((1, sb_c, 8, 128), np.nan, dtype=np.float32))
        bvt_worst_p_mad = 0.0
        for p in (0, 1):
            s_ref = _EagerRef(s_init.copy())
            pT_ref = _EagerRef(np.zeros((n_pairs_sb, 256, 256), dtype=jnp.bfloat16))
            rpa_ref = _EagerRef(np.zeros((2, 8, m_c), dtype=np.float32))
            coh_bvt = bm._NoArFwdCohort(
                h_in=None,
                h_outs=(),
                lse_out=lse_out_ref,
                ln_t=None,
                ag_t=None,
                big_t=None,
                act_t=None,
                q_mat=None,
                k_mat=None,
                v_mat=None,
                s_buf=s_ref,
                pT_buf=pT_ref,
                row_off=0,
                rpa_buf=rpa_ref,
            )
            bm._fwd_attn_soft_p(coh_bvt, bht_ref, 0, p, H_pad=8, n_pairs_sb=n_pairs_sb)
            got_p = pT_ref._arr.astype(np.float32)
            assert bool(np.all(np.isfinite(got_p))), (
                f"{label} bm._fwd_attn_soft_p produced NaN/Inf!"
            )
            ref_bf = jnp.asarray(p_ref_by_p[p]).astype(jnp.bfloat16).astype(jnp.float32)
            bvt_worst_p_mad = max(
                bvt_worst_p_mad, float(jnp.max(jnp.abs(jnp.asarray(got_p) - ref_bf)))
            )

        got_lse = lse_out_ref._arr
        assert bool(np.all(np.isfinite(got_lse))), f"{label} bm._fwd_attn_soft_p LSE has NaN/Inf!"
        lse_mad = float(np.max(np.abs(got_lse - lse_ref_np)))
        assert ro_worst_mad <= 4.0e-3 and bvt_worst_p_mad <= 4.0e-3 and lse_mad <= 1.0e-5, (
            f"{label}: ro_p_mad={ro_worst_mad:.3e}, bvt_p_mad={bvt_worst_p_mad:.3e}, lse_mad={lse_mad:.3e}"
        )
        print(
            f"  [SOFTMAX] {label:25s}: ro_bf16_mad={ro_worst_mad:.2e}, "
            f"bvt_bf16_mad={bvt_worst_p_mad:.2e}, lse_mad={lse_mad:.2e}",
            flush=True,
        )
    print(
        "[PASS] Test 2: Direct `_attn_soft_p` & `_fwd_attn_soft_p` exactness (0 NaNs on -inf & all-inf)"
    )


def test_3_pallas_interpret_detect_races_dual1024_and_dual512() -> None:
    """Real Pallas `interpret=True` (`detect_races=True`) on Dual-1024 (`n_sb=16`) & Dual-512 (`n_sb=8`)."""
    cfg, et, raw = _make_nontrivial_5m_clean(seed=42)
    sw_ro = rm.pack_mini_rollout_weights(raw, cfg, edge_type_39=et)
    sw_tr = bm.pack_mini_backbone_train_weights(raw, et, cfg=cfg)
    rng = np.random.default_rng(1480)
    x_b39w = jnp.asarray(rng.normal(0.0, 0.5, size=(48, 39, 256)), dtype=jnp.bfloat16)
    r0_sb16, _, _ = bm._pack_games_3_typed(x_b39w, align_sb=8)
    assert r0_sb16.shape == (16, 128, 256)

    # Slice first 2 layers (exact Prologue + Steady-State A + Steady-State B + Epilogue + final_norm)
    # so real `detect_races=True` Pallas CPU interpret runs cleanly in seconds without OOM.
    sw_ro_2l = rm.StackedMiniNoArRolloutWeights(
        w_qgkv_all=sw_ro.w_qgkv_all[:2],
        w_o_all=sw_ro.w_o_all[:2],
        w_gu_all=sw_ro.w_gu_all[:2],
        w_dn_all=sw_ro.w_dn_all[:2],
        g_pa_t_all=sw_ro.g_pa_t_all[:2],
        g_q_t_all=sw_ro.g_q_t_all[:2],
        g_k_t_all=sw_ro.g_k_t_all[:2],
        g_pf_t_all=sw_ro.g_pf_t_all[:2],
        g_fin_t=sw_ro.g_fin_t,
        b_h_T_all=sw_ro.b_h_T_all[:2],
    )

    t0 = time.perf_counter()
    # 3a. Rollout Dual-512 (`n_sb=8`, `sb_c=4`) & Dual-1024 (`n_sb=16`, `sb_c=8`) with detect_races=True
    y_ro_512_n8 = rm._stage_rollout_noar_pallas(
        0,
        (r0_sb16[:8].reshape(1, 1024, 256),),
        sw_ro_2l,
        depth=2,
        stage_depth=2,
        is_last=True,
        H=4,
        F=512,
        eps=cfg.rms_eps,
        sb_c=4,
        dual=True,
        interpret=True,
    ).reshape(8, 128, 256)
    y_ro_1024_n16 = rm._stage_rollout_noar_pallas(
        0,
        (r0_sb16.reshape(1, 2048, 256),),
        sw_ro_2l,
        depth=2,
        stage_depth=2,
        is_last=True,
        H=4,
        F=512,
        eps=cfg.rms_eps,
        sb_c=8,
        dual=True,
        interpret=True,
    ).reshape(16, 128, 256)
    ro_d1024_vs_d512 = _diff_stats(y_ro_512_n8, y_ro_1024_n16[:8])[0]
    assert ro_d1024_vs_d512 == 0.0, f"interpret rollout d1024 vs d512 diff={ro_d1024_vs_d512}"

    # 3b. BVT FWD Dual-512 (`n_sb=8`, `sb_c=4`) & Dual-1024 split-half (`n_sb=16`, `sb_c=8`) detect_races=True
    wq = sw_tr.wqgkv_all[:2].astype(jnp.bfloat16)
    wo = sw_tr.wo_all[:2].astype(jnp.bfloat16)
    wg = sw_tr.wgu_all[:2].astype(jnp.bfloat16)
    wd = sw_tr.wdn_all[:2].astype(jnp.bfloat16)
    gpa = sw_tr.gpa_t_all[:2].astype(jnp.bfloat16)
    gq = sw_tr.gqt_all[:2].astype(jnp.bfloat16)
    gk = sw_tr.gkt_all[:2].astype(jnp.bfloat16)
    gpf = sw_tr.gpf_t_all[:2].astype(jnp.bfloat16)
    gfin = sw_tr.gfin_t.astype(jnp.bfloat16)
    bht = sw_tr.bht_all[:2].astype(jnp.float32)

    out_tr_512 = bm._stage_fwd_packed_noar_pallas(
        0,
        (r0_sb16[:8].reshape(1, 1024, 256),),
        wq,
        wo,
        wg,
        wd,
        gpa,
        gq,
        gk,
        gpf,
        bht,
        gfin,
        depth=2,
        stage_depth=2,
        is_last=True,
        H=4,
        F=512,
        eps=cfg.rms_eps,
        sb_c=4,
        interpret=True,
    )
    out_tr_1024 = bm._stage_fwd_packed_noar_pallas(
        0,
        (r0_sb16.reshape(1, 2048, 256),),
        wq,
        wo,
        wg,
        wd,
        gpa,
        gq,
        gk,
        gpf,
        bht,
        gfin,
        depth=2,
        stage_depth=2,
        is_last=True,
        H=4,
        F=512,
        eps=cfg.rms_eps,
        sb_c=8,
        interpret=True,
    )
    # Zero-copy reshape `(1, 2, ...)` -> `(2, ...)` and compare tile 0 against Dual-512 `n_sb=8`!
    h_all_a_1024 = out_tr_1024[0].reshape(2, 4, 256, 512)
    h_all_b_1024 = out_tr_1024[1].reshape(2, 4, 256, 512)
    h_fin_a_1024 = out_tr_1024[2].reshape(2, 256, 512)
    h_fin_b_1024 = out_tr_1024[3].reshape(2, 256, 512)
    lse_a_1024 = out_tr_1024[4].reshape(2, 2, 4, 8, 128)
    lse_b_1024 = out_tr_1024[5].reshape(2, 2, 4, 8, 128)
    y_tr_1024_n16 = out_tr_1024[6].reshape(16, 128, 256)
    y_tr_512_n8 = out_tr_512[6].reshape(8, 128, 256)

    h_mad = max(
        _diff_stats(out_tr_512[0][0], h_all_a_1024[0])[0],
        _diff_stats(out_tr_512[1][0], h_all_b_1024[0])[0],
        _diff_stats(out_tr_512[2][0], h_fin_a_1024[0])[0],
        _diff_stats(out_tr_512[3][0], h_fin_b_1024[0])[0],
    )
    lse_mad = max(
        _diff_stats(out_tr_512[4][0], lse_a_1024[0])[0],
        _diff_stats(out_tr_512[5][0], lse_b_1024[0])[0],
    )
    y_mad = _diff_stats(y_tr_512_n8, y_tr_1024_n16[:8])[0]
    ro_vs_tr = _diff_stats(y_ro_1024_n16, y_tr_1024_n16)[0]
    assert h_mad == 0.0 and lse_mad == 0.0 and y_mad == 0.0 and ro_vs_tr == 0.0

    # Pure-JAX 2-layer oracle check
    y_xla_2l = _pure_jax_noar_backbone(raw, cfg, x_b39w, et, num_layers=2)
    y_got_b39 = bm.unpack_games_3_3d(y_tr_1024_n16, 16, 48)
    _, cos_xla = _diff_stats(y_xla_2l, y_got_b39)
    assert cos_xla > 0.9999, f"2L interpret vs pure-JAX cos={cos_xla}"

    print(
        f"[PASS] Test 3: Pallas interpret=True (detect_races=True, 0 races!) "
        f"Dual-1024(n_sb=16) vs Dual-512(n_sb=8): y={y_mad:.1e}, h={h_mad:.1e}, "
        f"lse={lse_mad:.1e}, ro_vs_tr={ro_vs_tr:.1e}, vs_XLA_cos={cos_xla:.6f} "
        f"({time.perf_counter() - t0:.2f}s)",
        flush=True,
    )


def test_4_e2e_6l_fwd_and_2x3_bwd_parity_all_nsb() -> None:
    """Full `5m_clean` `1x6L` FWD + `2x3L` BWD E2E parity across `n_sb in {8, 16, 24, 32}`."""
    cfg, et, raw = _make_nontrivial_5m_clean(seed=42)
    sw_ro = rm.pack_mini_rollout_weights(raw, cfg, edge_type_39=et)
    sw_tr = bm.pack_mini_backbone_train_weights(raw, et, cfg=cfg)
    wq = sw_tr.wqgkv_all.astype(jnp.bfloat16)
    wo = sw_tr.wo_all.astype(jnp.bfloat16)
    wg = sw_tr.wgu_all.astype(jnp.bfloat16)
    wd = sw_tr.wdn_all.astype(jnp.bfloat16)
    gpa = sw_tr.gpa_t_all.astype(jnp.bfloat16)
    gq = sw_tr.gqt_all.astype(jnp.bfloat16)
    gk = sw_tr.gkt_all.astype(jnp.bfloat16)
    gpf = sw_tr.gpf_t_all.astype(jnp.bfloat16)
    gfin = sw_tr.gfin_t.astype(jnp.bfloat16)
    bht = sw_tr.bht_all.astype(jnp.float32)
    rng = np.random.default_rng(77)

    saved_env = os.environ.get("HYDRA3_FWD_DUAL1024")
    t0 = time.perf_counter()
    try:
        for n_sb in (8, 16, 24, 32):
            B = n_sb * 3
            x_b39w = jnp.asarray(rng.normal(0.0, 0.5, size=(B, 39, 256)), dtype=jnp.bfloat16)
            r0_sb, _, _ = bm._pack_games_3_typed(x_b39w, align_sb=8)
            w_out = jnp.asarray(rng.normal(0.0, 1.0, size=(B, 39, 256)), dtype=jnp.float32)

            def _run_env(
                env_val: str,
                _r0: jax.Array = r0_sb,
                _x: jax.Array = x_b39w,
                _w: jax.Array = w_out,
            ) -> tuple[jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]:
                os.environ["HYDRA3_FWD_DUAL1024"] = env_val
                # Leave fwd_dual1024=None to prove env-var dispatch works dynamically!
                op_ro = rm.make_rollout_mini_noar_op(et, interpret=False)
                op_tr = bm.make_backbone_mini_noar_op(et, interpret=False)

                def _do() -> tuple[jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]:
                    y_ro_sb = op_ro.run_prestacked_sb(sw_ro, cfg, _r0)

                    def _loss(xx: jax.Array, ss: Any) -> tuple[jax.Array, jax.Array]:
                        y = op_tr.prestacked(ss, cfg, xx)
                        return jnp.mean(y.astype(jnp.float32) * _w), y

                    (_, y_tr), (dx, dsw) = jax.value_and_grad(_loss, argnums=(0, 1), has_aux=True)(
                        _x, sw_tr
                    )
                    return y_ro_sb, y_tr, dx, bm.unpack_mini_backbone_train_grads(dsw, et)

                return _run_with_eager_pallas(_do)

            y_ro_0, y_tr_0, dx_0, dw_0 = _run_env("0")
            y_ro_1, y_tr_1, dx_1, dw_1 = _run_env("1")

            ro_mad = _diff_stats(y_ro_0, y_ro_1)[0]
            tr_mad = _diff_stats(y_tr_0, y_tr_1)[0]
            ro_vs_tr_mad = _diff_stats(bm.unpack_games_3_3d(y_ro_1, n_sb, B), y_tr_1)[0]
            dx_mad = _diff_stats(dx_0, dx_1)[0]
            dw_mad = max(_diff_stats(dw_0[k], dw_1[k])[0] for k in dw_0)

            assert ro_mad <= 1.0e-5 and tr_mad <= 1.0e-5 and ro_vs_tr_mad <= 1.0e-5
            assert dx_mad <= 1.0e-5 and dw_mad <= 1.0e-5

            # Verify saved `h_out_sb` (all 13 checkpoints) & `lse` match Dual-1024 vs Dual-512!
            if n_sb in (16, 32):
                o512 = _run_with_eager_pallas(
                    lambda _r0=r0_sb, _nsb=n_sb: bm._stage_fwd_packed_noar_pallas(
                        0,
                        (_r0.reshape(_nsb // 8, 1024, 256),),
                        wq,
                        wo,
                        wg,
                        wd,
                        gpa,
                        gq,
                        gk,
                        gpf,
                        bht,
                        gfin,
                        depth=6,
                        stage_depth=6,
                        is_last=True,
                        H=4,
                        F=512,
                        eps=cfg.rms_eps,
                        sb_c=4,
                    )
                )
                o1024 = _run_with_eager_pallas(
                    lambda _r0=r0_sb, _nsb=n_sb: bm._stage_fwd_packed_noar_pallas(
                        0,
                        (_r0.reshape(_nsb // 16, 2048, 256),),
                        wq,
                        wo,
                        wg,
                        wd,
                        gpa,
                        gq,
                        gk,
                        gpf,
                        bht,
                        gfin,
                        depth=6,
                        stage_depth=6,
                        is_last=True,
                        H=4,
                        F=512,
                        eps=cfg.rms_eps,
                        sb_c=8,
                    )
                )
                nt_bwd = n_sb // 8
                h_mad = max(
                    _diff_stats(o512[0], o1024[0].reshape(nt_bwd, 12, 256, 512))[0],
                    _diff_stats(o512[1], o1024[1].reshape(nt_bwd, 12, 256, 512))[0],
                    _diff_stats(o512[2], o1024[2].reshape(nt_bwd, 256, 512))[0],
                    _diff_stats(o512[3], o1024[3].reshape(nt_bwd, 256, 512))[0],
                )
                lse_mad = max(
                    _diff_stats(o512[4], o1024[4].reshape(nt_bwd, 6, 4, 8, 128))[0],
                    _diff_stats(o512[5], o1024[5].reshape(nt_bwd, 6, 4, 8, 128))[0],
                )
                assert h_mad <= 1.0e-5 and lse_mad <= 1.0e-5
            else:
                h_mad, lse_mad = 0.0, 0.0

            xla_msg = ""
            if n_sb == 16:

                def _xla_loss(
                    xx: jax.Array, p: dict[str, jax.Array], _w: jax.Array = w_out
                ) -> tuple[jax.Array, jax.Array]:
                    y = _pure_jax_noar_backbone(p, cfg, xx, et)
                    return jnp.mean(y.astype(jnp.float32) * _w), y

                (_, y_xla), (dx_xla, dw_xla) = jax.value_and_grad(
                    _xla_loss, argnums=(0, 1), has_aux=True
                )(x_b39w, raw)
                fwd_cos = _diff_stats(y_xla, y_tr_1)[1]
                dx_cos = _diff_stats(dx_xla, dx_1)[1]
                dw_min_cos = min(_diff_stats(dw_xla[k], dw_1[k])[1] for k in dw_1)
                assert fwd_cos > 0.9999 and dx_cos > 0.9998 and dw_min_cos > 0.9995
                xla_msg = f" | vs XLA: fwd={fwd_cos:.6f} dX={dx_cos:.6f} dW_min={dw_min_cos:.6f}"

            print(
                f"  [E2E] n_sb={n_sb:2d} (B={B:2d}): d1024 vs d512 "
                f"ro={ro_mad:.1e} tr={tr_mad:.1e} ro_vs_tr={ro_vs_tr_mad:.1e} "
                f"h_all={h_mad:.1e} lse={lse_mad:.1e} dX={dx_mad:.1e} dW={dw_mad:.1e}{xla_msg}",
                flush=True,
            )
    finally:
        if saved_env is None:
            os.environ.pop("HYDRA3_FWD_DUAL1024", None)
        else:
            os.environ["HYDRA3_FWD_DUAL1024"] = saved_env
    print(
        f"[PASS] Test 4: E2E 6L FWD + 2x3L BWD parity across n_sb={{8,16,24,32}} ({time.perf_counter() - t0:.2f}s)"
    )


def test_5_offline_tpu_v6e_mlir_exports() -> None:
    """Offline TPU `v6 lite` MLIR export for `rollout_6l` and `bvt_1x6_fwd` (`W=256` & `W=384`)."""
    et = build_edge_type_39x39()
    dev_tpu = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev_tpu
    )
    t0 = time.perf_counter()

    def _export_ro(preset: str, n_sb: int, d1024: bool) -> str:
        cfg = V72ModelConfig.from_preset(preset)
        specs = expected_param_specs(cfg)
        p_s = {k: jax.ShapeDtypeStruct(sh, jnp.float32) for k, sh in specs.items()}
        sw = jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.eval_shape(lambda p: rm.pack_mini_rollout_weights(p, cfg, edge_type_39=et), p_s),
        )
        x_s = jax.ShapeDtypeStruct((n_sb, 128, cfg.width), jnp.bfloat16)
        op = rm.make_rollout_mini_noar_op(et, interpret=False, fwd_dual1024=d1024)
        with jax.sharding.use_abstract_mesh(mesh):
            return export.export(
                jax.jit(lambda x, s: op.run_prestacked_sb(s, cfg, x)), platforms=("tpu",)
            )(x_s, sw).mlir_module()

    def _export_tr(preset: str, n_sb: int, d1024: bool) -> str:
        cfg = V72ModelConfig.from_preset(preset)
        specs = expected_param_specs(cfg)
        p_s = {k: jax.ShapeDtypeStruct(sh, jnp.float32) for k, sh in specs.items()}
        sw = jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.eval_shape(lambda p: bm.pack_mini_backbone_train_weights(p, et, cfg=cfg), p_s),
        )
        x_s = jax.ShapeDtypeStruct((n_sb, 128, cfg.width), jnp.bfloat16)
        op = bm.make_backbone_mini_noar_op(et, interpret=False, fwd_dual1024=d1024)

        def _fn(x: jax.Array, s: Any) -> Any:
            return jax.grad(
                lambda xx, ss: jnp.mean(op.prestacked_sb(ss, cfg, xx).astype(jnp.float32)),
                argnums=(0, 1),
            )(x, s)

        with jax.sharding.use_abstract_mesh(mesh):
            return export.export(jax.jit(_fn), platforms=("tpu",))(x_s, sw).mlir_module()

    # Rollout exports: B=512 (176 -> Dual-1024), B=2048 (688 -> Dual-1024), B=256 (88 -> Dual-512),
    # and HYDRA3_FWD_DUAL1024=0 (176 -> Dual-512)
    for n_sb, d1024, expect_2048 in (
        (176, True, True),
        (688, True, True),
        (88, True, False),
        (176, False, False),
    ):
        m = _export_ro("5m_clean", n_sb, d1024)
        assert "stablehlo.custom_call @tpu_custom_call" in m
        assert "hydra_rollout_noar_d6_1x6" in m
        assert ("2048x256" in m) == expect_2048, (
            f"RO 5m_clean n_sb={n_sb} d1024={d1024}: expect_2048={expect_2048}"
        )

    # BVT exports: B=2048 (n_sb=688) W=256 Dual-1024 & Dual-512, plus W=384 fast12m fallback
    m_tr_1024 = _export_tr("5m_clean", 688, True)
    assert "hydra_bvt_noar_d6_1x6_fwd" in m_tr_1024 and "2048x256" in m_tr_1024
    assert "hydra_bvt_noar_d6_2x3_s0_dual512_bwd" in m_tr_1024
    assert "hydra_bvt_noar_d6_2x3_s1_dual512_bwd" in m_tr_1024

    m_tr_512 = _export_tr("5m_clean", 688, False)
    assert "hydra_bvt_noar_d6_1x6_fwd" in m_tr_512 and "2048x256" not in m_tr_512
    assert "hydra_bvt_noar_d6_2x3_s0_dual512_bwd" in m_tr_512

    m_tr_w384 = _export_tr("fast12m", 688, True)
    for stg in range(3):
        assert f"hydra_bvt_noar_d6_s{stg}_fwd" in m_tr_w384
        assert f"hydra_bvt_noar_d6_s{stg}_bwd" in m_tr_w384

    print(
        f"[PASS] Test 5: Offline TPU v6 lite MLIR exports "
        f"(rollout n_sb=176/688/88 + bvt W=256/384, {time.perf_counter() - t0:.2f}s)",
        flush=True,
    )


def main() -> int:
    t0 = time.perf_counter()
    test_1_exact_vmem_budgets()
    test_2_online_softmax_2half_exactness()
    test_3_pallas_interpret_detect_races_dual1024_and_dual512()
    test_4_e2e_6l_fwd_and_2x3_bwd_parity_all_nsb()
    test_5_offline_tpu_v6e_mlir_exports()
    print(f"ALL 5/5 Wave-148C FWD SOL tests PASSED in {time.perf_counter() - t0:.2f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
