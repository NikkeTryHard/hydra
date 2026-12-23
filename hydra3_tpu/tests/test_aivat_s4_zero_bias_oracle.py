"""Automated anti-bias CI oracle for AIVAT-28 S_4 seat symmetry and DrawCV-37 invariants.

Verifies:
1. Runtime hard guard: `MahCuTpuPool(..., privq_factorization_a=False).set_emit_draw_cv37(True)`
   raises `RuntimeError` / `ValueError` to block live-vs-dead wall filtration bias.
2. Live AIVAT-28 zero-bias oracle across N >= 20,000 real kyoku deals under uniform legal
   policy: asserts `|z| < 3.5` on every channel `c in 0..27` across `DW (sw == pw)` vs
   `nonDW`, `Oya` vs `Ko`, `East` vs `South`, and `4-seat sum`.
3. Live DrawCV-37 `u37` validity and exact conservation across live draws (`u37[obs] >= 1`,
   `sum(u37) > 0`, per-tile copy bounds, and zeroing on non-draw / boundary ticks).
"""

from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
_TABLES_DIR = str(_REPO_ROOT / "mahcu" / "assets")
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))
for _ext_dir in (_REPO_ROOT / "build" / "hydra3-tpu", _TPU_PKG_ROOT / "cpp" / "build"):
    if _ext_dir.is_dir() and str(_ext_dir) not in sys.path:
        sys.path.append(str(_ext_dir))


def _import_mahcu_tpu_ext() -> Any:
    return importlib.import_module("_mahcu_tpu_ext")


class _VecMoments:
    """Exact online mean / variance accumulator over `[28]` float64 channel vectors."""

    def __init__(self, cols: int = 28) -> None:
        self.n: int = 0
        self.sum = np.zeros((cols,), dtype=np.float64)
        self.sum_sq = np.zeros((cols,), dtype=np.float64)

    def update(self, rows: np.ndarray) -> None:
        if rows.size == 0:
            return
        arr = np.asarray(rows, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        self.n += int(arr.shape[0])
        self.sum += np.sum(arr, axis=0)
        self.sum_sq += np.sum(arr * arr, axis=0)

    def mean_var(self) -> tuple[np.ndarray, np.ndarray]:
        if self.n <= 0:
            zeros = np.zeros_like(self.sum)
            return zeros, zeros
        mean = self.sum / float(self.n)
        var = np.maximum(0.0, self.sum_sq / float(self.n) - mean * mean)
        return mean, var

    def mean_z(self) -> np.ndarray:
        if self.n <= 1:
            return np.zeros_like(self.sum)
        mean, var = self.mean_var()
        se = np.sqrt(var / float(self.n))
        z = np.where(np.abs(mean) > 1.0e-9, np.inf, 0.0)
        np.divide(mean, se, out=z, where=se > 1.0e-12)
        return z


def _welch_z(a: _VecMoments, b: _VecMoments) -> np.ndarray:
    if a.n <= 1 or b.n <= 1:
        return np.zeros_like(a.sum)
    ma, va = a.mean_var()
    mb, vb = b.mean_var()
    se = np.sqrt(va / float(a.n) + vb / float(b.n))
    diff = ma - mb
    z = np.where(np.abs(diff) > 1.0e-9, np.inf, 0.0)
    np.divide(diff, se, out=z, where=se > 1.0e-12)
    return z


def _assert_zero_bias_group(
    label: str,
    z_vec: np.ndarray,
    channels: range | tuple[int, ...],
    z_thresh: float = 3.5,
) -> None:
    for c in channels:
        zv = float(z_vec[c])
        assert math.isfinite(zv) and abs(zv) < z_thresh, (
            f"AIVAT-28 bias detected in {label} ch={c}: z={zv:+.3f} (limit |z| < {z_thresh})"
        )


def test_draw_cv37_requires_privq_factorization_a() -> None:
    """Enabling DrawCV-37 without privq_factorization_a=True must fail fast."""
    ext = _import_mahcu_tpu_ext()
    pool_no_fa = ext.MahCuTpuPool(
        _TABLES_DIR,
        batch_per_cohort=16,
        num_cohorts=1,
        num_threads=2,
        seed=20261223,
        privq_factorization_a=False,
        enable_aivat_vr2=True,
        wire_version=7,
    )
    raised = False
    try:
        pool_no_fa.set_emit_draw_cv37(True)
    except (RuntimeError, ValueError) as exc:
        raised = True
        assert "privq_factorization_a" in str(exc), f"Unexpected error message: {exc}"
    assert raised, "set_emit_draw_cv37(True) must raise when privq_factorization_a=False"

    pool_fa = ext.MahCuTpuPool(
        _TABLES_DIR,
        batch_per_cohort=16,
        num_cohorts=1,
        num_threads=2,
        seed=20261223,
        privq_factorization_a=True,
        enable_aivat_vr2=True,
        wire_version=7,
    )
    pool_fa.set_emit_draw_cv37(True)
    assert bool(pool_fa.emit_draw_cv37)
    pool_fa.set_emit_draw_cv37(False)
    assert not bool(pool_fa.emit_draw_cv37)


def test_aivat28_s4_zero_bias_and_draw_cv37_live() -> None:
    """Verify AIVAT-28 |z| < 3.5 across S_4 strata and DrawCV-37 u37 conservation live."""
    ext = _import_mahcu_tpu_ext()
    batch = 512
    pool = ext.MahCuTpuPool(
        _TABLES_DIR,
        batch_per_cohort=batch,
        num_cohorts=1,
        num_threads=8,
        seed=2026122301,
        privq_factorization_a=True,
        enable_aivat_vr2=True,
        wire_version=7,
    )
    pool.set_aivat_v28(True, "")
    pool.set_emit_draw_cv37(True)
    pool.reset_cohort(0, encode_priv=False, skip_compact=True)

    views = pool.views(0)
    rng = np.random.default_rng(20261223)
    row_idx = np.arange(batch, dtype=np.int64)
    seat_idx = np.arange(4, dtype=np.int32)[None, :]

    # Full-kyoku accumulators across all 28 channels (target >= 6,000 completed kyokus
    # = >= 24,000 seat-kyokus, including >= 20,000 active new-kyoku deal seat-samples across
    # both East and South rounds, giving strong power against any AIVAT-28 bias).
    m_dw = _VecMoments(28)
    m_non_dw = _VecMoments(28)
    m_oya = _VecMoments(28)
    m_ko = _VecMoments(28)
    m_east = _VecMoments(28)
    m_south = _VecMoments(28)
    m_sum4 = _VecMoments(28)

    deal_dw = _VecMoments(28)
    deal_non_dw = _VecMoments(28)
    deal_oya = _VecMoments(28)
    deal_ko = _VecMoments(28)
    deal_sum4 = _VecMoments(28)

    target_full_kyokus = 6000
    max_steps = 2000
    n_kyokus = 0
    n_draws_checked = 0
    n_non_draws_checked = 0

    for _ in range(max_steps):
        prev_round = np.asarray(views["round_key"], dtype=np.int32) >> 8
        prev_dealer = np.asarray(views["round_dealer"], dtype=np.int32) & 3
        lc = np.asarray(views["legal_counts"], dtype=np.int32)
        cand_ids = np.asarray(views["cand_action_id_bk"], dtype=np.int32)

        safe_lc = np.maximum(lc, 1)
        pick = (rng.integers(0, 1 << 30, size=(batch,), dtype=np.int64) % safe_lc).astype(np.int64)
        actions = np.where(lc > 0, cand_ids[row_idx, pick], 0).astype(np.int32)

        pool.step_and_encode(
            0,
            actions,
            encode_priv=False,
            auto_reset=True,
            skip_compact=True,
            stop_at_kyoku=False,
            compute_aivat=True,
        )

        # DrawCV-37 live u37 validity and conservation checks.
        is_new = np.asarray(views["draw_is_new"], dtype=np.uint8) != 0
        obs = np.asarray(views["draw_obs_tile37"], dtype=np.int8)
        u37 = np.asarray(views["draw_u37_u8"], dtype=np.uint8)
        kd = np.asarray(views["kyoku_done"], dtype=np.uint8) != 0
        td = np.asarray(views["term_done"], dtype=np.uint8) != 0

        u37_sum = np.sum(u37, axis=-1, dtype=np.int32)
        if np.any(is_new):
            n_draws_checked += int(np.sum(is_new))
            assert not np.any(is_new & (kd | td)), "draw_is_new must be 0 on kyoku/term boundary"
            obs_new = obs[is_new]
            u37_new = u37[is_new]
            sum_new = u37_sum[is_new]
            assert np.all((obs_new >= 0) & (obs_new < 37)), "draw_obs_tile37 out of [0, 36]"
            obs_cnt = u37_new[np.arange(obs_new.shape[0]), obs_new.astype(np.int64)]
            assert np.all(obs_cnt >= 1), "DrawCV-37 u37[obs_tile37] must be >= 1"
            assert np.all((sum_new > 0) & (sum_new <= 83)), (
                f"DrawCV-37 sum(u37) out of [1, 83]: min={int(sum_new.min())} "
                f"max={int(sum_new.max())}"
            )
            assert np.all(u37_new[:, 34:37] <= 1), "DrawCV-37 red-5 count exceeded 1"
            assert np.all(u37_new[:, [4, 13, 22]] <= 3), "DrawCV-37 black-5 count exceeded 3"
            assert np.all(u37_new[:, :34] <= 4), "DrawCV-37 tile count exceeded 4"
        not_new = ~is_new
        if np.any(not_new):
            n_non_draws_checked += int(np.sum(not_new))
            assert np.all(obs[not_new] == -1), "draw_obs_tile37 must be -1 when draw_is_new==0"
            assert np.all(u37_sum[not_new] == 0), "draw_u37_u8 must be zero when draw_is_new==0"

        if np.any(kd):
            ch28 = np.asarray(views["aivat_kyoku_ch28"], dtype=np.float32)[kd]
            assert np.all(np.isfinite(ch28)), "Non-finite value in aivat_kyoku_ch28"
            n_k = int(ch28.shape[0])
            n_kyokus += n_k

            pw = (prev_round[kd] // 4) & 3
            oya = prev_dealer[kd]
            sw = (seat_idx - oya[:, None]) & 3  # [n_k, 4]
            dw_mask = sw == pw[:, None]
            oya_mask = sw == 0

            # Aggregate per-kyoku independent means so correlated 3-opp / 4-seat values within
            # a single kyoku never artificially deflate SE.
            m_dw.update(ch28[dw_mask])
            m_non_dw.update(np.mean(ch28[~dw_mask].reshape(n_k, 3, 28), axis=1))
            m_oya.update(ch28[oya_mask])
            m_ko.update(np.mean(ch28[~oya_mask].reshape(n_k, 3, 28), axis=1))
            east_mask = pw == 0
            south_mask = pw == 1
            if np.any(east_mask):
                m_east.update(np.mean(ch28[east_mask], axis=1))
            if np.any(south_mask):
                m_south.update(np.mean(ch28[south_mask], axis=1))
            m_sum4.update(np.sum(ch28, axis=1))

            # Active new-kyoku deals fire on every non-reset kyoku transition (kd & ~td);
            # record exact post-transition opening deal deltas (ch 14, 15, 27) with post-step
            # round wind and dealer so deal strata have zero East-1 dilution.
            new_deal_mask = kd & (~td)
            if np.any(new_deal_mask):
                d28_new = np.asarray(views["aivat_delta28"], dtype=np.float32)[new_deal_mask]
                assert np.all(np.isfinite(d28_new)), "Non-finite value in new-kyoku aivat_delta28"
                n_nd = int(d28_new.shape[0])
                post_round = np.asarray(views["round_key"], dtype=np.int32)[new_deal_mask] >> 8
                post_dealer = np.asarray(views["round_dealer"], dtype=np.int32)[new_deal_mask] & 3
                pw_d = (post_round // 4) & 3
                sw_d = (seat_idx - post_dealer[:, None]) & 3
                dw_d = sw_d == pw_d[:, None]
                oya_d = sw_d == 0
                deal_dw.update(d28_new[dw_d])
                deal_non_dw.update(np.mean(d28_new[~dw_d].reshape(n_nd, 3, 28), axis=1))
                deal_oya.update(d28_new[oya_d])
                deal_ko.update(np.mean(d28_new[~oya_d].reshape(n_nd, 3, 28), axis=1))
                deal_sum4.update(np.sum(d28_new, axis=1))

            if (
                n_kyokus >= target_full_kyokus
                and m_east.n >= 2000
                and m_south.n >= 2000
                and deal_dw.n >= 5000
            ):
                break

    assert n_kyokus >= target_full_kyokus, (
        f"Collected only {n_kyokus} completed kyokus (expected >= {target_full_kyokus})"
    )
    assert m_east.n >= 2000 and m_south.n >= 2000, (
        f"Need both East and South rounds (east={m_east.n}, south={m_south.n})"
    )
    assert n_draws_checked >= 50000 and n_non_draws_checked > 0, (
        f"Insufficient DrawCV-37 draws checked: draws={n_draws_checked}"
    )
    assert deal_dw.n >= 5000, (
        f"Expected >= 5,000 active kyoku deals (>= 20,000 seat-deals), got {deal_dw.n}"
    )

    all_28 = range(28)
    _assert_zero_bias_group("kyoku DW mean", m_dw.mean_z(), all_28)
    _assert_zero_bias_group("kyoku nonDW mean", m_non_dw.mean_z(), all_28)
    _assert_zero_bias_group("kyoku DW vs nonDW", _welch_z(m_dw, m_non_dw), all_28)
    _assert_zero_bias_group("kyoku Oya mean", m_oya.mean_z(), all_28)
    _assert_zero_bias_group("kyoku Ko mean", m_ko.mean_z(), all_28)
    _assert_zero_bias_group("kyoku Oya vs Ko", _welch_z(m_oya, m_ko), all_28)
    _assert_zero_bias_group("kyoku East mean", m_east.mean_z(), all_28)
    _assert_zero_bias_group("kyoku South mean", m_south.mean_z(), all_28)
    _assert_zero_bias_group("kyoku East vs South", _welch_z(m_east, m_south), all_28)
    _assert_zero_bias_group("kyoku 4-seat sum", m_sum4.mean_z(), all_28)

    deal_chs = (14, 15, 27)
    _assert_zero_bias_group("deal DW mean", deal_dw.mean_z(), deal_chs)
    _assert_zero_bias_group("deal nonDW mean", deal_non_dw.mean_z(), deal_chs)
    _assert_zero_bias_group("deal DW vs nonDW", _welch_z(deal_dw, deal_non_dw), deal_chs)
    _assert_zero_bias_group("deal Oya mean", deal_oya.mean_z(), deal_chs)
    _assert_zero_bias_group("deal Ko mean", deal_ko.mean_z(), deal_chs)
    _assert_zero_bias_group("deal Oya vs Ko", _welch_z(deal_oya, deal_ko), deal_chs)
    _assert_zero_bias_group("deal 4-seat sum", deal_sum4.mean_z(), deal_chs)


if __name__ == "__main__":
    test_draw_cv37_requires_privq_factorization_a()
    test_aivat28_s4_zero_bias_and_draw_cv37_live()
    print("ALL AIVAT-28 S_4 ZERO-BIAS & DRAWCV-37 ORACLE TESTS PASSED!")
