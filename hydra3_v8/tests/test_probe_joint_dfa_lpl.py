"""Fast CPU unit tests for `hydra3_v8/probe_joint_dfa_lpl.py` using real `_mahcu_tpu_ext`."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hydra3_v8 import blind_fork_eval as bfe  # noqa: E402
from hydra3_v8.probe_joint_dfa_lpl import (  # noqa: E402
    _import_mext,
    _load_real_bank,
    _witness_phys,
    b1_marginals_from_theta,
    build_synthetic_conserved_bank,
    compute_b1_base_theta,
    eval_scarcity_proposal_coverage,
    fit_lpl_affine_and_linear_theta,
    main,
    split_train_val_by_group,
    worlds_34_to_4x37,
)

_ORPHANS: tuple[int, ...] = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)


def _mask(*faces: int) -> np.uint64:
    m = 0
    for f in faces:
        m |= 1 << f
    return np.uint64(m)


def test_1_b1_log_odds_gauge_invariance_and_red5_collapse() -> None:
    """Verify exact gauge invariance L_{z,f}-L_{wall,f}, red-5 merging, and marginal round-trip."""
    rng = np.random.default_rng(101)
    g_cnt = 12
    logits = rng.normal(0.0, 1.2, size=(g_cnt, 4, 34))
    shift = rng.normal(0.0, 3.0, size=(g_cnt, 1, 34))

    def _softmax4(z: np.ndarray) -> np.ndarray:
        e = np.exp(z - np.max(z, axis=1, keepdims=True))
        return e / np.sum(e, axis=1, keepdims=True)

    p34_a = _softmax4(logits)
    p34_b = _softmax4(logits + shift)
    sup = rng.integers(0, 5, size=(g_cnt, 34), dtype=np.int32)
    th_a, exp_a = compute_b1_base_theta(p34_a, sup)
    th_b, exp_b = compute_b1_base_theta(p34_b, sup)
    assert th_a.dtype == np.float32
    assert np.allclose(th_a, th_b, atol=1e-6)
    assert np.allclose(exp_a, exp_b, atol=1e-6)

    nz = np.broadcast_to(sup[:, None, :] > 0, th_a.shape)
    ref_lo = np.clip(logits[:, :3, :] - logits[:, 3:4, :], -12.0, 12.0)
    assert np.allclose(th_a[nz], ref_lo[nz], atol=1e-4)
    assert np.all(th_a[~nz] == 0.0)

    exp_rec = b1_marginals_from_theta(th_a, sup)
    assert np.allclose(exp_rec, exp_a, atol=1e-4)

    # Verify exact 37-tile red-5 copy-weighted collapse into faces (4, 13, 22).
    logits37 = rng.normal(0.0, 0.8, size=(g_cnt, 4, 37))
    p37 = _softmax4(logits37)
    col37 = np.zeros((g_cnt, 37), dtype=np.int32)
    col37[:, :34] = sup
    for r_i, face in enumerate((4, 13, 22)):
        has_red = (sup[:, face] > 0).astype(np.int32)
        col37[:, 34 + r_i] = has_red
        col37[:, face] = sup[:, face] - has_red
    th37, exp37 = compute_b1_base_theta(p37, sup, col37)
    for r_i, face in enumerate((4, 13, 22)):
        manual = (
            col37[:, None, face] * p37[:, :3, face]
            + col37[:, None, 34 + r_i] * p37[:, :3, 34 + r_i]
        )
        assert np.allclose(exp37[:, :, face], manual, atol=1e-6)
    assert np.allclose(b1_marginals_from_theta(th37, sup), exp37, atol=1e-4)
    print("PASS[test_1/b1_gauge_and_red5]")


def test_2_grouped_split_zero_leakage_and_balance() -> None:
    """Verify deterministic grouped train/val split has zero cross-fold quad_id leakage."""
    qids = np.repeat(np.arange(20, dtype=np.int64), 4)
    tr1, va1 = split_train_val_by_group(qids, val_frac=0.2)
    tr2, va2 = split_train_val_by_group(qids, val_frac=0.2)
    assert np.array_equal(tr1, tr2) and np.array_equal(va1, va2)
    assert set(qids[tr1].tolist()).isdisjoint(set(qids[va1].tolist()))
    assert np.array_equal(np.sort(np.concatenate([tr1, va1])), np.arange(80, dtype=np.int32))
    assert va1.size == 16 and tr1.size == 64

    # Single-group and single-row edge cases degrade cleanly.
    tr_s, va_s = split_train_val_by_group(np.zeros(10, dtype=np.int64), val_frac=0.2)
    assert tr_s.size == 8 and va_s.size == 2
    tr_1, va_1 = split_train_val_by_group(np.array([7], dtype=np.int64), val_frac=0.2)
    assert tr_1.size == 1 and va_1.size == 1
    print("PASS[test_2/grouped_split]")


def test_3_witness_wait_mask_exact_parity() -> None:
    """Verify `_witness_phys` recovers exact wait bitmasks & furiten rules on canonical hands."""
    mext = _import_mext()
    h_ryan = np.zeros(34, dtype=np.uint8)
    h_ryan[[3, 4, 9, 18, 27, 28]] = [1, 1, 3, 3, 3, 2]
    h_dead4 = np.zeros(34, dtype=np.uint8)
    h_dead4[[0, 1, 2, 3, 9, 18]] = [4, 1, 1, 1, 3, 3]
    h_koku = np.zeros(34, dtype=np.uint8)
    h_koku[list(_ORPHANS)] = 1
    h_chii = np.zeros(34, dtype=np.uint8)
    h_chii[[0, 1, 2, 3, 10, 13, 16]] = [2, 2, 2, 1, 2, 2, 2]
    h_open7 = np.zeros(34, dtype=np.uint8)
    h_open7[[0, 12, 13, 27]] = [3, 1, 1, 2]
    h_noten = np.zeros(34, dtype=np.uint8)
    h_noten[[0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 29, 31, 33]] = 1

    # Pack into [G=2, 3, 34] tables.
    hands = np.stack(
        [np.stack([h_ryan, h_dead4, h_koku]), np.stack([h_chii, h_open7, h_noten])], axis=0
    )
    rc = np.array([[13, 13, 13], [13, 7, 13]], dtype=np.int32)
    gb = np.array([[_mask(2), _mask(0), _mask(4)], [_mask(1), _mask(11), np.uint64(0)]], np.uint64)
    rii = np.array([[True, True, True], [True, False, False]], dtype=bool)
    phys = _witness_phys(mext, hands, rc, gb, rii)
    cw, lr, ten, r_out = bfe.decode_world_physics_masks(phys)

    exp_cw = np.array(
        [[_mask(2, 5), _mask(3), _mask(*_ORPHANS)], [_mask(3), _mask(11, 14), np.uint64(0)]],
        dtype=np.uint64,
    )
    exp_lr = np.array(
        [[np.uint64(0), _mask(3), _mask(*_ORPHANS)], [_mask(3), np.uint64(0), np.uint64(0)]],
        dtype=np.uint64,
    )
    assert np.array_equal(cw, exp_cw)
    assert np.array_equal(lr, exp_lr)
    assert np.array_equal(ten, np.array([[True, True, True], [True, True, False]]))
    assert np.array_equal(r_out, rii)
    print("PASS[test_3/witness_wait_masks]")


def test_4_lpl_fit_recovery_and_furiten_exclusion() -> None:
    """Verify L_PL recovery, Report #3 Breakthrough #2 ordering, and furiten-Riichi exclusion."""
    mext = _import_mext()
    bank = build_synthetic_conserved_bank(
        n_roots=64,
        seed=20261226,
        true_alpha_bag=0.65,
        true_alpha_tenpai=0.40,
        num_threads=4,
        mext=mext,
    )
    # Inject 2 furiten-Riichi rows (set genbutsu to all 34 faces on a Riichi seat) to prove clean filtering.
    gb_mod = bank["genb_mask"].copy()
    all34 = np.uint64((1 << 34) - 1)
    for bad_g in (0, 1):
        s_r = int(np.flatnonzero(bank["seat_mode"][bad_g] > 0)[0])
        gb_mod[bad_g, s_r] = all34

    fit = fit_lpl_affine_and_linear_theta(
        bank["c_supply"],
        bank["seat_cap"],
        bank["seat_mode"],
        gb_mod,
        bank["true_hands"],
        bank["base_theta"],
        quad_ids=bank["quad_ids"],
        val_frac=0.2,
        reg_l2=1e-4,
        linear_reg_l2=1e-2,
        num_threads=4,
        mext=mext,
    )
    assert fit["n_total"] == 64
    assert fit["n_excluded_lpl"] == 2
    assert fit["n_valid_lpl"] == 62
    assert fit["n_furiten_riichi_seats"] >= 2

    q_tr = set(bank["quad_ids"][fit["train_idx"]].tolist())
    q_va = set(bank["quad_ids"][fit["val_idx"]].tolist())
    assert q_tr.isdisjoint(q_va) and q_tr and q_va

    pa = fit["params"]["lpl_affine"]
    pl = fit["params"]["lpl_linear"]
    assert pa["grad_norm"] < 1e-4 and pl["grad_norm"] < 1e-4
    beta = np.asarray(pl["beta_mode"], dtype=np.float64)
    assert beta.shape == (2, 34) and float(np.max(np.abs(beta.sum(axis=-1)))) < 1e-12

    tm, vm = fit["train_metrics"], fit["val_metrics"]
    assert tm["lpl_linear"]["nll_pl"] <= tm["lpl_affine"]["nll_pl"] + 1e-5
    assert tm["lpl_affine"]["nll_pl"] < tm["raw_b1"]["nll_pl"] < tm["uniform"]["nll_pl"]
    assert vm["lpl_affine"]["nll_pl"] < vm["raw_b1"]["nll_pl"] < vm["uniform"]["nll_pl"]
    assert vm["lpl_linear"]["nll_pl"] < vm["raw_b1"]["nll_pl"]
    assert vm["lpl_affine"]["seat_nll_tenpai"] < vm["raw_b1"]["seat_nll_tenpai"]
    assert vm["raw_b1"]["marg_l1_vs_b1_tenpai"] > 0.0

    # Recovered temperatures reflect true (0.65, 0.40) and beta_tenpai separates orphans vs simples.
    assert 0.45 < pa["alpha_bag"] < 0.85
    assert 0.20 < pa["alpha_tenpai"] < 0.60
    assert pa["alpha_tenpai"] < pa["alpha_bag"]
    assert pl["beta_tenpai_mean_orphan"] > pl["beta_tenpai_mean_simple"]
    print(
        f"PASS[test_4/lpl_fit]: val_nll uniform={vm['uniform']['nll_pl']:.2f} "
        f"raw_b1={vm['raw_b1']['nll_pl']:.2f} affine={vm['lpl_affine']['nll_pl']:.2f} "
        f"linear={vm['lpl_linear']['nll_pl']:.2f} | alpha=({pa['alpha_bag']:.2f},{pa['alpha_tenpai']:.2f})"
    )


def test_5_scarcity_proposal_coverage_invariants_and_seq_ess() -> None:
    """Verify conservation, 0% furiten, coverage, wait histogram, shortlist danger, and seq ESS."""
    mext = _import_mext()
    bank = build_synthetic_conserved_bank(n_roots=32, seed=20261227, num_threads=4, mext=mext)
    fit = fit_lpl_affine_and_linear_theta(
        bank["c_supply"],
        bank["seat_cap"],
        bank["seat_mode"],
        bank["genb_mask"],
        bank["true_hands"],
        bank["base_theta"],
        quad_ids=bank["quad_ids"],
        num_threads=4,
        mext=mext,
    )
    va = fit["val_idx"]
    val_meta = {
        "desc_bk": bank["desc_bk"][va],
        "cand_slots": [bank["cand_slots"][int(i)] for i in va.tolist()],
    }
    cov_res = eval_scarcity_proposal_coverage(
        bank["c_supply"][va],
        bank["seat_cap"][va],
        bank["seat_mode"][va],
        bank["genb_mask"][va],
        bank["true_hands"][va],
        {k: v[va] for k, v in fit["theta_arms"].items()},
        base_theta=bank["base_theta"][va],
        k_samples=48,
        seed=95010,
        num_threads=4,
        bank_meta=val_meta,
        mext=mext,
    )
    for arm in ("uniform", "raw_b1", "lpl_affine", "lpl_linear"):
        r = cov_res[arm]
        assert r["conservation_violations"] == 0 and r["conservation_pass_rate"] == 1.0
        assert r["furiten_violations"] == 0 and r["furiten_rate"] == 0.0
        assert r["valid_world_rate"] == 1.0
        assert r["imh_accept_rate_mean"] > 0.5
        assert r["ms_per_root"] > 0.0 and r["worlds_per_sec"] > 0.0

        cov = r["coverage"]
        assert 0.0 < cov["riichi_struct_wait_cov"] <= 1.0
        prop_h = sum(cov[f"prop_wait_hist_{b}"] for b in ("1", "2", "3", "4p"))
        true_h = sum(cov[f"true_wait_hist_{b}"] for b in ("1", "2", "3", "4p"))
        assert abs(prop_h - 1.0) < 1e-6 and abs(true_h - 1.0) < 1e-6

        dan = r["danger"]["worlds_any"]
        assert dan["n_pairs"] > 0 and 0.0 <= dan["brier"] <= 1.0 and dan["log_loss"] >= 0.0

        ess = r["seq_ess"]
        assert ess["n_roots"] == float(va.size)
        assert 0.5 < ess["ess_frac_mean"] <= 1.0
        assert (
            0.0
            < ess["ess_min"]
            <= ess["ess_p10"]
            <= ess["ess_p50"]
            <= ess["ess_p90"]
            <= 48.0 + 1e-6
        )
    print("PASS[test_5/proposal_coverage_and_seq_ess]")


def test_6_worlds_34_to_4x37_and_bank_npz_roundtrip() -> None:
    """Verify exact 37-tile red-5 conservation and both `.npz` bank schemas in `_load_real_bank`."""
    mext = _import_mext()
    bank = build_synthetic_conserved_bank(n_roots=12, seed=20261228, num_threads=2, mext=mext)
    g_cnt = 12
    sup = bank["c_supply"]
    hands = bank["true_hands"]
    wall = sup - hands.sum(axis=1)
    red_unseen = np.stack([(sup[:, f] > 0).astype(np.uint8) for f in (4, 13, 22)], axis=1)

    w4 = worlds_34_to_4x37(hands[:, None], wall[:, None], red_unseen, seed=77)
    assert w4.shape == (g_cnt, 1, 4, 37) and w4.dtype == np.uint8
    for r_i, face in enumerate((4, 13, 22)):
        assert np.array_equal(w4[:, 0, :, 34 + r_i].sum(axis=1), red_unseen[:, r_i])
        merged = w4[:, 0, :, face].sum(axis=1) + w4[:, 0, :, 34 + r_i].sum(axis=1)
        assert np.array_equal(merged, sup[:, face])
    assert np.array_equal(w4[:, 0, :3, :].sum(axis=2), bank["seat_cap"])

    # Build a realistic blind_fork_eval-schema `.npz` with bf16 genbutsu tok_pub and b1_probs [G,4,37].
    tok_pub = np.zeros((g_cnt, 39, 128), dtype=np.uint16)
    bf16_one = np.uint16(0x3F80)
    gb_cols = (28, 34, 40)
    for g in range(g_cnt):
        for s in range(3):
            mask = int(bank["genb_mask"][g, s])
            for f in range(34):
                if (mask >> f) & 1:
                    tok_pub[g, f, gb_cols[s]] = bf16_one
    b1_p37 = np.full((g_cnt, 4, 37), 0.25, dtype=np.float32)
    phys_t = _witness_phys(
        mext, hands.astype(np.uint8), bank["seat_cap"], bank["genb_mask"], bank["seat_mode"] > 0
    )
    sb_dummy = np.arange(g_cnt * 8, dtype=np.uint8).reshape(g_cnt, 8)
    lc = np.full((g_cnt,), 4, dtype=np.int32)

    with tempfile.TemporaryDirectory() as td:
        p_real = Path(td) / "bank_mock_real.npz"
        np.savez(
            p_real,
            w_true=w4[:, 0],
            w_true_valid=np.ones(g_cnt, dtype=np.uint8),
            tok_pub=tok_pub,
            opp_riichi=bank["seat_mode"],
            b1_probs=b1_p37,
            phys_true=phys_t,
            state_bytes=sb_dummy,
            desc_bk=bank["desc_bk"],
            legal_counts=lc,
            quad_id=bank["quad_ids"],
        )
        loaded = _load_real_bank(p_real, cand_ckpt="", wire_version=6, max_roots=0, mext=mext)
        assert np.array_equal(loaded["c_supply"], sup)
        assert np.array_equal(loaded["seat_cap"], bank["seat_cap"])
        assert np.array_equal(loaded["seat_mode"], bank["seat_mode"])
        assert np.array_equal(loaded["genb_mask"], bank["genb_mask"])
        assert np.array_equal(loaded["true_hands"], hands)
        assert np.array_equal(loaded["red_unseen"], red_unseen)
        assert len(loaded["cand_slots"]) == g_cnt

        # Exercise `use_real=True` compute_world_physics_batch path via lightweight proxy.
        calls: list[tuple[int, int]] = []

        class _PhysProxy:
            def __getattr__(self, name: str) -> Any:
                return getattr(mext, name)

            def compute_world_physics_batch(
                self,
                sp: Any,
                sb_l: list[bytes],
                worlds_4x37: np.ndarray,
                valid: np.ndarray,
                _r: bool,
            ) -> np.ndarray:
                assert worlds_4x37.ndim == 4 and worlds_4x37.shape[2:] == (4, 37)
                calls.append((int(worlds_4x37.shape[0]), int(worlds_4x37.shape[1])))
                h_m = worlds_4x37[:, :, :3, :34].copy()
                for r_i, f in enumerate((4, 13, 22)):
                    h_m[:, :, :, f] += worlds_4x37[:, :, :3, 34 + r_i]
                return _witness_phys(
                    mext,
                    h_m,
                    loaded["seat_cap"][:, None, :],
                    loaded["genb_mask"][:, None, :],
                    (loaded["seat_mode"] > 0)[:, None, :],
                )

        cov_real = eval_scarcity_proposal_coverage(
            loaded["c_supply"],
            loaded["seat_cap"],
            loaded["seat_mode"],
            loaded["genb_mask"],
            loaded["true_hands"],
            {"uniform": np.zeros((g_cnt, 3, 34), dtype=np.float64)},
            k_samples=8,
            num_threads=2,
            bank_meta=loaded,
            sp=object(),
            mext=_PhysProxy(),
        )
        assert calls == [(g_cnt, 8)]
        assert cov_real["uniform"]["conservation_violations"] == 0

        # Also verify pre-extracted bank schema.
        p_pre = Path(td) / "bank_pre.npz"
        np.savez(
            p_pre,
            c_supply=sup,
            seat_cap=bank["seat_cap"],
            seat_mode=bank["seat_mode"],
            genb_mask=bank["genb_mask"],
            true_hands=hands,
            base_theta=bank["base_theta"],
            quad_ids=bank["quad_ids"],
        )
        loaded_pre = _load_real_bank(p_pre, cand_ckpt="", wire_version=6, max_roots=8, mext=mext)
        assert loaded_pre["c_supply"].shape == (8, 34)
    print("PASS[test_6/worlds_4x37_and_bank_roundtrip]")


def test_7_cli_synthetic_smoke_and_json_out() -> None:
    """Verify CLI `--synthetic-smoke --json-out` end-to-end execution and schema."""
    with tempfile.TemporaryDirectory() as td:
        out_json = Path(td) / "probe_out.json"
        rc = main(
            [
                "--synthetic-smoke",
                "--synthetic-roots",
                "32",
                "--k-samples",
                "32",
                "--num-threads",
                "4",
                "--json-out",
                str(out_json),
            ]
        )
        assert rc == 0 and out_json.is_file()
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        assert payload["mode"] == "synthetic_smoke"
        assert payload["fit"]["n_valid_lpl"] == 32
        assert set(payload["proposal_val"]) == {"uniform", "raw_b1", "lpl_affine", "lpl_linear"}
        for arm in payload["proposal_val"].values():
            assert arm["conservation_violations"] == 0 and arm["furiten_violations"] == 0
    print("PASS[test_7/cli_synthetic_smoke]")


def run_all() -> int:
    t0 = time.perf_counter()
    test_1_b1_log_odds_gauge_invariance_and_red5_collapse()
    test_2_grouped_split_zero_leakage_and_balance()
    test_3_witness_wait_mask_exact_parity()
    test_4_lpl_fit_recovery_and_furiten_exclusion()
    test_5_scarcity_proposal_coverage_invariants_and_seq_ess()
    test_6_worlds_34_to_4x37_and_bank_npz_roundtrip()
    test_7_cli_synthetic_smoke_and_json_out()
    print(f"ALL 7 PROBE_JOINT_DFA_LPL TESTS PASSED ({time.perf_counter() - t0:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all())
