"""CLI entrypoint for hydra3_v8.probe_joint_dfa_lpl."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from hydra3_v8.probe_lpl.core import (
    _CORE,
    _import_mext,
    fit_lpl_affine_and_linear_theta,
)
from hydra3_v8.probe_lpl.coverage import (
    _load_real_bank,
    build_synthetic_conserved_bank,
    eval_scarcity_proposal_coverage,
)


def _format_table(fit_res: Mapping[str, Any], cov_res: Mapping[str, Any]) -> str:
    hdr = (
        f"{'Arm':11s} | {'ValNLL':>7s} | {'BagNLL':>6s} | {'TenNLL':>6s} | {'L1_H':>5s} | "
        f"{'L1_B1':>5s} | {'ms/rt':>6s} | {'w/s':>8s} | {'Acc%':>5s} | {'ESS%':>5s} | "
        f"{'RiiCov':>6s} | {'Brier':>6s} | {'Fur%':>4s}"
    )
    lines = [hdr, "-" * len(hdr)]
    for arm in ("uniform", "raw_b1", "lpl_affine", "lpl_linear"):
        vm, cm = fit_res["val_metrics"][arm], cov_res.get(arm, {})
        cov, dan = cm.get("coverage", {}), cm.get("danger", {}).get("worlds_any", {})
        ess = cm.get("seq_ess", {})
        lines.append(
            f"{arm:11s} | {vm['nll_pl']:7.3f} | {vm['seat_nll_bag']:6.3f} | "
            f"{vm['seat_nll_tenpai']:6.3f} | {vm['marg_l1_seat_all']:5.2f} | "
            f"{vm['marg_l1_vs_b1_all']:5.3f} | {cm.get('ms_per_root', 0.0):6.3f} | "
            f"{cm.get('worlds_per_sec', 0.0):8.0f} | {100.0 * cm.get('imh_accept_rate_mean', 0.0):5.1f} | "
            f"{100.0 * ess.get('ess_frac_mean', 0.0):5.1f} | "
            f"{cov.get('riichi_struct_wait_cov', 0.0):6.3f} | {dan.get('brier', 0.0):6.4f} | "
            f"{100.0 * cm.get('furiten_rate', 0.0):4.1f}"
        )
    pa, pl = fit_res["params"]["lpl_affine"], fit_res["params"]["lpl_linear"]
    lines.append(
        f"L_PL fit: val={fit_res['n_val']}/{fit_res['n_valid_lpl']} "
        f"(excl={fit_res['n_excluded_lpl']}, fur_rii={fit_res['n_furiten_riichi_seats']}/"
        f"{fit_res['n_riichi_seats']}) | affine=({pa['alpha_bag']:.3f},{pa['alpha_tenpai']:.3f}) | "
        f"linear=({pl['alpha_bag']:.3f},{pl['alpha_tenpai']:.3f}), "
        f"beta_ten=({pl['beta_tenpai_mean_simple']:+.3f},{pl['beta_tenpai_mean_orphan']:+.3f}) | "
        f"best={fit_res['best_calibrated']}"
    )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for `hydra3_v8.probe_joint_dfa_lpl`."""
    ap = argparse.ArgumentParser(
        description="Benchmark 3-seat Scarcity Joint DFA & L_PL calibration."
    )
    ap.add_argument("--bank", default="", help="Offline bank `.npz` (e.g. bank_mortal_2k.npz).")
    ap.add_argument("--tables", dest="tables_dir", default="mahcu/assets")
    ap.add_argument("--cand-ckpt", default="", help="Frozen Hero checkpoint for B1 log-odds.")
    ap.add_argument("--wire-version", type=int, default=6, choices=(6, 7, 8))
    ap.add_argument("--k-samples", type=int, default=192)
    ap.add_argument("--num-threads", type=int, default=16)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--reg-l2", type=float, default=1.0e-4)
    ap.add_argument("--linear-reg-l2", type=float, default=1.0e-2)
    ap.add_argument("--max-roots", type=int, default=0)
    ap.add_argument("--seed", type=int, default=95003)
    ap.add_argument("--synthetic-smoke", action="store_true")
    ap.add_argument("--synthetic-roots", type=int, default=64)
    ap.add_argument("--json-out", default="")
    return ap


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for L_PL calibration and Scarcity 3-seat proposal evaluation."""
    args, mext, t0 = build_arg_parser().parse_args(argv), _import_mext(), time.monotonic()
    if args.synthetic_smoke:
        data = build_synthetic_conserved_bank(
            int(args.synthetic_roots),
            seed=int(args.seed),
            num_threads=max(1, min(int(args.num_threads), 8)),
            mext=mext,
        )
    else:
        if not args.bank:
            raise ValueError("Pass --bank <path.npz> or --synthetic-smoke.")
        data = _load_real_bank(
            args.bank,
            cand_ckpt=str(args.cand_ckpt),
            wire_version=int(args.wire_version),
            max_roots=int(args.max_roots),
            mext=mext,
        )
    core = tuple(data[k] for k in _CORE)
    fit_res = fit_lpl_affine_and_linear_theta(
        *core,
        data["base_theta"],
        quad_ids=data.get("quad_ids"),
        b1_exp_hands=data.get("b1_exp_hands"),
        val_frac=float(args.val_frac),
        reg_l2=float(args.reg_l2),
        linear_reg_l2=float(args.linear_reg_l2),
        num_threads=int(args.num_threads),
        mext=mext,
    )
    va = fit_res["val_idx"]
    sb, cs = data.get("state_bytes"), data.get("cand_slots")
    val_meta = {
        "state_bytes": None if sb is None else [sb[int(i)] for i in va.tolist()],
        "cand_slots": None if cs is None else [cs[int(i)] for i in va.tolist()],
        **{
            k: None if data.get(k) is None else data[k][va]
            for k in ("phys_true", "red_unseen", "desc_bk", "b2_danger_probs")
        },
    }
    cov_res = eval_scarcity_proposal_coverage(
        *(a[va] for a in core),
        {k: v[va] for k, v in fit_res["theta_arms"].items()},
        base_theta=data["base_theta"][va],
        k_samples=int(args.k_samples),
        seed=int(args.seed),
        num_threads=int(args.num_threads),
        bank_meta=val_meta,
        tables_dir=str(args.tables_dir),
        wire_version=int(args.wire_version),
        mext=mext,
    )
    print(_format_table(fit_res, cov_res))
    if args.json_out:
        summary = {
            "mode": "synthetic_smoke" if args.synthetic_smoke else "bank",
            "bank": str(args.bank),
            "elapsed_s": time.monotonic() - t0,
            "proposal_val": cov_res,
            "fit": {
                k: v for k, v in fit_res.items() if k not in ("theta_arms", "train_idx", "val_idx")
            },
        }
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_p.with_suffix(out_p.suffix + ".tmp")
        tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        tmp.replace(out_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
