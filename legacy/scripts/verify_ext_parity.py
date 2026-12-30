#!/usr/bin/env python3
"""1,000-state bit-exact parity verification for 100% GPU native mahcu adapters:
1. Mortal 0308 Net-only parity (forward_net_async vs PyTorch allow_tf32=False on logs_1v3/)
2. Mortal 0308 End-to-End mahcu parity (obs[1012,34] + mask46 + q46 + action vs libriichi+PyTorch)
3. Epsilon-Prism v760 End-to-End mahcu parity (action vs Java EpsilonMjaiServe CPU FP32 & GPU BF16)
"""

from __future__ import annotations

import argparse
import gzip
import json
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, "/home/cachybtw/tmp/mortal-bench/pylib")
sys.path.insert(0, "/home/cachybtw/dev/hydra/Mortal-Policy/mortal")
sys.path.insert(0, "/home/cachybtw/tmp/epsilon-prism")

import libriichi  # noqa: E402
from eval_hydra_vs_epsilon import EpsilonPrismMjaiLogEngine  # noqa: E402
from eval_mortal_v4 import _load_mortal_v4, _mask_event_for_seat  # noqa: E402

TILE_NAMES = [
    "1m",
    "2m",
    "3m",
    "4m",
    "5m",
    "6m",
    "7m",
    "8m",
    "9m",
    "1p",
    "2p",
    "3p",
    "4p",
    "5p",
    "6p",
    "7p",
    "8p",
    "9p",
    "1s",
    "2s",
    "3s",
    "4s",
    "5s",
    "6s",
    "7s",
    "8s",
    "9s",
    "E",
    "S",
    "W",
    "N",
    "P",
    "F",
    "C",
    "5mr",
    "5pr",
    "5sr",
]
TILE_TO_37 = {n: i for i, n in enumerate(TILE_NAMES)}


def mjai_to_mahcu_act(ev: dict[str, Any], last_draw: int, target: int) -> int:
    t = ev.get("type")
    if t == "none":
        return 84
    if t == "dahai":
        if ev.get("tsumogiri"):
            return 71
        return TILE_TO_37[ev["pai"]]
    if t == "reach":
        return 72
    if t == "hora":
        return 73 if target < 0 else 74
    if t == "ryukyoku":
        return 85
    if t == "pon":
        consumed = ev.get("consumed", [])
        return 76 if any(c.endswith("r") for c in consumed) else 75
    if t == "daiminkan":
        return 77
    if t == "chi":
        pai = (
            TILE_TO_37[ev["pai"]] % 34
            if ev["pai"] not in ("5mr", "5pr", "5sr")
            else [4, 13, 22][TILE_TO_37[ev["pai"]] - 34]
        )
        consumed = ev.get("consumed", [])
        has_red = any(c.endswith("r") for c in consumed)
        cs = sorted(
            [4, 13, 22][TILE_TO_37[c] - 34] if TILE_TO_37[c] >= 34 else TILE_TO_37[c]
            for c in consumed
        )
        lo = min(pai, cs[0])
        ci = pai - lo  # 0=ChiL(78/79), 1=ChiM(80/81), 2=ChiR(82/83)
        return 78 + ci * 2 + (1 if has_red else 0)
    if t in ("ankan", "kakan"):
        c0 = ev["pai"] if t == "kakan" else ev["consumed"][0]
        f = [4, 13, 22][TILE_TO_37[c0] - 34] if TILE_TO_37[c0] >= 34 else TILE_TO_37[c0]
        return 37 + f
    return -1


def test_mortal_net_parity(args: argparse.Namespace) -> None:
    print("\n=== [1] Mortal 0308 Net-Only Parity (1,000 real logs_1v3 states vs PyTorch FP32) ===")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    brain, dqn, _ = _load_mortal_v4(args.mortal_pth, device)

    log_dir = REPO_ROOT / "v7/v7.2/eval/hydra711_vs_0308_aivat/logs_1v3"
    logs = sorted(log_dir.glob("*.json.gz"))[:30]
    obs_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    for lp in logs:
        if len(obs_list) >= args.n_states:
            break
        ps = [libriichi.state.PlayerState(p) for p in range(4)]
        with gzip.open(lp, "rt", encoding="utf-8") as f:
            for line in f:
                if len(obs_list) >= args.n_states:
                    break
                ev = json.loads(line)
                for p in range(4):
                    mev = _mask_event_for_seat(ev, p)
                    cans = ps[p].update(json.dumps(mev))
                    if cans.can_act:
                        ob, mk = ps[p].encode_obs(4, False)
                        if int(mk.sum()) >= 2:
                            obs_list.append(ob.astype(np.float32))
                            mask_list.append(mk.astype(np.uint8))
                            if len(obs_list) >= args.n_states:
                                break

    n = len(obs_list)
    obs_arr = np.stack(obs_list, axis=0)
    mask_arr = np.stack(mask_list, axis=0)
    q_chunks = []
    act_chunks = []
    with torch.inference_mode():
        for off in range(0, n, 128):
            x = torch.from_numpy(obs_arr[off : off + 128]).to(device)
            m = torch.from_numpy(mask_arr[off : off + 128]).to(device, dtype=torch.bool)
            phi = brain(x)
            q = dqn(phi, m)
            q_chunks.append(q.cpu().numpy().astype(np.float32))
            act_chunks.append(q.argmax(dim=1).cpu().numpy().astype(np.int32))
    ref_q = np.concatenate(q_chunks, axis=0)
    ref_act = np.concatenate(act_chunks, axis=0)

    bin_path = Path("/home/cachybtw/tmp/mortal_net_parity_1k.bin")
    with bin_path.open("wb") as f:
        f.write(struct.pack("<i", n))
        f.write(obs_arr.tobytes())
        f.write(mask_arr.tobytes())
        f.write(ref_q.tobytes())
        f.write(ref_act.tobytes())

    for prec in ("fp32", "tf32", "bf16"):
        out = subprocess.check_output(
            [str(args.parity_tool), "mortal-net", args.mortal_st, str(bin_path), prec],
            text=True,
        )
        print(out.strip())


def mortal_a46_to_mahcu(a46: int, em: tuple[int, int, int], last_draw: int, target: int) -> int:
    def has(b: int) -> bool:
        return bool((em[b // 32] >> (b % 32)) & 1)

    if 0 <= a46 < 37:
        if a46 == last_draw and has(71):
            return 71
        if has(a46):
            return a46
        return 71 if has(71) else a46
    if a46 == 38:
        return 79 if has(79) else (78 if has(78) else 84)
    if a46 == 39:
        return 81 if has(81) else (80 if has(80) else 84)
    if a46 == 40:
        return 83 if has(83) else (82 if has(82) else 84)
    if a46 == 41:
        return 76 if has(76) else (75 if has(75) else 84)
    if a46 == 42:
        if target >= 0 and has(77):
            return 77
        kans = [f for f in range(34) if has(37 + f)]
        if len(kans) == 1:
            return 37 + kans[0]
        return -2  # multi-kan -> pass-2 kan_select!
    if a46 == 43:
        return 73 if target < 0 else 74
    if a46 == 44:
        return 85
    if a46 == 45:
        return 84
    return -1


def test_end_to_end_mahcu_parity(args: argparse.Namespace) -> None:
    print(
        f"\n=== [2] End-to-End mahcu Trace Parity ({args.n_states} real states, prec={args.prec}) ==="
    )
    prefix = f"/home/cachybtw/tmp/ext_trace_{args.prec}"
    if not args.reuse_trace:
        t0 = time.perf_counter()
        out = subprocess.check_output(
            [
                str(args.parity_tool),
                "dump-mahcu-trace",
                str(REPO_ROOT / "mahcu/assets"),
                args.mortal_st,
                args.eps_bin,
                args.prec,
                str(args.trace_games),
                str(args.n_states),
                prefix,
            ],
            text=True,
        )
        print(f"{out.strip()} (elapsed={time.perf_counter() - t0:.2f}s)")

    # Load recorded GPU decisions
    dec_path = Path(f"{prefix}_decisions.bin")
    records: list[dict[str, Any]] = []
    with dec_path.open("rb") as f:
        (n_dec,) = struct.unpack("<i", f.read(4))
        for _ in range(n_dec):
            hdr = struct.unpack("<iiiiiiiIII", f.read(40))
            obs = np.frombuffer(f.read(1012 * 34 * 4), dtype=np.float32).reshape(1012, 34).copy()
            mask = np.frombuffer(f.read(46), dtype=np.uint8).copy()
            q46 = np.frombuffer(f.read(46 * 4), dtype=np.float32).copy()
            records.append(
                {
                    "game_id": hdr[0],
                    "event_idx": hdr[1],
                    "actor": hdr[2],
                    "mortal_act": hdr[3],
                    "eps_act": hdr[4],
                    "last_draw": hdr[5],
                    "target": hdr[6],
                    "em": (hdr[7], hdr[8], hdr[9]),
                    "obs": obs,
                    "mask": mask,
                    "q46": q46,
                }
            )
    print(f"Loaded {len(records)} real mahcu decision snapshots across games.")

    # Group decisions by game_id -> event_idx
    by_game: dict[int, dict[int, list[dict[str, Any]]]] = {}
    for rec in records:
        by_game.setdefault(rec["game_id"], {}).setdefault(rec["event_idx"], []).append(rec)

    # A. Verify Mortal 0308 end-to-end against libriichi + PyTorch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    brain, dqn, _ = _load_mortal_v4(args.mortal_pth, device)

    m_total = 0
    m_act_agree = 0
    m_mask_exact = 0
    m_obs_max_ch = np.zeros(1012, dtype=np.float32)
    m_q_max_diff = 0.0
    m_mismatches = 0
    m_mask_mismatches = 0

    for gid, ev_map in sorted(by_game.items()):
        lines = Path(f"{prefix}_g{gid}.jsonl").read_text(encoding="utf-8").splitlines()
        ps = [libriichi.state.PlayerState(p) for p in range(4)]
        for idx, line in enumerate(lines):
            if idx in ev_map:
                for rec in ev_map[idx]:
                    p = rec["actor"]
                    ref_obs, ref_mask = ps[p].encode_obs(4, False)
                    diff = np.abs(rec["obs"] - ref_obs)
                    m_obs_max_ch = np.maximum(m_obs_max_ch, diff.max(axis=1))
                    mask_ok = bool(np.array_equal(rec["mask"], ref_mask.astype(np.uint8)))
                    if mask_ok:
                        m_mask_exact += 1
                    elif m_mask_mismatches < 10:
                        m_mask_mismatches += 1
                        g_bits = np.where(rec["mask"] > 0)[0].tolist()
                        r_bits = np.where(ref_mask > 0)[0].tolist()
                        print(
                            f"  [Mortal mask diff] g={gid} ev={idx} p={p} gpu={g_bits} ref={r_bits}"
                        )

                    with torch.inference_mode():
                        x = torch.from_numpy(ref_obs[None].astype(np.float32)).to(device)
                        m = torch.from_numpy(ref_mask[None]).to(device, dtype=torch.bool)
                        rq = dqn(brain(x), m)[0].cpu().numpy()
                    # Compare Q on common legal mask
                    common = (rec["mask"] > 0) & (ref_mask > 0)
                    qd = -1.0
                    if common.any():
                        qd = float(np.abs(rec["q46"][common] - rq[common]).max())
                        m_q_max_diff = max(m_q_max_diff, qd)
                    ref_a46 = int(rq.argmax())
                    if ref_a46 == 37:
                        # Pass-2 riichi discard in libriichi
                        ps_clone = libriichi.state.PlayerState(p)
                        for prev_l in lines[:idx]:
                            ps_clone.update(json.dumps(_mask_event_for_seat(json.loads(prev_l), p)))
                        ps_clone.update(json.dumps({"type": "reach", "actor": p}))
                        o2, m2 = ps_clone.encode_obs(4, False)
                        with torch.inference_mode():
                            rq2 = (
                                dqn(
                                    brain(torch.from_numpy(o2[None].astype(np.float32)).to(device)),
                                    torch.from_numpy(m2[None]).to(device, dtype=torch.bool),
                                )[0]
                                .cpu()
                                .numpy()
                            )
                        d2 = int(rq2.argmax())
                        ref_mahcu = (
                            124
                            if (d2 == rec["last_draw"] and ((rec["em"][2] >> 7) & 1))
                            else (87 + d2)
                        )
                    else:
                        ref_mahcu = mortal_a46_to_mahcu(
                            ref_a46, rec["em"], rec["last_draw"], rec["target"]
                        )
                        if ref_mahcu == -2:
                            o2, m2 = ps[p].encode_obs(4, True)
                            with torch.inference_mode():
                                rq2 = (
                                    dqn(
                                        brain(
                                            torch.from_numpy(o2[None].astype(np.float32)).to(device)
                                        ),
                                        torch.from_numpy(m2[None]).to(device, dtype=torch.bool),
                                    )[0]
                                    .cpu()
                                    .numpy()
                                )
                            k2 = int(rq2.argmax())
                            ref_mahcu = 37 + (k2 if k2 < 34 else [4, 13, 22][k2 - 34])

                    m_total += 1
                    if rec["mortal_act"] == ref_mahcu:
                        m_act_agree += 1
                    else:
                        if m_mismatches < 12:
                            top_ch = np.where(diff.max(axis=1) > 1e-4)[0][:12].tolist()
                            print(
                                f"  [Mortal act diff] g={gid} ev={idx} p={p} gpu={rec['mortal_act']} "
                                f"ref={ref_mahcu} (ref_a46={ref_a46}) "
                                f"q_diff={qd if common.any() else -1:.4f} diff_ch={top_ch}"
                            )
                        m_mismatches += 1
            ev = json.loads(line)
            for p in range(4):
                ps[p].update(json.dumps(_mask_event_for_seat(ev, p)))

    bad_ch = np.where(m_obs_max_ch > 1e-4)[0].tolist()
    print(
        f"MORTAL_E2E_PARITY prec={args.prec} n={m_total} "
        f"act_agree={m_act_agree}/{m_total} ({100.0 * m_act_agree / max(m_total, 1):.2f}%) "
        f"mask_exact={m_mask_exact}/{m_total} max_q_diff={m_q_max_diff:.5f} "
        f"n_diff_channels={len(bad_ch)} first_diff_ch={bad_ch[:25]}"
    )
    if bad_ch:
        for c in bad_ch[:15]:
            print(f"    ch {c:4d}: max_abs_diff={m_obs_max_ch[c]:.5f}")

    # B. Verify Epsilon-Prism v760 end-to-end against Java EpsilonMjaiServe
    eps_dev = "gpu:0" if args.prec == "bf16" else "cpu"
    eps_ref = EpsilonPrismMjaiLogEngine(
        snapshot_dir="/home/cachybtw/tmp/epsilon-prism/epsilon-prism-v760",
        config_path="/home/cachybtw/tmp/epsilon-prism/config/epsilon-prism.toml",
        device=eps_dev,
        infer_batch=64,
        xmx="2g",
    )
    try:
        eps_ref.set_player_ids([0, 1, 2, 3])
        e_total = 0
        e_agree = 0
        e_mismatches = 0
        for gid, ev_map in sorted(by_game.items()):
            lines = Path(f"{prefix}_g{gid}.jsonl").read_text(encoding="utf-8").splitlines()
            for p in range(4):
                eps_ref.start_game(p)
            seen = [0, 0, 0, 0]
            parsed = [json.loads(l) for l in lines]
            for idx, ev in enumerate(parsed):
                if idx in ev_map:
                    for rec in ev_map[idx]:
                        p = rec["actor"]
                        delta = [_mask_event_for_seat(e, p) for e in parsed[seen[p] : idx]]
                        seen[p] = idx
                        resp = eps_ref._rpc(
                            {
                                "op": "react_batch",
                                "states": [{"slot": p, "player_id": p, "events": delta}],
                            }
                        )
                        act_ev = json.loads(resp["reactions"][0])
                        if act_ev.get("type") == "reach":
                            r2 = eps_ref._rpc(
                                {
                                    "op": "react_batch",
                                    "states": [{"slot": p, "player_id": p, "events": [act_ev]}],
                                }
                            )
                            d2_ev = json.loads(r2["reactions"][0])
                            ref_mahcu = (
                                124 if d2_ev.get("tsumogiri") else (87 + TILE_TO_37[d2_ev["pai"]])
                            )
                            eps_ref.start_game(p)
                            seen[p] = 0
                        else:
                            ref_mahcu = mjai_to_mahcu_act(act_ev, rec["last_draw"], rec["target"])
                        e_total += 1
                        if rec["eps_act"] == ref_mahcu:
                            e_agree += 1
                        else:
                            if e_mismatches < 15:
                                print(
                                    f"  [Epsilon act diff] g={gid} ev={idx} p={p} gpu={rec['eps_act']} "
                                    f"ref={ref_mahcu} (java={act_ev}, last_draw={rec['last_draw']}, tgt={rec['target']})"
                                )
                            e_mismatches += 1
                if ev.get("type") == "end_kyoku":
                    # Feed end_kyoku to all slots before resetting seen
                    for p in range(4):
                        delta = [_mask_event_for_seat(e, p) for e in parsed[seen[p] : idx + 1]]
                        seen[p] = idx + 1
                        if delta:
                            eps_ref._rpc(
                                {
                                    "op": "react_batch",
                                    "states": [{"slot": p, "player_id": p, "events": delta}],
                                }
                            )
                            eps_ref.end_kyoku(p)
        print(
            f"EPSILON_E2E_PARITY prec={args.prec} (ref={eps_dev}) n={e_total} "
            f"agree={e_agree}/{e_total} ({100.0 * e_agree / max(e_total, 1):.2f}%)"
        )
    finally:
        eps_ref.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--parity-tool",
        type=Path,
        default=REPO_ROOT / "build/hydra3/hydra3_cpp/hydra3_ext_parity_tool",
    )
    ap.add_argument(
        "--mortal-pth",
        default=str(REPO_ROOT / "v7/v7.1/eval/mortal-models/v4/model_v4_20240308_mortal_min.pth"),
    )
    ap.add_argument(
        "--mortal-st", default=str(REPO_ROOT / "v7/v7.2/eval/ext_weights/mortal_0308.safetensors")
    )
    ap.add_argument(
        "--eps-bin", default=str(REPO_ROOT / "v7/v7.2/eval/ext_weights/epsilon_v760.weights.bin")
    )
    ap.add_argument("--n-states", type=int, default=1000)
    ap.add_argument("--trace-games", type=int, default=8)
    ap.add_argument("--prec", choices=["fp32", "tf32", "bf16"], default="fp32")
    ap.add_argument("--skip-net", action="store_true")
    ap.add_argument("--skip-e2e", action="store_true")
    ap.add_argument("--reuse-trace", action="store_true")
    args = ap.parse_args()
    if not args.skip_net:
        test_mortal_net_parity(args)
    if not args.skip_e2e:
        test_end_to_end_mahcu_parity(args)


if __name__ == "__main__":
    main()
