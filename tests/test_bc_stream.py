"""Tests for deduplicated MJAI corpus indexing, MahJax-wire replay, and streaming BC."""

from __future__ import annotations

import gzip
import json
import os
from compression import zstd
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra3 import _arena
from hydra3.arguments import parser
from hydra3.bc_kernels import gather_bc_batch
from hydra3.checkpoint import load_checkpoint, save_checkpoint
from hydra3.learn import bc
from hydra3.learn_batch import pad_candidates_fixed
from hydra3.learn_bc import _allocate_gpu_slot, _scheduled_lr
from hydra3.model import ModelConfig, Policy

_TILES = [
    *[f"{i}m" for i in range(1, 10)],
    *[f"{i}p" for i in range(1, 10)],
    *[f"{i}s" for i in range(1, 10)],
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


def _dialect_a_riichi_pon_game() -> bytes:
    """Minimal valid 4p game with 2-step riichi, reach_accepted->pon lookahead, and deltas."""
    events = [
        {"type": "start_game"},
        {
            "type": "start_kyoku",
            "bakaze": "E",
            "kyoku": 1,
            "honba": 0,
            "kyotaku": 0,
            "oya": 0,
            "scores": [25000, 25000, 25000, 25000],
            "dora_marker": "1m",
            "tehais": [
                # Tenpai after discarding 9s: 123m 456m 789m 234p 5m (waits on 5m)
                ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "2p", "3p", "4p", "5m"],
                ["1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "1s", "2s", "3s", "E"],
                # Seat 2 holds two 9s so it can pon seat 0's riichi discard 9s
                ["9s", "9s", "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "E", "S", "W"],
                ["1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s", "N", "P", "F", "C"],
            ],
        },
        {"type": "tsumo", "actor": 0, "pai": "9s"},
        {"type": "reach", "actor": 0},
        {"type": "dahai", "actor": 0, "pai": "9s", "tsumogiri": True},
        {"type": "reach_accepted", "actor": 0},
        {"type": "pon", "actor": 2, "target": 0, "pai": "9s", "consumed": ["9s", "9s"]},
        {"type": "dahai", "actor": 2, "pai": "W", "tsumogiri": False},
        {"type": "tsumo", "actor": 3, "pai": "5m"},
        {"type": "dahai", "actor": 3, "pai": "5m", "tsumogiri": True},
        {"type": "hora", "actor": 0, "target": 3, "pai": "5m", "deltas": [3000, 0, 0, -2000]},
        {"type": "end_kyoku"},
        {"type": "end_game"},
    ]
    return ("\n".join(json.dumps(e) for e in events) + "\n").encode("utf-8")


def _dialect_b_jade_game(*, include_players: bool = True) -> bytes:
    """Majsoul Jade dialect: 14-tile dealer hand, target==actor pon, ankan-as-kakan."""
    start: dict[str, object] = {"type": "start_game"}
    if include_players:
        start["players"] = [
            {"final_score": 31000},
            {"final_score": 25000},
            {"final_score": 24000},
            {"final_score": 20000},
        ]
    events: list[dict[str, object]] = [
        start,
        {
            "type": "start_kyoku",
            "bakaze": "E",
            "kyoku": 1,
            "honba": 0,
            "kyotaku": 0,
            "oya": 0,
            "scores": [25000, 25000, 25000, 25000],
            "dora_marker": "9p",
            "tehais": [
                # Dealer has 14 tiles (last tile E is opening draw)
                [
                    "1m",
                    "2m",
                    "3m",
                    "4p",
                    "5p",
                    "6p",
                    "7s",
                    "8s",
                    "9s",
                    "2s",
                    "3s",
                    "4s",
                    "P",
                    "E",
                ],
                ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "S"],
                # Seat 2 has two E tiles to pon dealer's E (with buggy target==actor=2)
                ["E", "E", "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "W", "N"],
                ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "F", "C", "P", "P"],
            ],
        },
        {"type": "dahai", "actor": 0, "pai": "E", "tsumogiri": False},
        {"type": "pon", "actor": 2, "target": 2, "pai": "E", "consumed": ["E", "E"]},
        {"type": "dahai", "actor": 2, "pai": "W", "tsumogiri": False},
        {"type": "tsumo", "actor": 3, "pai": "F"},
        {"type": "dahai", "actor": 3, "pai": "F", "tsumogiri": True},
        {"type": "tsumo", "actor": 0, "pai": "P"},
        {"type": "hora", "actor": 0, "target": 0, "pai": "P"},
        {"type": "end_kyoku"},
        {"type": "end_game"},
    ]
    return ("\n".join(json.dumps(e) for e in events) + "\n").encode("utf-8")


def test_index_mjai_corpus_dedupes_skips_bak_and_splits_disjoint(tmp_path: Path) -> None:
    game_a = _dialect_a_riichi_pon_game()
    game_b = _dialect_b_jade_game()

    d_tenhou = tmp_path / "tenhou-houou-2024"
    d_throne = tmp_path / "majsoul-throne-2025"
    d_jade = tmp_path / "majsoul-jade-2024"
    d_xml = tmp_path / "tenhou-original-xml"
    for d in (d_tenhou, d_throne, d_jade, d_xml):
        d.mkdir(parents=True)

    (d_tenhou / "2024010100gm-00a9-0000-deadbeef.mjai.json.zst").write_bytes(zstd.compress(game_a))
    # Exact duplicate in majsoul-throne-2025 (nested zstd+gzip)
    (d_throne / "2024010100gm-00a9-0000-deadbeef.mjai.json.zst").write_bytes(
        zstd.compress(gzip.compress(game_a))
    )
    # Jade primary + .bak duplicate + gzip sibling
    (d_jade / "240101_aaaaaaaa_bbbb.mjai.json.zst").write_bytes(zstd.compress(game_b))
    (d_jade / "240101_aaaaaaaa_bbbb.mjai.json.zst.bak").write_bytes(zstd.compress(game_b))
    (d_jade / "240102_cccccccc_dddd.mjai.json.gz").write_bytes(gzip.compress(game_b))
    (d_xml / "archive.db").write_bytes(b"sqlite")

    manifest = tmp_path / "manifest.tsv"
    train, val, total_files, skipped, dupes = _arena.index_mjai_corpus(
        str(tmp_path), 42, 1, str(manifest)
    )
    assert total_files == 5  # tenhou-original-xml dir skipped wholesale
    assert skipped == 1  # .bak file skipped
    assert dupes == 1  # throne-2025 dupe of tenhou-2024 dropped
    assert len(train) == 2 and len(val) == 1
    assert set(train).isdisjoint(set(val))
    all_paths = train + val
    assert all("majsoul-throne-2025" not in p for p in all_paths)
    assert any("tenhou-houou-2024" in p for p in all_paths)
    assert all(not p.endswith(".bak") for p in all_paths)

    # Manifest reload must be bit-identical
    train2, val2, total2, skipped2, dupes2 = _arena.index_mjai_corpus(
        str(tmp_path), 42, 1, str(manifest)
    )
    assert (train2, val2, total2, skipped2, dupes2) == (train, val, total_files, skipped, dupes)

    # Reloading with a different val_games must resplit losslessly (zero orphaned games)
    train_v2, val_v2, *_ = _arena.index_mjai_corpus(str(tmp_path), 42, 2, str(manifest))
    assert len(val_v2) == 2 and len(train_v2) == 1
    assert set(train_v2).isdisjoint(set(val_v2))
    assert val_v2 + train_v2 == val + train

    train_v0, val_v0, *_ = _arena.index_mjai_corpus(str(tmp_path), 42, 0, str(manifest))
    assert len(val_v0) == 0 and len(train_v0) == 3
    assert train_v0 == val + train


def test_replay_mjai_dialects_compression_and_riichi_pon_lookahead() -> None:
    raw_a = _dialect_a_riichi_pon_game()
    # Test raw, zstd, gzip, and nested zstd+gzip produce identical replay
    nested = zstd.compress(gzip.compress(raw_a))
    tok_b, act_b, legal, chosen, seats, targets, scores, ranks = _arena.replay_mjai_bytes(nested)
    tok_b0, act_b0, legal0, chosen0, seats0, targets0, scores0, ranks0 = _arena.replay_mjai_bytes(
        raw_a
    )
    assert (tok_b, act_b, legal, chosen, seats, targets, scores, ranks) == (
        tok_b0,
        act_b0,
        legal0,
        chosen0,
        seats0,
        targets0,
        scores0,
        ranks0,
    )
    assert scores == [27000, 25000, 25000, 23000]
    assert ranks == [1, 2, 3, 4]
    # Verify seat 2's pon on seat 0's riichi discard was labeled ACTION_PON (75), not PASS (84)
    act = np.frombuffer(act_b, dtype=np.int32).reshape(-1, 16)
    off = 0
    chosen_ids: list[tuple[int, int]] = []
    for lcnt, cidx, seat in zip(legal, chosen, seats, strict=True):
        chosen_ids.append((seat, int(act[off + cidx, 0])))
        off += lcnt
    assert (0, 72) in chosen_ids  # Step 1 riichi declaration
    assert (2, 75) in chosen_ids  # Pon after reach_accepted lookahead
    assert (0, 74) in chosen_ids  # Ron win

    # Dialect B with and without players metadata (fallback HandEvaluator)
    tok_j1, _, legal_j1, _, _, _, scores_j1, ranks_j1 = _arena.replay_mjai_bytes(
        _dialect_b_jade_game(include_players=True)
    )
    tok_j2, _, legal_j2, _, _, _, scores_j2, ranks_j2 = _arena.replay_mjai_bytes(
        _dialect_b_jade_game(include_players=False)
    )
    assert tok_j1 == tok_j2 and legal_j1 == legal_j2
    assert scores_j1 == [31000, 25000, 24000, 20000]
    assert ranks_j1 == [1, 2, 3, 4]
    assert ranks_j2[0] == 1 and scores_j2[0] > 25000


def test_mahjax_rust_wire_parity() -> None:
    os.environ["JAX_PLATFORMS"] = "cpu"
    import jax
    import jax.numpy as jnp
    from hydra3 import engine

    engine.select()
    import mahjax
    from hydra3.mahjax_actions import action_descriptors
    from hydra3.mahjax_tokens import actor_tokens

    env = mahjax.make("red_4p", round_mode="half", order_points=[0, 0, 0, 0])
    jit_step = jax.jit(env.step)
    jit_tokens = jax.jit(actor_tokens)
    jit_actions = jax.jit(action_descriptors)

    key = jax.random.key(12345)
    state = env.init(key)
    events: list[dict[str, object]] = [{"type": "start_game"}]
    mj_records: list[tuple[int, np.ndarray, np.ndarray]] = []

    def face_of(t37: int) -> int:
        return {34: 4, 35: 13, 36: 22}.get(t37, t37)

    def emit_start_kyoku(st) -> None:
        rs = st.round_state
        rnd, oya, ld = int(rs.round), int(rs.dealer), int(rs.last_draw)
        h37 = np.asarray(st.players.hand_with_red, dtype=int)
        tehais = []
        for s in range(4):
            counts = h37[s].copy()
            if s == oya and ld >= 0 and counts[ld] > 0:
                counts[ld] -= 1
            hand_list: list[str] = []
            for t in range(37):
                hand_list.extend([_TILES[t]] * int(counts[t]))
            tehais.append(hand_list)
        events.append(
            {
                "type": "start_kyoku",
                "bakaze": ["E", "S", "W", "N"][rnd // 4],
                "kyoku": (rnd % 4) + 1,
                "honba": int(rs.honba),
                "kyotaku": int(rs.kyotaku),
                "oya": oya,
                "scores": [int(x) * 100 for x in np.asarray(rs.score)],
                "dora_marker": _TILES[int(rs.dora_indicators[0])],
                "tehais": tehais,
            }
        )
        if ld >= 0:
            events.append({"type": "tsumo", "actor": oya, "pai": _TILES[ld]})

    emit_start_kyoku(state)
    rng = np.random.default_rng(12346)
    prev_dora = int((np.asarray(state.round_state.dora_indicators) >= 0).sum())
    prev_riichi = np.asarray(state.players.riichi, dtype=bool).copy()
    prev_deck = int(state.round_state.next_deck_ix)
    prev_last = int(state.round_state.last_deck_ix)

    for _ in range(180):
        if bool(state.terminated | state.truncated):
            break
        legal_ids = np.flatnonzero(np.asarray(state.legal_action_mask, dtype=bool))
        if len(legal_ids) == 1 and int(legal_ids[0]) == 86:
            events.append({"type": "end_kyoku"})
            key, sk = jax.random.split(key)
            state = jit_step(state, jnp.int32(86), sk)
            if not bool(state.terminated | state.truncated):
                emit_start_kyoku(state)
                prev_dora = int((np.asarray(state.round_state.dora_indicators) >= 0).sum())
                prev_riichi = np.asarray(state.players.riichi, dtype=bool).copy()
                prev_deck = int(state.round_state.next_deck_ix)
                prev_last = int(state.round_state.last_deck_ix)
            continue

        actor = int(state.current_player)
        action = int(rng.choice(legal_ids))
        tok_f32 = np.asarray(jit_tokens(state), dtype=np.float32).copy()
        act_all = np.asarray(jit_actions(state), dtype=np.int32)
        mj_records.append((actor, tok_f32, act_all[act_all[:, 0] >= 0].copy()))

        rs = state.round_state
        ld, lp, tgt = int(rs.last_draw), int(rs.last_player), int(rs.target)
        h37_a = np.asarray(state.players.hand_with_red[actor], dtype=int)
        pon_a = np.asarray(state.players.pon[actor], dtype=int)
        key, sk = jax.random.split(key)
        ns = jit_step(state, jnp.int32(action), sk)

        if action < 37 or action == 71:
            t = ld if action == 71 else action
            events.append(
                {"type": "dahai", "actor": actor, "pai": _TILES[t], "tsumogiri": action == 71}
            )
        elif action == 72:
            events.append({"type": "reach", "actor": actor})
        elif action == 73:
            events.append({"type": "hora", "actor": actor, "target": actor, "pai": _TILES[ld]})
        elif action == 74:
            events.append({"type": "hora", "actor": actor, "target": lp, "pai": _TILES[tgt]})
        elif action in (75, 76):
            tf = face_of(tgt)
            c = (
                [_TILES[{4: 34, 13: 35, 22: 36}[tf]], _TILES[tf]]
                if action == 76
                else [_TILES[tf], _TILES[tf]]
            )
            events.append(
                {"type": "pon", "actor": actor, "target": lp, "pai": _TILES[tgt], "consumed": c}
            )
        elif action == 77:
            tf = face_of(tgt)
            c = (
                [_TILES[{4: 34, 13: 35, 22: 36}[tf]]]
                if (tf in (4, 13, 22) and h37_a[{4: 34, 13: 35, 22: 36}[tf]] > 0)
                else []
            )
            while len(c) < 3:
                c.append(_TILES[tf])
            events.append(
                {
                    "type": "daiminkan",
                    "actor": actor,
                    "target": lp,
                    "pai": _TILES[tgt],
                    "consumed": c,
                }
            )
        elif 78 <= action <= 83:
            tf = face_of(tgt)
            offs = [(1, 2), (1, 2), (-1, 1), (-1, 1), (-2, -1), (-2, -1)][action - 78]
            ur = (action - 78) % 2 == 1
            c = [
                _TILES[{4: 34, 13: 35, 22: 36}[tf + o]]
                if (ur and tf + o in (4, 13, 22) and h37_a[{4: 34, 13: 35, 22: 36}[tf + o]] > 0)
                else _TILES[tf + o]
                for o in offs
            ]
            events.append(
                {"type": "chi", "actor": actor, "target": lp, "pai": _TILES[tgt], "consumed": c}
            )
        elif 37 <= action <= 70:
            kf = action - 37
            if pon_a[kf] > 0:
                rt = {4: 34, 13: 35, 22: 36}.get(kf, -1)
                kt = rt if (rt >= 0 and h37_a[rt] > 0 and h37_a[kf] == 0) else kf
                events.append({"type": "kakan", "actor": actor, "pai": _TILES[kt]})
            else:
                c = (
                    [_TILES[{4: 34, 13: 35, 22: 36}[kf]]]
                    if (kf in (4, 13, 22) and h37_a[{4: 34, 13: 35, 22: 36}[kf]] > 0)
                    else []
                )
                while len(c) < 4:
                    c.append(_TILES[kf])
                events.append({"type": "ankan", "actor": actor, "consumed": c})
        elif action == 85:
            events.append({"type": "ryukyoku", "reason": "yao9"})

        nl = np.asarray(ns.legal_action_mask, dtype=bool)
        is_dum = len(np.flatnonzero(nl)) == 1 and bool(nl[86])
        cd = int(ns.round_state.next_deck_ix)
        rc = (
            int(ns.round_state.round) != int(state.round_state.round)
            or int(ns.round_state.honba) != int(state.round_state.honba)
            or cd > prev_deck
        )
        if not bool(ns.terminated | ns.truncated):
            if is_dum:
                if action not in (73, 74, 85):
                    events.append({"type": "ryukyoku"})
            elif rc:
                if action not in (73, 74, 85):
                    events.append({"type": "ryukyoku"})
                events.append({"type": "end_kyoku"})
                emit_start_kyoku(ns)
                prev_dora = int((np.asarray(ns.round_state.dora_indicators) >= 0).sum())
                prev_riichi = np.asarray(ns.players.riichi, dtype=bool).copy()
                prev_deck, prev_last = (
                    int(ns.round_state.next_deck_ix),
                    int(ns.round_state.last_deck_ix),
                )
            else:
                cr = np.asarray(ns.players.riichi, dtype=bool)
                for s in range(4):
                    if cr[s] and not prev_riichi[s]:
                        events.append({"type": "reach_accepted", "actor": s})
                prev_riichi = cr.copy()
                cdora = np.asarray(ns.round_state.dora_indicators, dtype=int)
                cdc = int((cdora >= 0).sum())
                for di in range(prev_dora, cdc):
                    events.append({"type": "dora", "dora_marker": _TILES[int(cdora[di])]})
                prev_dora = cdc
                cl, nd = int(ns.round_state.last_deck_ix), int(ns.round_state.last_draw)
                if (cd != prev_deck or cl != prev_last) and nd >= 0:
                    events.append(
                        {"type": "tsumo", "actor": int(ns.current_player), "pai": _TILES[nd]}
                    )
                prev_deck, prev_last = cd, cl
        state = ns

    events.append({"type": "end_game"})
    tok_b, act_b, legal_rs, _, seats_rs, *_ = _arena.replay_mjai_bytes(
        ("\n".join(json.dumps(e) for e in events) + "\n").encode("utf-8")
    )
    assert len(legal_rs) >= len(mj_records)
    tok_rs = (
        torch.frombuffer(bytearray(tok_b), dtype=torch.bfloat16)
        .view(len(legal_rs), 39, 48)
        .float()
        .numpy()
    )
    act_rs_flat = np.frombuffer(act_b, dtype=np.int32).reshape(-1, 16)
    off = 0
    for i, (mja, mjt, mjac) in enumerate(mj_records):
        lcnt = legal_rs[i]
        rsac = act_rs_flat[off : off + lcnt]
        off += lcnt
        assert mja == seats_rs[i]
        np.testing.assert_array_equal(mjac, rsac)
        mjt_bf16 = torch.from_numpy(mjt).to(torch.bfloat16).float().numpy()
        diff = np.abs(mjt_bf16 - tok_rs[i])
        if float(diff.max()) > 0.0:
            coords = [(int(r), int(c)) for r, c in np.argwhere(diff > 0)]
            assert all(r < 34 and c in (5, 17, 26, 35, 44) for r, c in coords)


def test_streaming_bc_cpu_train_eval_and_resume(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "mjai" / "tenhou-houou-2024"
    corpus_dir.mkdir(parents=True)
    raw = _dialect_a_riichi_pon_game()
    for i in range(10):
        (corpus_dir / f"game_{i:02d}.mjai.json.zst").write_bytes(zstd.compress(raw))

    cfg = ModelConfig(width=32, depth=1, heads=2, ff=64, scorer="edit")
    model = Policy(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt = tmp_path / "bc.pt"
    manifest = tmp_path / "manifest.tsv"

    res1 = bc(
        model,
        optimizer,
        source=tmp_path / "mjai",
        device=torch.device("cpu"),
        epochs=1,
        minibatch=4,
        seed=7,
        lr=1e-3,
        min_lr=1e-4,
        warmup_steps=2,
        val_games=2,
        chunk_decisions=16,
        workers=2,
        manifest=manifest,
        output=ckpt,
        max_steps=3,
    )
    assert res1["source_provenance"] == "mjai_stream"
    assert res1["updates"] == 3
    assert res1["val_games"] == 2
    assert ckpt.is_file()

    restored, payload = load_checkpoint(ckpt, torch.device("cpu"))
    assert "bc_state" in payload
    bc_state = payload["bc_state"]
    assert bc_state["global_step"] == 3
    assert bc_state["train_games"] == 8
    assert bc_state["game_cursor"] > 0

    opt2 = torch.optim.AdamW(restored.parameters(), lr=1e-3)
    opt2.load_state_dict(payload["optimizer"])
    res2 = bc(
        restored,
        opt2,
        source=tmp_path / "mjai",
        device=torch.device("cpu"),
        epochs=1,
        minibatch=4,
        seed=7,
        lr=1e-3,
        min_lr=1e-4,
        warmup_steps=2,
        val_games=2,
        chunk_decisions=16,
        workers=2,
        manifest=manifest,
        output=ckpt,
        resume_state=bc_state,
    )
    assert int(res2["global_step"]) > 3
    assert int(res2["games"]) == 8 - int(bc_state["game_cursor"])


def test_bc_profile_is_opt_in_and_later_options_override_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    argv = ["bc", "corpus_dir", "initial.pt", "output.pt"]
    plain = parser().parse_args(argv)
    (tmp_path / "bc.local.args").write_text(
        "--minibatch=2048\n--val-games=512\n--warmup-steps=500\n", encoding="utf-8"
    )
    assert parser().parse_args(argv) == plain
    chosen = parser().parse_args([*argv, "@bc.local.args", "--minibatch=1024"])
    assert (chosen.minibatch, chosen.val_games, chosen.warmup_steps) == (1024, 512, 500)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_streaming_bc_cuda_graphed_smoke(tmp_path: Path) -> None:
    device = torch.device("cuda")
    corpus_dir = tmp_path / "mjai" / "tenhou-houou-2024"
    corpus_dir.mkdir(parents=True)
    raw = _dialect_a_riichi_pon_game()
    for i in range(20):
        (corpus_dir / f"g_{i:02d}.mjai.json.zst").write_bytes(zstd.compress(raw))

    cfg = ModelConfig(width=64, depth=2, heads=2, ff=128, scorer="edit")
    model = Policy(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True, capturable=True)
    ckpt = tmp_path / "bc_gpu.pt"
    telemetry: dict[str, int] = {}

    res = bc(
        model,
        optimizer,
        source=tmp_path / "mjai",
        device=device,
        epochs=1,
        minibatch=16,
        seed=13,
        lr=3e-4,
        min_lr=3e-5,
        warmup_steps=2,
        val_games=4,
        chunk_decisions=64,
        workers=2,
        output=ckpt,
        telemetry=telemetry,
        compile_learner=True,
    )
    assert res["source_provenance"] == "mjai_stream"
    assert int(res["updates"]) >= 2
    assert int(res["val_games"]) == 4
    assert "bc_compute_ns" in telemetry
    # Verify saved checkpoint has portable scalar float lr and loads cleanly on CPU
    restored, payload = load_checkpoint(ckpt, torch.device("cpu"))
    assert isinstance(payload["optimizer"]["param_groups"][0]["lr"], float)
    save_checkpoint(tmp_path / "resaved.pt", restored)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("device_schedule", [True, False])
def test_bc_gather_replay_preserves_rows_and_schedule(device_schedule: bool) -> None:
    device = torch.device("cuda")
    slot = _allocate_gpu_slot(3, 5, device)
    dec = slot.decisions
    dec.tokens.copy_(torch.arange(dec.tokens.numel(), device=device).view_as(dec.tokens) % 97)
    dec.actions.copy_(torch.arange(dec.actions.numel(), device=device).view_as(dec.actions))
    dec.offsets.copy_(torch.tensor([0, 3, 4], device=device))
    dec.legal.copy_(torch.tensor([3, 1, 1], device=device))
    dec.chosen_index.copy_(torch.tensor([2, 0, 0], device=device))
    dec.target.copy_(torch.tensor([1.5, -0.5, -1.5], device=device))
    slot.actor_mask.copy_(dec.legal > 1)
    indices = torch.tensor([0, 1, 2], device=device)
    step = torch.tensor(0, device=device) if device_schedule else None
    lr = torch.empty((), device=device) if device_schedule else None

    def gather():
        return gather_bc_batch(
            dec, slot.actor_mask, indices, 3,
            step=step, lr_out=lr, base_lr=0.01, min_lr=0.001, warmup_steps=2, decay_steps=2,
        )

    gather()  # Compile before capture; the warmup also consumes the first schedule step.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = gather()
    if step is not None:
        assert step.item() == 1

    for n, order in enumerate(([2, 1, 2], [0, 2, 0], [1, 0, 2], [1, 1, 1]), 1):
        indices.copy_(torch.tensor(order, device=device))
        graph.replay()
        actor = slot.actor_mask[indices]
        expected = (
            dec.tokens[indices], pad_candidates_fixed(dec, indices, 3), dec.chosen_index[indices],
            dec.target[indices], actor, actor.sum(),
        )
        for actual, reference in zip(outputs, expected, strict=True):
            torch.testing.assert_close(actual, reference, atol=0, rtol=0)
        if step is not None and lr is not None:
            assert step.item() == n + 1
            assert lr.item() == pytest.approx(_scheduled_lr(n, 4, 0.01, 0.001, 2))
