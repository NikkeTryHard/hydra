"""Fast pure-CPU unit tests for H3GRP2 V_GRP and Wait-Conditioned 13-Step AR B-Net v7.3.

Run strictly on CPU so the local RTX 5070 GPU is never touched:
    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" PYTHONPATH=hydra3_tpu \\
        python3 -u hydra3_tpu/tests/test_bnet_vgrp_tpu.py
"""

from __future__ import annotations

import importlib.util
import math
import struct
import sys
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.bnet_tpu import (
    BLOCK_LENS,
    BLOCK_STARTS,
    BNET_CTX_DIM,
    BNET_NOT_TENPAI,
    FACE37_TO_TOK34,
    BNetV73Config,
    bnet_v73_log_prob,
    bnet_v73_loss,
    bnet_v73_sample_worlds,
    bnet_v73_train_step,
    bnet_v73_wait_log_probs,
    init_bnet_v73_params,
    init_bnet_v73_train_state,
    load_bnet_v73_safetensors,
    sample_wait_targets_from_mask,
    save_bnet_v73_safetensors,
)
from hydra3_tpu.safetensors_io import count_params
from hydra3_tpu.vgrp_h3grp2 import (
    H3GRP2_BIN_BYTES,
    H3GRP2_HEADER_BYTES,
    H3GRP2_MAGIC,
    H3GRP2_PARAM_COUNT,
    K_PERMS_24,
    encode_h3grp2_features,
    h3grp2_predict,
    h3grp2_probs24,
    h3grp2_train_step,
    init_h3grp2_params,
    init_h3grp2_state,
    init_wind_from_dealer,
    load_h3grp2_bin,
    load_h3grp2_safetensors,
    perm4_to_index,
    perms24_to_marginals4x4,
    ranks4_to_perm_index,
    reprice_marginals4x4,
    save_h3grp2_bin,
    save_h3grp2_safetensors,
)

_TINY_BNET_CFG = BNetV73Config(
    enc_dim=32,
    d_model=32,
    n_layers=2,
    n_heads=2,
    ffn_dim=64,
    sf_rank=8,
    wait_rank=16,
    wait_emb_dim=16,
    cond_dropout=0.20,
    lambda_wait=0.25,
)


def _load_train_bnet_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "train_bnet_tpu.py"
    spec = importlib.util.spec_from_file_location("train_bnet_tpu_mod", str(script_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_train_h3grp2_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "train_h3grp2_v72.py"
    spec = importlib.util.spec_from_file_location("train_h3grp2_v72_mod", str(script_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_hidden_batch(
    batch_size: int, seed: int = 123
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic conserved hidden counts `[B, 4, 37]`, `row_sums [B, 4]`, `col_sums [B, 37]`."""
    rng = np.random.default_rng(seed)
    counts = np.zeros((batch_size, 4, 37), dtype=np.int32)
    for b in range(batch_size):
        # Build unseen deck adhering to exact Mahjong caps (4 std, 3 non-red 5s, 1 red 5).
        pool: list[int] = []
        for f in range(37):
            if f >= 34:
                cap = 1
            elif f in (4, 13, 22):
                cap = 3
            else:
                cap = 4
            c = int(rng.integers(0, cap + 1))
            pool.extend([f] * c)
        rng.shuffle(pool)
        # Ensure enough tiles for 3 opponent hands (7..13 tiles each) + wall remainder.
        if len(pool) < 50:
            for f in range(10):
                pool.extend([f] * (4 - pool.count(f)))
        hand_sizes = [int(rng.choice([7, 10, 13])) for _ in range(3)]
        cursor = 0
        for z in range(3):
            for f in pool[cursor : cursor + hand_sizes[z]]:
                counts[b, z, f] += 1
            cursor += hand_sizes[z]
        for f in pool[cursor:]:
            counts[b, 3, f] += 1
    row_sums = counts.sum(axis=2).astype(np.int32)
    col_sums = counts.sum(axis=1).astype(np.int32)
    return counts, row_sums, col_sums


def test_h3grp2_perms_and_features() -> None:
    """Verify exact lexicographic K_PERMS_24 ordering, rank->perm conversion, and 25D features."""
    assert len(K_PERMS_24) == 24
    for idx, perm in enumerate(K_PERMS_24):
        assert perm4_to_index(perm) == idx
    assert K_PERMS_24[0] == (0, 1, 2, 3)
    assert K_PERMS_24[23] == (3, 2, 1, 0)

    # Physical ranks [2, 0, 3, 1] => perm_phys = (1, 3, 0, 2) => index 10.
    r4 = np.array([[2, 0, 3, 1], [0, 1, 2, 3]], dtype=np.int32)
    assert np.array_equal(np.asarray(ranks4_to_perm_index(r4)), np.array([10, 0], dtype=np.int32))

    # With rotated init_wind [2, 3, 0, 1] (init_dealer=2):
    # phys 0 (iw 2) got rank 2; phys 1 (iw 3) got rank 0; phys 2 (iw 0) got rank 3; phys 3 (iw 1) got rank 1.
    # => perm_iw = (3, 1, 2, 0) => perm4_to_index((3, 1, 2, 0)) == 21.
    iw = np.asarray(init_wind_from_dealer(2))
    assert np.array_equal(iw, np.array([2, 3, 0, 1], dtype=np.int32))
    assert int(ranks4_to_perm_index(r4[0], init_wind=iw)) == perm4_to_index((3, 1, 2, 0))

    # 25D feature canonicalization + exact West / All-Last flags matching C++ H3Grp2Mlp.
    scores_phys = np.array([18000.0, 32000.0, 29000.0, 21000.0], dtype=np.float32)
    x_rot = np.asarray(
        encode_h3grp2_features(
            7, 2, 1, scores_phys, init_wind=iw, round_limit=7, west_round_enabled=True
        )
    )
    scores_iw_direct = np.array([29000.0, 21000.0, 18000.0, 32000.0], dtype=np.float32)
    x_dir = np.asarray(
        encode_h3grp2_features(
            7, 2, 1, scores_iw_direct, init_wind=None, round_limit=7, west_round_enabled=True
        )
    )
    assert x_rot.shape == (25,)
    assert np.allclose(x_rot, x_dir, atol=1.0e-6)
    assert math.isclose(float(x_rot[0]), 7.0 / 12.0, abs_tol=1.0e-6)
    assert math.isclose(float(x_rot[1]), 2.0 / 8.0, abs_tol=1.0e-6)
    assert math.isclose(float(x_rot[2]), 1.0 / 4.0, abs_tol=1.0e-6)
    assert float(x_rot[11 + 7]) == 1.0 and float(np.sum(x_rot[11:23])) == 1.0
    assert float(x_rot[23]) == 0.0  # South-4 is not West
    assert float(x_rot[24]) == 1.0  # South-4 is All-Last

    # West-1 (gk=8): is_west=1, is_all_last=0; West-4 (gk=11): is_west=1, is_all_last=1.
    x_w1 = np.asarray(encode_h3grp2_features(8, 0, 0, scores_iw_direct))
    x_w4 = np.asarray(encode_h3grp2_features(11, 0, 0, scores_iw_direct))
    x_no_west = np.asarray(
        encode_h3grp2_features(8, 0, 0, scores_iw_direct, west_round_enabled=False)
    )
    assert float(x_w1[23]) == 1.0 and float(x_w1[24]) == 0.0
    assert float(x_w4[23]) == 1.0 and float(x_w4[24]) == 1.0
    assert float(x_no_west[23]) == 0.0 and float(x_no_west[24]) == 0.0


def test_h3grp2_binary_abi_and_safetensors_roundtrip() -> None:
    """Verify exact 91,772-byte H3GRP2 binary ABI (`8 + 20 + 22936*4`) & safetensors round-trip."""
    assert H3GRP2_HEADER_BYTES == 28
    assert H3GRP2_PARAM_COUNT == 22936
    assert H3GRP2_BIN_BYTES == 91772

    params = init_h3grp2_params(seed=2026)
    with tempfile.TemporaryDirectory() as td:
        bin_path = Path(td) / "vgrp.h3grp2.bin"
        n_written = save_h3grp2_bin(bin_path, params)
        assert n_written == 91772
        raw = bin_path.read_bytes()
        assert len(raw) == 91772
        assert raw[:8] == H3GRP2_MAGIC
        assert struct.unpack_from("<5I", raw, 8) == (1, 25, 128, 128, 24)

        reloaded = load_h3grp2_bin(bin_path)
        for a, b in zip(params, reloaded):
            assert np.array_equal(np.asarray(a), np.asarray(b))

        # Corrupted magic and truncated payload must fail loudly.
        bad_magic = Path(td) / "bad_magic.bin"
        bad_magic.write_bytes(b"H3GRP1\x00\x00" + raw[8:])
        try:
            load_h3grp2_bin(bad_magic)
            raise AssertionError("Expected ValueError for bad magic")
        except ValueError:
            pass

        bad_len = Path(td) / "truncated.bin"
        bad_len.write_bytes(raw[:-4])
        try:
            load_h3grp2_bin(bad_len)
            raise AssertionError("Expected ValueError for truncated H3GRP2 payload")
        except ValueError:
            pass

        st_path = Path(td) / "vgrp.safetensors"
        save_h3grp2_safetensors(st_path, params, metadata={"step": "42"})
        st_params, st_meta = load_h3grp2_safetensors(st_path)
        assert st_meta["format"] == "H3GRP2"
        assert st_meta["step"] == "42"
        for a, b in zip(params, st_params):
            assert np.array_equal(np.asarray(a), np.asarray(b))


def test_h3grp2_doubly_stochastic_and_repricing() -> None:
    """Verify exact Birkhoff doubly-stochastic `[4,4]` marginals and utility repricing."""
    params = init_h3grp2_params(seed=7)
    rng = np.random.default_rng(7)
    scores = rng.uniform(5000.0, 45000.0, size=(16, 4)).astype(np.float32)
    gk = rng.integers(0, 12, size=(16,), dtype=np.int32)
    hb = rng.integers(0, 5, size=(16,), dtype=np.int32)
    ky = rng.integers(0, 4, size=(16,), dtype=np.int32)
    iw = np.asarray(init_wind_from_dealer(rng.integers(0, 4, size=(16,), dtype=np.int32)))

    probs24, marg, util_arena = h3grp2_predict(
        params, gk, hb, ky, scores, init_wind=iw, mode="arena"
    )
    p_np = np.asarray(probs24)
    m_np = np.asarray(marg)
    assert p_np.shape == (16, 24) and m_np.shape == (16, 4, 4)
    assert np.all(m_np >= 0.0)
    assert float(np.max(np.abs(m_np.sum(axis=-1) - 1.0))) < 1.0e-6
    assert float(np.max(np.abs(m_np.sum(axis=-2) - 1.0))) < 1.0e-6

    # Repricing under PL120 = [90, 50, -10, -130] is exact zero-sum across the 4 seats.
    pl120 = np.array([90.0, 50.0, -10.0, -130.0], dtype=np.float32)
    u_pl = np.asarray(reprice_marginals4x4(marg, u4=pl120))
    assert float(np.max(np.abs(u_pl.sum(axis=-1)))) < 1.0e-4
    assert np.all(np.isfinite(np.asarray(util_arena)))
    # Unbatched single-state marginal also works identically.
    m_single = np.asarray(perms24_to_marginals4x4(probs24[0], init_wind=iw[0]))
    assert np.allclose(m_single, m_np[0], atol=1.0e-6)


def test_h3grp2_td0_and_terminal_convergence() -> None:
    """Verify 1-step Markov Bellman TD(0) + terminal 24-perm CE converges cleanly."""
    state = init_h3grp2_state(seed=11)
    # 2-step deterministic chain: s0 (South-3) -> s1 (South-4) -> terminal perm 17.
    x0 = encode_h3grp2_features(6, 0, 0, np.array([35000.0, 26000.0, 21000.0, 18000.0]))
    x1 = encode_h3grp2_features(7, 1, 0, np.array([38000.0, 24000.0, 20000.0, 18000.0]))
    x_cur = jnp.stack([x0, x1], axis=0)
    x_next = jnp.stack([x1, x1], axis=0)
    is_term = jnp.array([False, True], dtype=jnp.bool_)
    term_perm = jnp.array([0, 17], dtype=jnp.int32)

    train_step = jax.jit(h3grp2_train_step)
    p0_before = float(h3grp2_probs24(state.params, x0)[17])
    loss_first = 0.0
    loss_last = 0.0
    for step_i in range(90):
        state, aux = train_step(
            state,
            x_cur=x_cur,
            x_next=x_next,
            is_terminal=is_term,
            term_perm_idx=term_perm,
            lr=1.5e-2,
            ema_decay=0.85,
        )
        if step_i == 0:
            loss_first = float(aux["loss"])
        loss_last = float(aux["loss"])
    p0_after = float(h3grp2_probs24(state.params, x0)[17])
    p1_after = float(h3grp2_probs24(state.params, x1)[17])
    assert math.isfinite(loss_last) and loss_last < loss_first * 0.25
    assert p1_after > 0.90
    assert p0_after > max(0.65, p0_before * 10.0)


def test_bnet_v73_param_count_and_suit_blocks() -> None:
    """Verify default 4.70M param count, ctx_in=257, and exact 12-suit-block partition."""
    cfg_default = BNetV73Config()
    params_default = init_bnet_v73_params(cfg_default, seed=73)
    n_params = count_params(params_default)
    assert 4_500_000 < n_params < 5_000_000, f"Unexpected B-Net v7.3 param count: {n_params}"
    assert params_default["bnet.ctx_proj"].shape == (384, BNET_CTX_DIM)
    assert BNET_CTX_DIM == 257

    covered: list[int] = []
    for blk, (f0, fl) in enumerate(zip(BLOCK_STARTS, BLOCK_LENS)):
        assert fl == (4 if blk == 9 else 3)
        covered.extend(range(f0, f0 + fl))
    assert covered == list(range(37))
    assert BLOCK_STARTS[9] == 27 and BLOCK_LENS[9] == 4  # 4 Winds
    assert BLOCK_STARTS[10] == 31 and BLOCK_LENS[10] == 3  # 3 Dragons
    assert BLOCK_STARTS[11] == 34 and BLOCK_LENS[11] == 3  # 3 Red-5s
    assert FACE37_TO_TOK34[34] == 4 and FACE37_TO_TOK34[35] == 13 and FACE37_TO_TOK34[36] == 22


def test_bnet_v73_forward_loss_grad_and_riichi_weight() -> None:
    """Verify finite loss/grads across all leaves, 2x Riichi weighting, and furiten safety."""
    cfg = _TINY_BNET_CFG
    state = init_bnet_v73_train_state(cfg, seed=101)
    B = 6
    rng = np.random.default_rng(101)
    enc = jnp.asarray(rng.normal(0.0, 0.3, size=(B, 39, cfg.enc_dim)), dtype=jnp.bfloat16)
    b2_logits = jnp.asarray(rng.normal(0.0, 0.5, size=(B, 3, 34)), dtype=jnp.float32)
    counts, row_s, col_s = _make_synthetic_hidden_batch(B, seed=101)

    opp_rii = np.zeros((B, 3), dtype=np.bool_)
    opp_rii[0, 0] = True
    opp_rii[1, 2] = True
    gb = np.zeros((B, 3, 34), dtype=np.bool_)
    gb[0, 0, 5] = (
        True  # Make wait target on state 0 seat 0 deliberately furiten to test 0*inf guard!
    )
    ex = np.zeros((B, 34), dtype=np.bool_)
    ex[1, 10] = True

    wait_tgt = np.full((B, 3), BNET_NOT_TENPAI, dtype=np.int32)
    wait_tgt[0, 0] = 5  # Furiten Riichi target -> must NOT produce NaN!
    wait_tgt[1, 2] = 12  # Valid non-genbutsu Riichi target
    wait_tgt[2, 1] = 7

    def _loss_wrap(p):
        return bnet_v73_loss(
            p,
            cfg,
            enc,
            jnp.asarray(counts),
            jnp.asarray(wait_tgt),
            jnp.asarray(row_s),
            jnp.asarray(col_s),
            b2_wait_logits=b2_logits,
            opp_riichi=jnp.asarray(opp_rii),
            genbutsu_mask=jnp.asarray(gb),
            exhausted_mask=jnp.asarray(ex),
            rng_key=jax.random.PRNGKey(9),
            is_training=True,
        )

    (loss_v, aux), grads = jax.value_and_grad(_loss_wrap, has_aux=True)(state.params)
    assert math.isfinite(float(loss_v)) and float(loss_v) > 0.0
    assert math.isclose(float(aux["riichi_frac"]), 2.0 / 6.0, abs_tol=1.0e-6)
    for k, g in grads.items():
        g_np = np.asarray(g)
        assert bool(np.all(np.isfinite(g_np))), f"Non-finite gradient in {k}"
        assert float(np.linalg.norm(g_np)) > 0.0, f"Zero gradient in {k}"

    # Verify 2x Riichi state upweighting alters weighted loss vs unweighted (`riichi_loss_weight=1.0`).
    cfg_w1 = BNetV73Config(
        enc_dim=cfg.enc_dim,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        ffn_dim=cfg.ffn_dim,
        sf_rank=cfg.sf_rank,
        wait_rank=cfg.wait_rank,
        wait_emb_dim=cfg.wait_emb_dim,
        riichi_loss_weight=1.0,
    )
    loss_w2, aux_w2 = bnet_v73_loss(
        state.params,
        cfg,
        enc,
        jnp.asarray(counts),
        jnp.asarray(wait_tgt),
        jnp.asarray(row_s),
        jnp.asarray(col_s),
        opp_riichi=jnp.asarray(opp_rii),
        is_training=False,
    )
    loss_w1, aux_w1 = bnet_v73_loss(
        state.params,
        cfg_w1,
        enc,
        jnp.asarray(counts),
        jnp.asarray(wait_tgt),
        jnp.asarray(row_s),
        jnp.asarray(col_s),
        opp_riichi=jnp.asarray(opp_rii),
        is_training=False,
    )
    assert abs(float(loss_w2) - float(loss_w1)) > 1.0e-5
    assert math.isclose(
        float(aux_w2["bnet_nll_per_tile"]), float(aux_w1["bnet_nll_per_tile"]), abs_tol=1.0e-5
    )

    # Verify AdamW train step lowers loss on a fixed batch.
    step_fn = jax.jit(
        lambda s, k: bnet_v73_train_step(
            s,
            cfg,
            enc_final=enc,
            target_counts_4x37=jnp.asarray(counts),
            wait_targets=jnp.asarray(wait_tgt),
            row_sums=jnp.asarray(row_s),
            col_sums=jnp.asarray(col_s),
            rng_key=k,
            b2_wait_logits=b2_logits,
            opp_riichi=jnp.asarray(opp_rii),
            genbutsu_mask=jnp.asarray(gb),
            exhausted_mask=jnp.asarray(ex),
            lr=3.0e-3,
        )
    )
    l0 = 0.0
    l_end = 0.0
    for i in range(6):
        state, m = step_fn(state, jax.random.PRNGKey(50 + i))
        if i == 0:
            l0 = float(m["loss"])
        l_end = float(m["loss"])
    assert int(state.step) == 6 and l_end < l0


def test_bnet_v73_exact_conservation_and_hall_forbid() -> None:
    """Verify 100% exact row_sum, col_sum, aka5 caps, and zero forbid violations under Hall lookahead."""
    cfg = _TINY_BNET_CFG
    params = init_bnet_v73_params(cfg, seed=202)
    B = 8
    rng = np.random.default_rng(202)
    enc = jnp.asarray(rng.normal(0.0, 0.4, size=(B, 39, cfg.enc_dim)), dtype=jnp.bfloat16)
    counts, row_s, col_s = _make_synthetic_hidden_batch(B, seed=202)

    # Construct guaranteed-feasible forbid masks (only forbid cells where ground truth counts == 0!).
    forbid = (counts == 0) & (rng.random(counts.shape) < 0.35)
    forbid[:, 3, :] = False  # Keep wall bag unforbidden for realistic Mahjong semantics.

    samp = bnet_v73_sample_worlds(
        params,
        cfg,
        jax.random.PRNGKey(77),
        enc,
        jnp.asarray(row_s),
        jnp.asarray(col_s),
        num_worlds_per_state=4,
        forbid_4x37=jnp.asarray(forbid),
        temperature=0.85,
    )
    w = np.asarray(samp.worlds)  # [32, 4, 37]
    r_exp = np.repeat(row_s, 4, axis=0)
    c_exp = np.repeat(col_s, 4, axis=0)
    f_exp = np.repeat(forbid, 4, axis=0)

    assert w.shape == (32, 4, 37)
    assert np.all(w >= 0)
    assert np.array_equal(w.sum(axis=2), r_exp), "Row-sum (hand size) conservation violated!"
    assert np.array_equal(w.sum(axis=1), c_exp), "Col-sum (TileConserved + aka5) violated!"
    assert np.all(w[:, :, 34:37] <= 1), "Red-5 cap (>1) violated!"
    assert int(np.sum(w[f_exp])) == 0, "Hall marriage forbid mask violated!"


def test_bnet_v73_hard_riichi_wait_masking() -> None:
    """Verify Gate-2 hard Riichi masking: P(u_z=34)=0, P(genbutsu)=0, P(exhausted)=0."""
    cfg = _TINY_BNET_CFG
    params = init_bnet_v73_params(cfg, seed=303)
    B = 4
    rng = np.random.default_rng(303)
    enc = jnp.asarray(rng.normal(0.0, 0.5, size=(B, 39, cfg.enc_dim)), dtype=jnp.bfloat16)
    _, row_s, col_s = _make_synthetic_hidden_batch(B, seed=303)

    opp_rii = np.array(
        [[True, False, True], [True, True, False], [False, True, True], [True, True, True]],
        dtype=np.bool_,
    )
    gb = np.zeros((B, 3, 34), dtype=np.bool_)
    gb[:, 0, [0, 1, 2, 3, 4]] = True
    gb[:, 1, [10, 11, 12]] = True
    gb[3, 2, :] = True  # Degenerate all-genbutsu Riichi seat: must STILL forbid u_z=34 with 0 NaNs!
    ex = np.zeros((B, 34), dtype=np.bool_)
    ex[:, [27, 28, 33]] = True

    wait_lp, valid35 = bnet_v73_wait_log_probs(
        params,
        cfg,
        enc,
        jnp.zeros((B, 3), dtype=jnp.int32),
        opp_riichi=jnp.asarray(opp_rii),
        genbutsu_mask=jnp.asarray(gb),
        exhausted_mask=jnp.asarray(ex),
    )
    lp_np = np.asarray(wait_lp)
    v_np = np.asarray(valid35)
    for b in range(B):
        for z in range(3):
            if opp_rii[b, z]:
                assert not bool(v_np[b, z, BNET_NOT_TENPAI])
                assert (
                    math.isinf(float(lp_np[b, z, BNET_NOT_TENPAI]))
                    and lp_np[b, z, BNET_NOT_TENPAI] < 0
                )
                if not (b == 3 and z == 2):
                    for f in range(34):
                        if gb[b, z, f]:
                            assert not bool(v_np[b, z, f])
                            assert lp_np[b, z, f] == -np.inf
                        elif ex[b, f]:
                            # P1-10: Hero-seen exhausted tiles (e.g. Jigoku Tanki) stay valid!
                            assert bool(v_np[b, z, f])
                            assert math.isfinite(float(lp_np[b, z, f]))

    samp = bnet_v73_sample_worlds(
        params,
        cfg,
        jax.random.PRNGKey(303),
        enc,
        jnp.asarray(row_s),
        jnp.asarray(col_s),
        num_worlds_per_state=64,
        opp_riichi=jnp.asarray(opp_rii),
        genbutsu_mask=jnp.asarray(gb),
        exhausted_mask=jnp.asarray(ex),
    )
    u = np.asarray(samp.wait_u).reshape(B, 64, 3)
    assert np.all(np.isfinite(np.asarray(samp.log_prob)))
    for b in range(B):
        for z in range(3):
            if opp_rii[b, z]:
                assert int(np.sum(u[b, :, z] == BNET_NOT_TENPAI)) == 0
                if not (b == 3 and z == 2):
                    for f in range(34):
                        if gb[b, z, f]:
                            assert int(np.sum(u[b, :, z] == f)) == 0


def test_bnet_v73_sampler_vs_log_prob_exact_parity() -> None:
    """Verify exact 1:1 agreement (`max|diff| < 1e-4`) between sampler and `bnet_v73_log_prob`."""
    cfg = _TINY_BNET_CFG
    params = init_bnet_v73_params(cfg, seed=404)
    B = 4
    rng = np.random.default_rng(404)
    enc = jnp.asarray(rng.normal(0.0, 0.35, size=(B, 39, cfg.enc_dim)), dtype=jnp.bfloat16)
    b2_logits = jnp.asarray(rng.normal(0.0, 0.4, size=(B, 3, 34)), dtype=jnp.float32)
    counts, row_s, col_s = _make_synthetic_hidden_batch(B, seed=404)
    opp_rii = np.array(
        [[True, False, False], [False, True, False], [False, False, True], [True, True, False]]
    )
    gb = np.zeros((B, 3, 34), dtype=np.bool_)
    gb[:, :, 0:4] = True
    ex = col_s[:, :34] == 0
    forbid = (counts == 0) & (rng.random(counts.shape) < 0.3)
    forbid[:, 3, :] = False

    for use_forbid, temp, wtemp, k_per in (
        (False, 1.0, 1.0, 1),
        (True, 0.8, 0.9, 1),
        (True, 1.15, 0.75, 4),
    ):
        forb_j = jnp.asarray(forbid) if use_forbid else None
        samp = bnet_v73_sample_worlds(
            params,
            cfg,
            jax.random.PRNGKey(404 + k_per),
            enc,
            jnp.asarray(row_s),
            jnp.asarray(col_s),
            num_worlds_per_state=k_per,
            b2_wait_logits=b2_logits,
            opp_riichi=jnp.asarray(opp_rii),
            genbutsu_mask=jnp.asarray(gb),
            exhausted_mask=jnp.asarray(ex),
            forbid_4x37=forb_j,
            temperature=temp,
            wait_temperature=wtemp,
        )
        lp = bnet_v73_log_prob(
            params,
            cfg,
            jnp.repeat(enc, k_per, axis=0),
            samp.worlds,
            samp.wait_u,
            jnp.repeat(jnp.asarray(row_s), k_per, axis=0),
            jnp.repeat(jnp.asarray(col_s), k_per, axis=0),
            b2_wait_logits=jnp.repeat(b2_logits, k_per, axis=0),
            opp_riichi=jnp.repeat(jnp.asarray(opp_rii), k_per, axis=0),
            genbutsu_mask=jnp.repeat(jnp.asarray(gb), k_per, axis=0),
            exhausted_mask=jnp.repeat(jnp.asarray(ex), k_per, axis=0),
            forbid_4x37=None if forb_j is None else jnp.repeat(forb_j, k_per, axis=0),
            temperature=temp,
            wait_temperature=wtemp,
        )
        dw = float(np.max(np.abs(np.asarray(samp.log_prob_wait) - np.asarray(lp.log_prob_wait))))
        dt = float(np.max(np.abs(np.asarray(samp.log_prob_tiles) - np.asarray(lp.log_prob_tiles))))
        d_all = float(np.max(np.abs(np.asarray(samp.log_prob) - np.asarray(lp.log_prob))))
        assert dw < 1.0e-4, f"Wait log_prob mismatch {dw}"
        assert dt < 1.0e-4, f"Tiles log_prob mismatch {dt}"
        assert d_all < 1.0e-4, f"Total log_prob mismatch {d_all}"


def test_bnet_v73_safetensors_metadata_and_gate2_helpers() -> None:
    """Verify P1-25 safetensors metadata round-trip, exact shanten DP, and trainer script helpers."""
    cfg = _TINY_BNET_CFG
    params = init_bnet_v73_params(cfg, seed=505)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "bnet_v73.safetensors"
        save_bnet_v73_safetensors(
            path,
            params,
            cfg,
            raw_riichi_tenpai_rate=0.9125,
            b2_wait_ece=0.0142,
            opp_shanten_emd=0.0831,
            bnet_nll_per_tile=0.7420,
            extra_metadata={"step": 1200},
        )
        loaded_p, loaded_cfg, meta = load_bnet_v73_safetensors(path)
        assert loaded_cfg.enc_dim == cfg.enc_dim and loaded_cfg.d_model == cfg.d_model
        assert meta["wire_version"] == "6"
        assert meta["bnet_version"] == "7.3"
        assert meta["raw_riichi_tenpai_rate"] == "0.912500"
        assert meta["b2_wait_ece"] == "0.014200"
        assert meta["opp_shanten_emd"] == "0.083100"
        assert meta["bnet_nll_per_tile"] == "0.742000"
        assert meta["step"] == "1200"
        for k, v in params.items():
            assert np.array_equal(np.asarray(v), np.asarray(loaded_p[k]))

    # Exact Mahjong shanten verification + Gate-2 metrics + trainer CLI smoke.
    mod = _load_train_bnet_module()
    # 123m 456m 789m 23p 55s -> standard tenpai (shanten=0).
    h_tenpai = np.zeros(34, dtype=np.int32)
    for f in (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 22, 22):
        h_tenpai[f] += 1
    assert mod.compute_hand_shanten_34(h_tenpai, 0) == 0

    # 1111m 456m 789m 234p -> 4-copy karaten tanki on 1m is NOT tenpai (shanten=1).
    h_karaten = np.zeros(34, dtype=np.int32)
    for f in (0, 0, 0, 0, 3, 4, 5, 6, 7, 8, 10, 11, 12):
        h_karaten[f] += 1
    assert mod.compute_hand_shanten_34(h_karaten, 0) == 1

    # Chiitoi tenpai: 11m 22m 33m 44p 55p 66s 7s -> shanten=0.
    h_chii = np.zeros(34, dtype=np.int32)
    for f in (0, 0, 1, 1, 2, 2, 12, 12, 13, 13, 23, 23, 24):
        h_chii[f] += 1
    assert mod.compute_hand_shanten_34(h_chii, 0) == 0

    # Kokushi 13-way tenpai -> shanten=0.
    h_koku = np.zeros(34, dtype=np.int32)
    for f in (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33):
        h_koku[f] = 1
    assert mod.compute_hand_shanten_34(h_koku, 0) == 0

    # Open 1-meld tenpai (10 tiles: 123m 456m 23p 55s, meld_count=1) -> shanten=0.
    h_open = np.zeros(34, dtype=np.int32)
    for f in (0, 1, 2, 3, 4, 5, 10, 11, 22, 22):
        h_open[f] += 1
    assert mod.compute_hand_shanten_34(h_open, 1) == 0

    # Wait target sampling + Gate-2 metric dict + CLI parser smoke.
    b2_mask = np.zeros((2, 3, 34), dtype=np.float32)
    b2_mask[0, 0, [9, 12]] = 1.0
    u_samp = np.asarray(sample_wait_targets_from_mask(jax.random.PRNGKey(1), jnp.asarray(b2_mask)))
    assert u_samp[0, 0] in (9, 12) and u_samp[0, 1] == BNET_NOT_TENPAI

    counts, _, _ = _make_synthetic_hidden_batch(2, seed=505)
    g2 = mod.compute_gate2_metrics(
        sampled_worlds_4x37=counts,
        target_counts_4x37=counts,
        wait_probs_3x35=np.full((2, 3, 35), 1.0 / 35.0, dtype=np.float32),
        b2_wait_mask_3x34=b2_mask,
        opp_riichi_3=np.array([[True, False, False], [False, False, False]]),
        nll_per_tile=0.8,
    )
    assert g2["opp_shanten_emd"] == 0.0 and g2["max_row_err"] == 0.0 and g2["max_col_err"] == 0.0

    # Wire public mask extraction smoke.
    tok = np.zeros((2, 39, 128), dtype=np.float32)
    tok[0, 35, 94] = 1.0  # opp 0 in Riichi
    tok[0, 5, 28] = 1.0  # opp 0 genbutsu face 5
    tok[0, 6, 96] = 1.0  # opp 0 passed_this_cycle face 6
    tok[0, 12, 12] = 1.0  # face 12 exhausted
    tok[0, 36, 93] = 0.5  # opp 1 has 2 melds
    rii_m, gb_m, ex_m, mc_m = mod.extract_bnet_public_masks(jnp.asarray(tok, dtype=jnp.bfloat16))
    assert bool(rii_m[0, 0]) and not bool(rii_m[0, 1])
    assert bool(gb_m[0, 0, 5]) and bool(gb_m[0, 0, 6]) and bool(ex_m[0, 12])
    assert int(mc_m[0, 1]) == 2

    ns = mod.build_arg_parser().parse_args(["--actor-ckpt", "a.safetensors", "--out-dir", "/tmp/x"])
    assert ns.batch_size == 2048 and math.isclose(ns.ood_eps, 0.12)
    assert math.isclose(
        mod.cosine_lr_schedule(500, total_steps=1000, warmup_steps=500, peak_lr=6e-4, min_lr=6e-5),
        6e-4,
    )


def test_h3grp2_v2_markov_specs_grouped_split_and_5check_physics_gate() -> None:
    """Verify H3GRP2 v2 Markov spec generator, source_hanchan_id split, hybrid weights & 5-Check Gate."""
    mod = _load_train_h3grp2_module()

    # 1. Auto Markov branch counts at 50k natural -> (+20k W4, +15k W1-3, +15k S4); tiny -> (0,0,0).
    assert mod.resolve_markov_counts(50000, -1, -1, -1) == (20000, 15000, 15000)
    assert mod.resolve_markov_counts(256, -1, -1, -1) == (0, 0, 0)
    assert mod.resolve_markov_counts(256, 12, 8, 10) == (12, 8, 10)

    # 2. Default CLI parser has --loss-mode hybrid, --markov-sample-weight 0.35, --hanchans 50000.
    ns = mod.build_arg_parser().parse_args([])
    assert ns.loss_mode == "hybrid"
    assert math.isclose(ns.markov_sample_weight, 0.35, abs_tol=1.0e-6)
    assert ns.hanchans == 50000
    assert (
        ns.markov_w4_hanchans == -1 and ns.markov_w13_hanchans == -1 and ns.markov_s4_hanchans == -1
    )

    # 3. Synthetic natural dataset + Stage-2 Markov kyoku specs -> exact conservation & sub-30k West.
    n_nat = 40
    rng = np.random.default_rng(721)
    gk_nat = np.full((n_nat,), 7, dtype=np.int32)
    hb_nat = np.zeros((n_nat,), dtype=np.int32)
    ky_nat = np.zeros((n_nat,), dtype=np.int32)
    sc_nat = np.tile(np.array([[28000.0, 26000.0, 24000.0, 22000.0]], dtype=np.float32), (n_nat, 1))
    iw_nat = np.tile(np.array([[0, 1, 2, 3]], dtype=np.int32), (n_nat, 1))
    x_nat = np.asarray(
        encode_h3grp2_features(gk_nat, hb_nat, ky_nat, sc_nat, init_wind=iw_nat), dtype=np.float32
    )
    hid_nat = np.arange(n_nat, dtype=np.int32)
    nat_ds = mod.KyokuDataset(
        x_cur=x_nat,
        x_next=x_nat,
        is_last_kyoku=np.ones((n_nat,), dtype=np.bool_),
        term_perm=rng.integers(0, 24, size=(n_nat,), dtype=np.int32),
        hanchan_id=hid_nat,
        grand_kyoku=gk_nat,
        honba=hb_nat,
        kyotaku=ky_nat,
        scores_pts=sc_nat,
        init_wind=iw_nat,
        n_hanchans=n_nat,
        n_west_hanchans=0,
        n_oorasu_states=n_nat,
        n_low_score_states=0,
        source_hanchan_id=hid_nat.copy(),
        sample_weight=np.ones((n_nat,), dtype=np.float32),
        n_markov_hanchans=0,
    )

    specs = mod.generate_markov_kyoku_specs(nat_ds, n_w4=30, n_w13=24, n_s4=24, seed=721)
    assert specs.round_idx.shape == (78,)
    assert int(np.sum(specs.round_idx == 11)) == 30
    assert int(np.sum((specs.round_idx >= 8) & (specs.round_idx <= 10))) == 24
    assert int(np.sum(specs.round_idx == 7)) == 24
    # Exact 100,000-pt conservation (`sum(scores_100) + 10*kyotaku == 1000`) & sub-30k on West rounds.
    tot_100 = np.sum(specs.scores_100, axis=-1) + 10 * specs.riichi_sticks
    assert np.all(tot_100 == 1000), f"Score conservation violated: {tot_100[:10]}"
    assert np.all(np.min(specs.scores_100, axis=-1) >= 0)
    west_m = specs.round_idx >= 8
    assert np.all(np.max(specs.scores_100[west_m], axis=-1) < 300), "West specs must be <30k"

    # 4. Grouped train/val split by source_hanchan_id prevents parent-child branch leakage.
    mk_hid = np.arange(n_nat, n_nat + 20, dtype=np.int32)
    mk_src = np.arange(0, 20, dtype=np.int32)  # branches derived from natural hanchans 0..19!
    mk_ds = mod.KyokuDataset(
        x_cur=x_nat[:20],
        x_next=x_nat[:20],
        is_last_kyoku=np.ones((20,), dtype=np.bool_),
        term_perm=rng.integers(0, 24, size=(20,), dtype=np.int32),
        hanchan_id=mk_hid,
        grand_kyoku=np.full((20,), 11, dtype=np.int32),
        honba=np.zeros((20,), dtype=np.int32),
        kyotaku=np.zeros((20,), dtype=np.int32),
        scores_pts=sc_nat[:20],
        init_wind=iw_nat[:20],
        n_hanchans=20,
        n_west_hanchans=20,
        n_oorasu_states=20,
        n_low_score_states=0,
        source_hanchan_id=mk_src,
        sample_weight=np.full((20,), 0.35, dtype=np.float32),
        n_markov_hanchans=20,
    )
    comb = mod.KyokuDataset.concat([nat_ds, mk_ds])
    tr_ds, va_ds = mod.split_by_hanchan_id(comb, val_frac=0.20, seed=721)
    assert set(tr_ds.resolved_source_ids().tolist()).isdisjoint(
        set(va_ds.resolved_source_ids().tolist())
    ), "source_hanchan_id leakage detected across train/val split!"

    # 5. Sample-weighted hybrid step runs finite and respects 0.35 Markov weights.
    st0 = init_h3grp2_state(seed=721)
    st1, aux1 = mod._h3grp2_weighted_train_step(
        st0,
        x_cur=jnp.asarray(comb.x_cur[:16]),
        x_next=jnp.asarray(comb.x_next[:16]),
        is_last_kyoku=jnp.array([False] * 8 + [True] * 8, dtype=jnp.bool_),
        term_perm_idx=jnp.asarray(comb.term_perm[:16]),
        row_weight=jnp.array([1.0] * 8 + [0.35] * 8, dtype=jnp.float32),
        mc_mix_nonterm=0.5,
        lr=jnp.float32(1.0e-3),
        weight_decay=1.0e-4,
        ema_decay=0.99,
        grad_clip=1.0,
    )
    assert math.isfinite(float(aux1["loss"])) and float(aux1["nonfinite"]) == 0.0
    assert int(st1.step) == 1

    # 6. 5-Check Physics Gate: passes on physically consistent oracle, catches W4 dealer inversion!
    class _GoodOracle:
        def predict_marginals_batch(
            self,
            scores_pts: np.ndarray,
            grand_kyoku: np.ndarray,
            honba: np.ndarray,
            kyotaku: np.ndarray,
            init_dealers: np.ndarray,
        ) -> np.ndarray:
            del honba, kyotaku, init_dealers
            n = int(scores_pts.shape[0])
            out = np.zeros((n, 4, 4), dtype=np.float32)
            for i in range(n):
                gk = int(grand_kyoku[i])
                sc = scores_pts[i].astype(np.float64)
                if gk == 0:
                    out[i] = np.full((4, 4), 0.25, dtype=np.float32)
                    continue
                # Score + dealer renchan advantage + kamicha exact tie-break!
                dlr = gk % 4
                strength = (sc - 25000.0) / 5000.0
                strength[dlr] += 0.65
                strength += np.array([0.12, 0.04, -0.04, -0.12])
                # Softmax over 24 perms -> exact doubly-stochastic marginals.
                lp = np.zeros((24,), dtype=np.float64)
                for pi, perm in enumerate(K_PERMS_24):
                    lp[pi] = (
                        3.0 * strength[perm[0]]
                        + 1.0 * strength[perm[1]]
                        - 1.0 * strength[perm[2]]
                        - 3.0 * strength[perm[3]]
                    )
                lp -= np.max(lp)
                p24 = np.exp(lp)
                p24 /= np.sum(p24)
                for pi, perm in enumerate(K_PERMS_24):
                    for rk, s_id in enumerate(perm):
                        out[i, s_id, rk] += float(p24[pi])
            return out

    good_gate = mod.run_h3grp2_physics_gate(
        _GoodOracle(), val_ece=0.0008, oracle_max_diff=1.0e-6, cpp_max_diff=2.0e-6, verbose=False
    )
    assert good_gate["passed"], (
        f"Expected 5-Check Physics Gate PASS, got {good_gate['failed_checks']}"
    )
    assert all(good_gate["checks"].values())

    # Inject W4 dealer inversion & high ECE -> Check 2 and Check 4 MUST FAIL!
    class _InvertedW4Oracle(_GoodOracle):
        def predict_marginals_batch(
            self,
            scores_pts: np.ndarray,
            grand_kyoku: np.ndarray,
            honba: np.ndarray,
            kyotaku: np.ndarray,
            init_dealers: np.ndarray,
        ) -> np.ndarray:
            m = super().predict_marginals_batch(
                scores_pts, grand_kyoku, honba, kyotaku, init_dealers
            )
            for i in range(int(scores_pts.shape[0])):
                if int(grand_kyoku[i]) == 11:
                    # Swap seat 3 (W4 dealer) and seat 2 -> reproduces live v1 W4 dealer inversion!
                    tmp = m[i, 3].copy()
                    m[i, 3] = m[i, 2]
                    m[i, 2] = tmp
            return m

    bad_gate = mod.run_h3grp2_physics_gate(
        _InvertedW4Oracle(), val_ece=0.0045, oracle_max_diff=1.0e-6, verbose=False
    )
    assert not bad_gate["passed"]
    assert not bad_gate["checks"]["check2_close24_w4_dealer"]
    assert not bad_gate["checks"]["check4_val_ece"]


def main() -> int:
    tests = [
        test_h3grp2_perms_and_features,
        test_h3grp2_binary_abi_and_safetensors_roundtrip,
        test_h3grp2_doubly_stochastic_and_repricing,
        test_h3grp2_td0_and_terminal_convergence,
        test_h3grp2_v2_markov_specs_grouped_split_and_5check_physics_gate,
        test_bnet_v73_param_count_and_suit_blocks,
        test_bnet_v73_forward_loss_grad_and_riichi_weight,
        test_bnet_v73_exact_conservation_and_hall_forbid,
        test_bnet_v73_hard_riichi_wait_masking,
        test_bnet_v73_sampler_vs_log_prob_exact_parity,
        test_bnet_v73_safetensors_metadata_and_gate2_helpers,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    print(f"ALL {len(tests)}/{len(tests)} PASSED", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
