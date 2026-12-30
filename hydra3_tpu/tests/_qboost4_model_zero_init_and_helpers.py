from __future__ import annotations

from ._h3_qb4_common import (
    CAND_FEAT_COLS_V73,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    ParamsDict,
    V72ModelConfig,
    _f32,
    forward_model,
    init_model_params,
    jax,
    jnp,
    make_edit_scorer_vmem_ops,
    np,
    payoff_vector,
    reprice_q4_rel_from_rank4,
    time,
)


def _max_abs(a: jax.Array, b: jax.Array) -> float:
    return float(jnp.max(jnp.abs(_f32(a) - _f32(b))))


def _make_privq_cfg(
    width: int,
    *,
    wire_version: int = 6,
    enable_qboost_4seat: bool = True,
    depth: int = 1,
    enable_event_gru: bool = False,
) -> V72ModelConfig:
    assert width % 64 == 0
    return V72ModelConfig(
        preset=f"test_{width}",
        width=width,
        depth=depth,
        heads=width // 64,
        ff_dim=width * 2,
        is_priv_qcritic=True,
        enable_event_gru=enable_event_gru,
        enable_attn_res=True,
        enable_graph_bias=True,
        enable_dist_q_rank4=True,
        enable_qboost_4seat=enable_qboost_4seat,
        wire_version=wire_version,
    )


def _pack_enc_3g_sb(enc: jax.Array, *, align_sb: int = 2) -> jax.Array:
    """Pack `[B, 39, W]` into 3-game backbone superblocks `[n_sb, 128, W]`."""
    B, S, W = enc.shape
    assert S == SEQ_LEN
    n_sb_raw = (B + 2) // 3
    n_sb = ((n_sb_raw + align_sb - 1) // align_sb) * align_sb
    b_pad = n_sb * 3
    enc_p = (
        jnp.pad(enc, ((0, b_pad - B), (0, 0), (0, 0)), constant_values=jnp.asarray(0.0, enc.dtype))
        if b_pad > B
        else enc
    )
    sb = enc_p.reshape(n_sb, 3 * SEQ_LEN, W)
    return jnp.pad(
        sb, ((0, 0), (0, 128 - 3 * SEQ_LEN), (0, 0)), constant_values=jnp.asarray(0.0, enc.dtype)
    )


def _make_rich_candidates(
    rng: np.random.Generator,
    B: int,
    lcs_np: np.ndarray,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Build realistic Mahjong candidate descriptors covering Chi-L/M/R, Pon, Kan, Riichi, Discard, Pass."""
    desc_bk_np = np.full((B, 32, 16), -1, dtype=np.int8)
    cf_bk_np = np.zeros((B, 32, CAND_FEAT_COLS_V73), dtype=np.float32)
    desc_rows: list[np.ndarray] = []
    gid_rows: list[int] = []
    offs_np = np.zeros((B,), dtype=np.int32)

    cursor = 0
    for b in range(B):
        lc = int(lcs_np[b])
        offs_np[b] = cursor
        for k in range(lc):
            row = np.full((16,), -1, dtype=np.int8)
            row[0] = np.int8(k)
            mode = (b + k) % 7
            if mode == 0:
                # Discard with red flag
                tile = int(rng.integers(0, 34))
                row[1] = 1
                row[2] = -1
                row[3] = np.int8(tile)
                row[4] = np.int8(int(rng.integers(0, 2)))
                row[5] = np.int8(int(rng.integers(0, 2)))
                row[7] = np.int8(tile)
                row[11] = row[4]
            elif mode == 1:
                # Chi-L (pri=r, rem={r+1, r+2})
                suit = int(rng.integers(0, 3))
                pri = suit * 9 + int(rng.integers(0, 7))
                row[1] = 4
                row[2] = 3
                row[3] = np.int8(pri)
                row[7] = np.int8(pri + 1)
                row[8] = np.int8(pri + 2)
                row[11] = np.int8(int(rng.integers(0, 2)))
                row[12] = np.int8(0)
            elif mode == 2:
                # Chi-M (pri=r, rem={r-1, r+1})
                suit = int(rng.integers(0, 3))
                pri = suit * 9 + int(rng.integers(1, 8))
                row[1] = 4
                row[2] = 3
                row[3] = np.int8(pri)
                row[7] = np.int8(pri - 1)
                row[8] = np.int8(pri + 1)
                row[11] = 0
                row[12] = np.int8(int(rng.integers(0, 2)))
            elif mode == 3:
                # Chi-R (pri=r, rem={r-2, r-1})
                suit = int(rng.integers(0, 3))
                pri = suit * 9 + int(rng.integers(2, 9))
                row[1] = 4
                row[2] = 3
                row[3] = np.int8(pri)
                row[7] = np.int8(pri - 2)
                row[8] = np.int8(pri - 1)
            elif mode == 4:
                # Pon (2 duplicate removals)
                tile = int(rng.integers(0, 34))
                row[1] = 5
                row[2] = np.int8(int(rng.integers(1, 4)))
                row[3] = np.int8(tile)
                row[7] = np.int8(tile)
                row[8] = np.int8(tile)
                row[11] = np.int8(int(rng.integers(0, 2)))
            elif mode == 5:
                # Ankan (4 duplicate removals)
                tile = int(rng.integers(0, 34))
                row[1] = 7
                row[2] = 0
                row[3] = np.int8(tile)
                row[7:11] = np.int8(tile)
                row[15] = 1
            else:
                # Pass / Tsumo (null pri, null src)
                row[1] = np.int8(0 if (k % 2 == 0) else 9)
                row[6] = np.int8(int(rng.integers(0, 2)))

            desc_bk_np[b, k] = row
            cf_bk_np[b, k] = rng.normal(0.0, 0.4, (CAND_FEAT_COLS_V73,)).astype(np.float32)
            desc_rows.append(row)
            gid_rows.append(b)
            cursor += 1

    # Add non-zero garbage in illegal slots to prove strict zero-masking on k >= legal_counts[b]
    for b in range(B):
        lc = int(lcs_np[b])
        if lc < 32:
            desc_bk_np[b, lc:, 1] = 1
            desc_bk_np[b, lc:, 3] = 5
            cf_bk_np[b, lc:] = 2.5

    if not desc_rows:
        desc_i8_np = np.zeros((1, 16), dtype=np.int8)
        gid_np = np.array([B], dtype=np.int32)
    else:
        desc_i8_np = np.stack(desc_rows, axis=0)
        gid_np = np.asarray(gid_rows, dtype=np.int32)

    return (
        jnp.asarray(desc_bk_np, dtype=jnp.int8),
        jnp.asarray(lcs_np, dtype=jnp.int32),
        jnp.asarray(cf_bk_np, dtype=jnp.bfloat16),
        jnp.asarray(desc_i8_np, dtype=jnp.int8),
        jnp.asarray(gid_np, dtype=jnp.int32),
        jnp.asarray(offs_np, dtype=jnp.int32),
    )


def _make_scorer_params_nonzero(
    width: int,
    *,
    wire_version: int,
    enable_qboost_4seat: bool,
    seed: int,
) -> ParamsDict:
    """Create non-zero random PrivQ scorer parameters matching exact safetensors_io shapes."""
    rng = np.random.default_rng(seed)

    def _rn(shape: tuple[int, ...], scale: float = 0.09) -> jax.Array:
        return jnp.asarray(rng.normal(0.0, scale, shape).astype(np.float32))

    p: ParamsDict = {
        "scorer.w_tile_prim": _rn((width, width)),
        "scorer.w_tile_edit": _rn((width, width)),
        "scorer.w_seat": _rn((width, width)),
        "scorer.w_glob": _rn((width, width)),
        "scorer.w_mid": _rn((width, width)),
        "scorer.b_mid": _rn((width,), 0.12),
        "scorer.b": _rn((width,), 0.12),
        "scorer.null_prim": _rn((width,), 0.12),
        "scorer.null_seat": _rn((width,), 0.12),
        "scorer.kind_emb": _rn((13, width), 0.12),
        "scorer.scal_emb": _rn((14, width), 0.12),
        "scorer.edit_cnt_emb": _rn((4, width), 0.12),
        "scorer.edit_red_emb": _rn((width,), 0.12),
        "scorer.w_out": _rn((width,), 0.12),
        "scorer.b_out": _rn((1,), 0.08),
        "scorer.w_q_rank4": _rn((4, width), 0.15),
        "scorer.b_q_rank4": _rn((4,), 0.12),
    }
    if wire_version >= 7:
        p["scorer.w_hero_seat"] = _rn((width, width), 0.09)
        p["scorer.chi_geom_emb"] = _rn((3, width), 0.15)
        p["scorer.w_cand_feat"] = _rn((width, CAND_FEAT_COLS_V73), 0.15)
    if enable_qboost_4seat:
        p["scorer.w_q_rank4_opp"] = _rn((12, width), 0.15)
        p["scorer.b_q_rank4_opp"] = _rn((12,), 0.12)
    return p


def test_zero_init_invariant() -> None:
    """Zero-init w_q_rank4_opp/b_q_rank4_opp -> q_opp==0, uniform softmax, action-invariant q4_rel[...,1:4], E[Q-V]==0."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(20260401)
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)  # [1.0, 0.6, 0.0, -1.2]
    expected_unif_u = float(jnp.mean(u4))  # 0.25 * (1.0 + 0.6 + 0.0 - 1.2) = 0.1
    B = 6
    lcs_np = np.array([0, 1, 2, 4, 8, 16], dtype=np.int32)
    desc_bk, lcs, cf_bk, _, _, _ = _make_rich_candidates(rng, B, lcs_np)
    vmem_ops = make_edit_scorer_vmem_ops(interpret=True)

    for wver in (6, 7):
        cfg_on = _make_privq_cfg(128, wire_version=wver, enable_qboost_4seat=True)
        cfg_off = _make_privq_cfg(128, wire_version=wver, enable_qboost_4seat=False)
        params_on = init_model_params(cfg_on, seed=42 + wver, zero_init_v73=False)

        assert "scorer.w_q_rank4_opp" in params_on and "scorer.b_q_rank4_opp" in params_on
        assert float(jnp.max(jnp.abs(params_on["scorer.w_q_rank4_opp"]))) == 0.0
        assert float(jnp.max(jnp.abs(params_on["scorer.b_q_rank4_opp"]))) == 0.0

        # Give hero head non-zero weights so q_rank4_logits varies across actions while opp stays 0
        params_on["scorer.w_q_rank4"] = jnp.asarray(
            rng.normal(0.0, 0.15, (4, cfg_on.width)).astype(np.float32)
        )
        params_on["scorer.b_q_rank4"] = jnp.asarray([0.2, -0.1, 0.05, -0.15], dtype=jnp.float32)
        params_off = {
            k: v
            for k, v in params_on.items()
            if k not in ("scorer.w_q_rank4_opp", "scorer.b_q_rank4_opp")
        }

        tok_pub = jnp.asarray(
            rng.normal(0.0, 0.4, (B, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32),
            dtype=jnp.bfloat16,
        )
        tok_priv = jnp.asarray(
            rng.normal(0.0, 0.4, (B, SEQ_LEN, PRIV_EXTRA_COLS)).astype(np.float32),
            dtype=jnp.bfloat16,
        )
        tok_ext = (
            jnp.asarray(
                rng.normal(0.0, 0.4, (B, SEQ_LEN, TOK_EXT_COLS_V73)).astype(np.float32),
                dtype=jnp.bfloat16,
            )
            if wver >= 7
            else None
        )
        cf_in = cf_bk if wver >= 7 else None

        for backend_name, kops in (("xla", {}), ("pallas_vmem", vmem_ops)):
            out_on = forward_model(
                params_on,
                cfg_on,
                tok_pub,
                tokens_priv_extra_bf16=tok_priv,
                tokens_ext_bf16=tok_ext,
                desc_bk=desc_bk,
                cand_feat_bf16=cf_in,
                legal_counts=lcs,
                return_dense_bk=True,
                u4=u4,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=kops,
            )
            out_off = forward_model(
                params_off,
                cfg_off,
                tok_pub,
                tokens_priv_extra_bf16=tok_priv,
                tokens_ext_bf16=tok_ext,
                desc_bk=desc_bk,
                cand_feat_bf16=cf_in,
                legal_counts=lcs,
                return_dense_bk=True,
                u4=u4,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=kops,
            )
            assert out_off.q_opp_rank4_logits is None
            assert out_on.action_logits is not None and out_off.action_logits is not None
            assert out_on.q_rank4_logits is not None and out_off.q_rank4_logits is not None
            assert out_on.q_opp_rank4_logits is not None
            assert out_on.q_opp_rank4_logits.shape == (B, 32, 3, 4)
            assert out_on.q_opp_rank4_logits.dtype == jnp.float32

            # Zero-init opp logits must be identically 0.0
            assert float(jnp.max(jnp.abs(out_on.q_opp_rank4_logits))) == 0.0, (
                f"wver={wver} {backend_name}: non-zero zero-init q_opp_rank4_logits"
            )
            # Softmax of 0.0 must be exact uniform [0.25, 0.25, 0.25, 0.25]
            opp_probs = jax.nn.softmax(out_on.q_opp_rank4_logits, axis=-1)
            assert float(jnp.max(jnp.abs(opp_probs - 0.25))) < 1.0e-7

            # Repriced q4_rel[..., 1:4] must be strictly action-invariant -> E[Q - V_exp] == 0.0
            slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
            valid_bk = slot_k < lcs[:, None]
            q4_rel = reprice_q4_rel_from_rank4(
                out_on.q_rank4_logits,
                out_on.q_opp_rank4_logits,
                u4,
                valid_mask=valid_bk,
            )
            assert q4_rel.shape == (B, 32, 4)

            # 1) Exact dyadic uniform policy over legal actions (power-of-two lc in {1, 2, 4, 8, 16})
            pi_unif = jnp.where(
                valid_bk,
                1.0 / jnp.maximum(lcs.astype(jnp.float32)[:, None], 1.0),
                0.0,
            )
            v_exp_unif = jnp.sum(pi_unif[..., None] * q4_rel, axis=1)  # [B, 4]
            q_minus_v_unif = jnp.where(
                valid_bk[..., None], q4_rel - v_exp_unif[:, None, :], 0.0
            )  # [B, 32, 4]
            e_q_minus_v_unif = jnp.sum(pi_unif[..., None] * q_minus_v_unif, axis=1)  # [B, 4]
            assert float(jnp.max(jnp.abs(q_minus_v_unif[:, :, 1:4]))) < 1.0e-7
            assert float(jnp.max(jnp.abs(e_q_minus_v_unif[:, 1:4]))) < 1.0e-7

            # 2) Arbitrary non-uniform behavior policy over legal actions
            raw_pol = jnp.asarray(rng.normal(0.0, 1.5, (B, 32)).astype(np.float32))
            pi_rand = jnp.where(
                valid_bk,
                jax.nn.softmax(jnp.where(valid_bk, raw_pol, -1.0e30), axis=-1),
                0.0,
            )
            v_exp_rand = jnp.sum(pi_rand[..., None] * q4_rel, axis=1)
            q_minus_v_rand = jnp.where(valid_bk[..., None], q4_rel - v_exp_rand[:, None, :], 0.0)
            e_q_minus_v_rand = jnp.sum(pi_rand[..., None] * q_minus_v_rand, axis=1)
            assert float(jnp.max(jnp.abs(q_minus_v_rand[:, :, 1:4]))) < 1.0e-6
            assert float(jnp.max(jnp.abs(e_q_minus_v_rand[:, 1:4]))) < 1.0e-6

            for b in range(B):
                lc_b = int(lcs_np[b])
                if lc_b > 0:
                    opp_vals = q4_rel[b, :lc_b, 1:4]
                    assert float(jnp.max(jnp.abs(opp_vals - opp_vals[0:1, :]))) == 0.0
                    assert float(jnp.max(jnp.abs(opp_vals - expected_unif_u))) < 1.0e-6
                if lc_b < 32:
                    assert float(jnp.max(jnp.abs(q4_rel[b, lc_b:, :]))) == 0.0

            # Hero action_logits and q_rank4_logits remain unchanged vs enable_qboost_4seat=False
            tol_inv = 0.0 if backend_name == "xla" else 1.0e-5
            assert _max_abs(out_on.action_logits, out_off.action_logits) <= tol_inv
            assert _max_abs(out_on.q_rank4_logits, out_off.q_rank4_logits) <= tol_inv

    print(
        f"[PASS] 1. Zero-init 4-seat QBoost invariant (v6 & v7.3, XLA & Pallas) [{time.perf_counter() - t0:.2f}s]"
    )
