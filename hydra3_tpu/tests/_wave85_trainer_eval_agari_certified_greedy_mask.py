from __future__ import annotations

try:
    from _wave85_trainer_eval_common import (
        _select_greedy_with_opt_agari_cert,
        _select_v72_greedy_action,
        jnp,
        np,
    )
except ModuleNotFoundError:
    from tests._wave85_trainer_eval_common import (
        _select_greedy_with_opt_agari_cert,
        _select_v72_greedy_action,
        jnp,
        np,
    )


def test_6_agari_certified_greedy_masking() -> None:
    """Verify RC-7 AgariOrder.CERTIFIED greedy masking in both eval_tpu and eval_ext_tpu."""
    B = 7
    tok = np.zeros((B, 39, 128), dtype=np.float32)
    desc = np.zeros((B, 32, 16), dtype=np.int8)
    lcs = np.array([2, 2, 2, 2, 2, 2, 1], dtype=np.int32)
    logits = np.full((B, 32), -5.0, dtype=np.float32)

    # Row 0: Normal win (no CertBottom / CertTop) -> takes Ron (slot 0)
    desc[0, 0, 1] = 9  # KIND_RON
    desc[0, 1, 1] = 0  # KIND_PASS
    logits[0, 0], logits[0, 1] = 4.0, 1.0

    # Row 1: CertBottom Tsumo (col 114=1) -> suppresses Tsumo (slot 0), picks Discard (slot 1)
    desc[1, 0, 1] = 10  # KIND_TSUMO
    desc[1, 1, 1] = 1  # KIND_DISCARD
    tok[1, 38, 114] = 1.0
    logits[1, 0], logits[1, 1] = 8.0, 0.5

    # Row 2: CertBottom non-Riichi non-Haitei Ron (col 116=1) -> suppresses Ron (slot 0), picks Pass (slot 1)
    desc[2, 0, 1] = 9  # KIND_RON
    desc[2, 1, 1] = 0  # KIND_PASS
    tok[2, 38, 116] = 1.0
    logits[2, 0], logits[2, 1] = 8.0, 0.5

    # Row 3: RC-7 guard — Riichi Ron (col 116=1, hero_riichi=1) MUST NOT suppress Ron!
    desc[3, 0, 1] = 9
    desc[3, 1, 1] = 0
    tok[3, 38, 116] = 1.0
    tok[3, 34, 94] = 1.0  # TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RIICHI
    logits[3, 0], logits[3, 1] = 8.0, 0.5

    # Row 4: RC-7 guard — Haitei Ron (col 116=1, is_haitei=1) MUST NOT suppress Ron!
    desc[4, 0, 1] = 9
    desc[4, 1, 1] = 0
    tok[4, 38, 116] = 1.0
    tok[4, 38, 17] = 1.0  # TOK_MATCH_COL_IS_HAITEI
    logits[4, 0], logits[4, 1] = 8.0, 0.5

    # Row 5: CertTop Ron (col 115=1) -> forces Ron (slot 1) even though Pass (slot 0) has higher logit!
    desc[5, 0, 1] = 0
    desc[5, 1, 1] = 9
    tok[5, 38, 115] = 1.0
    logits[5, 0], logits[5, 1] = 6.0, -1.0

    # Row 6: Safety guard — lc=1 with only Tsumo legal & col 114=1 -> MUST stay on legal slot 0!
    desc[6, 0, 1] = 10
    tok[6, 38, 114] = 1.0
    logits[6, 0], logits[6, 1] = 2.0, 10.0

    tok_u16 = jnp.asarray(tok.astype(np.dtype(jnp.bfloat16)).view(np.uint16))
    desc_j = jnp.asarray(desc)
    lcs_j = jnp.asarray(lcs)
    lg_j = jnp.asarray(logits)

    raw_expected = np.array([0, 0, 0, 0, 0, 0, 0], dtype=np.int32)
    cert_expected = np.array([0, 1, 1, 0, 0, 1, 0], dtype=np.int32)

    raw_h2h = np.asarray(
        _select_greedy_with_opt_agari_cert(lg_j, desc_j, lcs_j, tok_u16, apply_cert=False)
    )
    cert_h2h = np.asarray(
        _select_greedy_with_opt_agari_cert(lg_j, desc_j, lcs_j, tok_u16, apply_cert=True)
    )
    raw_ext = np.asarray(
        _select_v72_greedy_action(lg_j, desc_j, lcs_j, tok_u16, apply_agari_certified=False)
    )
    cert_ext = np.asarray(
        _select_v72_greedy_action(lg_j, desc_j, lcs_j, tok_u16, apply_agari_certified=True)
    )

    assert np.array_equal(raw_h2h, raw_expected), f"raw_h2h={raw_h2h} != {raw_expected}"
    assert np.array_equal(raw_ext, raw_expected), f"raw_ext={raw_ext} != {raw_expected}"
    assert np.array_equal(cert_h2h, cert_expected), f"cert_h2h={cert_h2h} != {cert_expected}"
    assert np.array_equal(cert_ext, cert_expected), f"cert_ext={cert_ext} != {cert_expected}"
    print("[PASS] 6. RC-7 AgariOrder.CERTIFIED greedy masking verified in eval_tpu & eval_ext_tpu!")
