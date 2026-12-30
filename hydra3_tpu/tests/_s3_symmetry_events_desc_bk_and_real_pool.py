from __future__ import annotations

from ._h3_s3_common import (
    _TABLES_DIR,
    CAND_FEAT_COLS_V73,
    GREEN_COL_IDX,
    MAX_EVENTS_V72,
    MAX_EVENTS_V73,
    MELD_KIND_COLS,
    MELD_SUIT_COLS,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    S3_GREEN_MASK_34,
    S3_NUM_PERMS,
    S3_PERMS,
    S3_TOKEN39_GATHER,
    SEQ_LEN,
    SUIT_DISC_COL_START,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V73,
    Any,
    _decode_chi_geom_onehot,
    compose_perm_id,
    invert_perm_id,
    jax,
    jnp,
    np,
    permute_b1_cd1,
    permute_b2_mask_u32,
    permute_desc_bk,
    permute_events_u32,
    permute_priv_extra,
    permute_privq_batch,
    permute_tok_ext,
    permute_tok_pub,
    unpack_b2_bits,
)
from ._s3_symmetry_tables_tok_pub_and_ext import (
    _bf16_u16_to_f32,
    _bit_equal,
    _build_synthetic_tok_pub,
    _import_mahcu_tpu_ext,
    _pack_pub_event,
    _popcount_u32,
    _tile37_to_face_np,
)


def test_synthetic_events_u32_and_desc_bk() -> None:
    """Verify events_u32 (T=72, 96) and desc_bk (all dtypes + sentinels + zero-pad)."""
    rng = np.random.default_rng(202603)
    B = 4
    perms_np = np.asarray(S3_PERMS, dtype=np.int32)

    # 1. events_u32 for both T=72 (v6) and T=96 (v7).
    for t_ev in (MAX_EVENTS_V72, MAX_EVENTS_V73):
        ev_np = np.zeros((B, t_ev), dtype=np.uint32)
        # Slot 0: pad word 0x00000000 (must stay 0x00000000!)
        ev_np[:, 0] = np.uint32(0)
        # Slot 1: DiscTed of 1m (tile37=0, meld_lo=0) -> meld_lo must stay 0!
        ev_np[:, 1] = _pack_pub_event(rel_seat=1, kind=1, tile37=0, post_riichi=1, turn_bucket=3)
        # Slot 2: DiscTsumo of red 0p (tile37=35, meld_lo=0)
        ev_np[:, 2] = _pack_pub_event(rel_seat=2, kind=2, tile37=35, post_riichi=0, turn_bucket=5)
        # Slot 3: Chi on 1m-2m-3m called on 1m (tile37=0, meld_lo=0!)
        ev_np[:, 3] = _pack_pub_event(rel_seat=3, kind=3, tile37=0, meld_lo=0, turn_bucket=2)
        # Slot 4: Chi on 4p-0p-6p called on red 0p (tile37=35 -> face 13, meld_lo=12)
        ev_np[:, 4] = _pack_pub_event(rel_seat=0, kind=3, tile37=35, meld_lo=12, turn_bucket=4)
        # Slot 5: Chi on 7s-8s-9s called on 9s (tile37=26, meld_lo=24)
        ev_np[:, 5] = _pack_pub_event(rel_seat=1, kind=3, tile37=26, meld_lo=24, turn_bucket=6)
        # Slot 6: Pon of red 0s (tile37=36, meld_lo=22)
        ev_np[:, 6] = _pack_pub_event(rel_seat=2, kind=4, tile37=36, meld_lo=22, turn_bucket=3)
        # Slot 7: Daiminkan of 1m (tile37=0, meld_lo=0)
        ev_np[:, 7] = _pack_pub_event(rel_seat=3, kind=5, tile37=0, meld_lo=0, turn_bucket=7)
        # Slot 8: Kakan of Hatsu (tile37=32, meld_lo=32) — honor stays fixed!
        ev_np[:, 8] = _pack_pub_event(rel_seat=0, kind=6, tile37=32, meld_lo=32, turn_bucket=4)
        # Slot 9: Ankan of red 0m (tile37=34, meld_lo=4)
        ev_np[:, 9] = _pack_pub_event(rel_seat=1, kind=7, tile37=34, meld_lo=4, turn_bucket=5)
        # Slot 10: Riichi decl on 5s (tile37=22, meld_lo=0)
        ev_np[:, 10] = _pack_pub_event(rel_seat=2, kind=8, tile37=22, meld_lo=0, post_riichi=1)
        # Slot 11: DoraReveal of East (tile37=27, meld_lo=0)
        ev_np[:, 11] = _pack_pub_event(rel_seat=0, kind=9, tile37=27, meld_lo=0)
        # Slot 12: Sentinel tile37=37 on DiscTed -> stays 37
        ev_np[:, 12] = _pack_pub_event(rel_seat=1, kind=1, tile37=37, meld_lo=0, reserved=0x155)
        # Random extra events in slots 13..30
        for b in range(B):
            for t in range(13, 31):
                kd = int(rng.integers(1, 10))
                t37 = int(rng.integers(0, 37))
                mlo = 0
                if kd == 3:
                    suit = int(rng.integers(0, 3))
                    lo_r = int(rng.integers(0, 7))
                    mlo = suit * 9 + lo_r
                    t37 = mlo + int(rng.integers(0, 3))
                elif kd in (4, 5, 6, 7):
                    mlo = int(_tile37_to_face_np(np.asarray(t37)))
                ev_np[b, t] = _pack_pub_event(
                    rel_seat=int(rng.integers(0, 4)),
                    kind=kd,
                    tile37=t37,
                    post_riichi=int(rng.integers(0, 2)),
                    turn_bucket=int(rng.integers(0, 8)),
                    meld_lo=mlo,
                )

        ev = jnp.asarray(ev_np, dtype=jnp.uint32)
        assert _bit_equal(permute_events_u32(ev, 0), ev)

        for p in range(S3_NUM_PERMS):
            inv_p = int(invert_perm_id(p))
            y = permute_events_u32(ev, p)
            assert _bit_equal(permute_events_u32(y, inv_p), ev)
            yn = np.asarray(y, dtype=np.uint32)
            # Padding zeros remain exactly 0.
            assert np.all(yn[:, 0] == 0)
            assert np.all(yn[:, 31:] == 0)
            # Non-meld events keep meld_lo == 0.
            for slot in (1, 2, 10, 11, 12):
                assert np.all(((yn[:, slot] >> np.uint32(16)) & np.uint32(0x3F)) == 0)
            # Reserved bits and non-tile fields untouched everywhere.
            keep_mask = np.uint32(0xFFC0F03F)
            assert np.array_equal(yn & keep_mask, ev_np & keep_mask)
            # Chi geometry `face(tile37) - meld_lo` strictly preserved on all Chi events.
            for slot in (3, 4, 5):
                t_in = ((ev_np[:, slot] >> np.uint32(6)) & np.uint32(0x3F)).astype(np.int32)
                m_in = ((ev_np[:, slot] >> np.uint32(16)) & np.uint32(0x3F)).astype(np.int32)
                t_out = ((yn[:, slot] >> np.uint32(6)) & np.uint32(0x3F)).astype(np.int32)
                m_out = ((yn[:, slot] >> np.uint32(16)) & np.uint32(0x3F)).astype(np.int32)
                assert np.array_equal(
                    _tile37_to_face_np(t_out) - m_out, _tile37_to_face_np(t_in) - m_in
                )
            # Honor Kakan (slot 8) and Honor DoraReveal (slot 11) and sentinel 37 (slot 12) untouched.
            assert np.array_equal(yn[:, 8], ev_np[:, 8])
            assert np.array_equal(yn[:, 11], ev_np[:, 11])
            assert np.array_equal(yn[:, 12], ev_np[:, 12])

        for p1 in range(S3_NUM_PERMS):
            y1 = permute_events_u32(ev, p1)
            for p2 in range(S3_NUM_PERMS):
                q = int(compose_perm_id(p2, p1))
                assert _bit_equal(permute_events_u32(y1, p2), permute_events_u32(ev, q))

    # 2. desc_bk [B, 32, 16] across signed (int8, int16, int32) and unsigned (uint8) dtypes.
    desc_i32 = np.zeros((B, 32, 16), dtype=np.int32)
    for b in range(B):
        # Slot 0: Discard 1m (action=0, kind=1, src=4, pri=0, rem=[0, -1, -1, -1])
        desc_i32[b, 0] = [0, 1, 4, 0, 0, 0, 0, 0, -1, -1, -1, 0, 0, 0, 0, 0]
        # Slot 1: Discard red 0p (action=35, kind=1, src=4, pri=13, pri_red=1, rem=[13, -1, -1, -1])
        desc_i32[b, 1] = [35, 1, 4, 13, 1, 0, 0, 13, -1, -1, -1, 1, 0, 0, 0, 0]
        # Slot 2: Discard Honor Chun (action=33, kind=1, src=4, pri=33, rem=[33, -1, -1, -1])
        desc_i32[b, 2] = [33, 1, 4, 33, 0, 0, 0, 33, -1, -1, -1, 0, 0, 0, 0, 0]
        # Slot 3: Chi-L on 4m with 5m,6m (action=78, kind=4, src=3, pri=3, rem=[4, 5, -1, -1])
        desc_i32[b, 3] = [78, 4, 3, 3, 0, 0, 0, 4, 5, -1, -1, 0, 0, 0, 0, 1]
        # Slot 4: Chi-M on 5p with 4p,6p (action=80, kind=4, src=3, pri=13, rem=[12, 14, -1, -1])
        desc_i32[b, 4] = [80, 4, 3, 13, 0, 0, 0, 12, 14, -1, -1, 0, 0, 0, 0, 1]
        # Slot 5: Chi-R on 9s with 7s,8s (action=82, kind=4, src=3, pri=26, rem=[24, 25, -1, -1])
        desc_i32[b, 5] = [82, 4, 3, 26, 0, 0, 0, 24, 25, -1, -1, 0, 0, 0, 0, 1]
        # Slot 6: Ankan on 2s (action=37+19=56, kind=7, src=4, pri=-1, rem=[19, 19, 19, 19])
        desc_i32[b, 6] = [56, 7, 4, -1, 0, 0, 0, 19, 19, 19, 19, 0, 0, 0, 0, 0]
        # Slot 7: Fused Riichi discard red 0s (action=87+36=123, kind=3, pri=22, rem=[22,-1,-1,-1])
        desc_i32[b, 7] = [123, 3, 4, 22, 1, 0, 1, 22, -1, -1, -1, 1, 0, 0, 0, 0]
        # Slot 8: Pass (action=84, kind=0, src=4, pri=-1, rem=[-1,-1,-1,-1])
        desc_i32[b, 8] = [84, 0, 4, -1, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0]
        # Slot 9: Synthetic sentinel face=34 in pri/rem (must stay 34!)
        desc_i32[b, 9] = [86, 12, 4, 34, 0, 0, 0, 34, -1, -1, -1, 0, 0, 0, 0, 0]
        # Slots 10..31: exact zero-padded slots (all 16 bytes == 0, matching MahCuTpuPool!)

    for dt in (jnp.int8, jnp.int16, jnp.int32):
        desc = jnp.asarray(desc_i32, dtype=dt)
        chi_ref = np.asarray(_decode_chi_geom_onehot(desc.astype(jnp.int32)))
        for remap_act in (True, False):
            assert _bit_equal(permute_desc_bk(desc, 0, remap_action_id=remap_act), desc)
            for p in range(S3_NUM_PERMS):
                inv_p = int(invert_perm_id(p))
                y = permute_desc_bk(desc, p, remap_action_id=remap_act)
                assert y.dtype == dt
                assert _bit_equal(permute_desc_bk(y, inv_p, remap_action_id=remap_act), desc)
                yn = np.asarray(y, dtype=np.int32)
                # Zero-padded slots 10..31 stay strictly all zeros.
                assert np.all(yn[:, 10:, :] == 0)
                # Honor slot 2, Pass slot 8, sentinel-34 slot 9 remain unchanged.
                assert np.array_equal(yn[:, 2], desc_i32[:, 2])
                assert np.array_equal(yn[:, 8], desc_i32[:, 8])
                assert np.array_equal(yn[:, 9], desc_i32[:, 9])
                # Chi geometry one-hot is 100% invariant under S_3!
                assert np.array_equal(
                    np.asarray(_decode_chi_geom_onehot(y.astype(jnp.int32))), chi_ref
                )
                # Check action_id remapping vs preservation.
                if remap_act:
                    assert int(yn[0, 0, 0]) == int(perms_np[p, 0]) * 9
                    assert int(yn[0, 1, 0]) == 34 + int(perms_np[p, 1])
                    assert int(yn[0, 6, 0]) == 37 + int(perms_np[p, 2]) * 9 + 1
                    assert int(yn[0, 7, 0]) == 121 + int(perms_np[p, 2])
                else:
                    assert np.array_equal(yn[:, :, 0], desc_i32[:, :, 0])
            for p1 in range(S3_NUM_PERMS):
                y1 = permute_desc_bk(desc, p1, remap_action_id=remap_act)
                for p2 in range(S3_NUM_PERMS):
                    q = int(compose_perm_id(p2, p1))
                    assert _bit_equal(
                        permute_desc_bk(y1, p2, remap_action_id=remap_act),
                        permute_desc_bk(desc, q, remap_action_id=remap_act),
                    )

    # Unsigned uint8 sentinel=255 check (plus 2D chosen_desc [B, 16]).
    desc_u8_np = np.where(desc_i32 < 0, 255, desc_i32).astype(np.uint8)
    desc_u8 = jnp.asarray(desc_u8_np, dtype=jnp.uint8)
    chosen_u8 = desc_u8[:, 3, :]  # [B, 16]
    for p in range(S3_NUM_PERMS):
        inv_p = int(invert_perm_id(p))
        y_u8 = permute_desc_bk(desc_u8, p)
        assert y_u8.dtype == jnp.uint8
        assert _bit_equal(permute_desc_bk(y_u8, inv_p), desc_u8)
        assert np.all(np.asarray(y_u8)[:, 8, 3] == 255)
        assert np.all(np.asarray(y_u8)[:, 8, 7:11] == 255)
        y_ch = permute_desc_bk(chosen_u8, p)
        assert y_ch.shape == (B, 16) and y_ch.dtype == jnp.uint8
        assert _bit_equal(permute_desc_bk(y_ch, inv_p), chosen_u8)


def test_jit_batched_per_sample_and_privq_batch() -> None:
    """Verify @jax.jit, ambiguous batch sizes B in {3, 4, 32, 39}, and permute_privq_batch."""
    rng = np.random.default_rng(202604)

    @jax.jit
    def _jit_batch_perm(batch: dict[str, Any], perm_ids: jax.Array) -> dict[str, Any]:
        return permute_privq_batch(batch, perm_ids)

    # Test ambiguous batch sizes colliding with 3 opps, 4 b1 rows, 32 cands, and 39 tokens!
    for B in (3, 4, 32, 39):
        perm_ids = jnp.asarray(np.arange(B, dtype=np.int32) % S3_NUM_PERMS, dtype=jnp.int32)
        inv_ids = invert_perm_id(perm_ids)

        tok_pub = jnp.asarray(
            _build_synthetic_tok_pub(rng, B, PUBLIC_WIRE_WIDTH), dtype=jnp.bfloat16
        )
        tok_ext = jnp.asarray(
            rng.normal(0.0, 1.0, size=(B, SEQ_LEN, TOK_EXT_COLS_V73)), dtype=jnp.bfloat16
        )
        priv_ex = jnp.asarray(
            rng.normal(0.0, 1.0, size=(B, SEQ_LEN, PRIV_EXTRA_COLS)), dtype=jnp.bfloat16
        )
        cand_feat = jnp.asarray(
            rng.normal(0.0, 1.0, size=(B, 32, CAND_FEAT_COLS_V73)), dtype=jnp.bfloat16
        )
        events = jnp.zeros((B, MAX_EVENTS_V73), dtype=jnp.uint32)
        events = events.at[:, 0].set(_pack_pub_event(1, 3, 13, meld_lo=12))
        events = events.at[:, 1].set(_pack_pub_event(2, 1, 34, meld_lo=0))
        desc_bk = jnp.zeros((B, 32, 16), dtype=jnp.int8)
        desc_bk = desc_bk.at[:, 0, :].set(
            jnp.asarray([78, 4, 3, 3, 0, 0, 0, 4, 5, -1, -1, 0, 0, 0, 0, 1], dtype=jnp.int8)
        )
        chosen_desc = desc_bk[:, 0, :]
        b1 = jnp.asarray(rng.integers(0, 4, size=(B, 4, 37), dtype=np.uint8), dtype=jnp.uint8)
        b2_w = jnp.asarray(
            rng.integers(0, 1 << 27, size=(B, 3, 2), dtype=np.uint32), dtype=jnp.uint32
        )
        b2_d = jnp.asarray(
            rng.integers(0, 1 << 27, size=(B, 3, 2), dtype=np.uint32), dtype=jnp.uint32
        )
        returns = jnp.asarray(rng.normal(0.0, 1.0, size=(B,)), dtype=jnp.float32)

        batch: dict[str, Any] = {
            "tok_pub_bf16": tok_pub,
            "tok_ext_bf16": tok_ext,
            "priv_extra_bf16": priv_ex,
            "events_u32": events,
            "desc_bk": desc_bk,
            "chosen_desc_i8": chosen_desc,
            "b1_cd1_u8": b1,
            "b2_wait_u32": b2_w,
            "b2_danger_u32": b2_d,
            "cand_feat_bf16": cand_feat,
            "returns": returns,
            "optional_none": None,
        }
        perm_b = _jit_batch_perm(batch, perm_ids)
        rt_b = _jit_batch_perm(perm_b, inv_ids)

        # Exact round-trip on every tensor & untouched passthrough on invariant fields.
        for k, v in batch.items():
            if v is None:
                assert perm_b[k] is None and rt_b[k] is None
            else:
                assert _bit_equal(rt_b[k], v), f"B={B} key={k} round-trip failed"
        assert _bit_equal(perm_b["cand_feat_bf16"], cand_feat)
        assert _bit_equal(perm_b["returns"], returns)

        # Per-sample slice matches scalar permute_* bit-for-bit (catches any B==3/4/32/39 bug!).
        for b in (0, 1, B - 1):
            pb = int(perm_ids[b])
            assert _bit_equal(perm_b["tok_pub_bf16"][b], permute_tok_pub(tok_pub[b], pb))
            assert _bit_equal(perm_b["tok_ext_bf16"][b], permute_tok_ext(tok_ext[b], pb))
            assert _bit_equal(perm_b["priv_extra_bf16"][b], permute_priv_extra(priv_ex[b], pb))
            assert _bit_equal(perm_b["events_u32"][b], permute_events_u32(events[b], pb))
            assert _bit_equal(perm_b["desc_bk"][b], permute_desc_bk(desc_bk[b], pb))
            assert _bit_equal(perm_b["chosen_desc_i8"][b], permute_desc_bk(chosen_desc[b], pb))
            assert _bit_equal(perm_b["b1_cd1_u8"][b], permute_b1_cd1(b1[b], pb))
            assert _bit_equal(perm_b["b2_wait_u32"][b], permute_b2_mask_u32(b2_w[b], pb))
            assert _bit_equal(perm_b["b2_danger_u32"][b], permute_b2_mask_u32(b2_d[b], pb))

    # Verify scalar perm_id works directly on permute_privq_batch too.
    scalar_p = permute_privq_batch(batch, 3)
    scalar_rt = permute_privq_batch(scalar_p, int(invert_perm_id(3)))
    for k, v in batch.items():
        if v is not None:
            assert _bit_equal(scalar_rt[k], v), f"scalar permute_privq_batch key={k} failed"


def test_real_mahcu_tpu_pool_wire_v7() -> None:
    """Verify exact round-trip & conservation laws on real wire_version=7 MahCuTpuPool batches."""
    mext = _import_mahcu_tpu_ext()
    B = 16
    pool = mext.MahCuTpuPool(
        _TABLES_DIR,
        batch_per_cohort=B,
        num_cohorts=1,
        num_threads=2,
        seed=7321,
        privq_factorization_a=True,
        wire_version=WIRE_VERSION_V73,
    )
    pool.reset_cohort(0, True, True)
    rng = np.random.default_rng(7321)

    # Step 64 ticks, preferring call actions (kind in 4..6) when legal so real melds, rivers,
    # events, tok_ext, priv_extra, desc_bk, b1_cd1_u8, and b2 masks are richly populated.
    for _ in range(64):
        v_step = pool.views(0)
        lcs = np.asarray(v_step["legal_counts"], dtype=np.int32)
        dbk = np.asarray(v_step["desc_bk"], dtype=np.int8)
        aids = np.asarray(v_step["cand_action_id_bk"], dtype=np.int32)
        chosen = np.zeros((B,), dtype=np.int32)
        for b in range(B):
            lc = max(1, int(lcs[b]))
            call_slots = [k for k in range(lc) if int(dbk[b, k, 1]) in (4, 5, 6)]
            slot = call_slots[0] if call_slots else int(rng.integers(0, lc))
            chosen[b] = int(aids[b, slot])
        pool.step_and_encode(0, chosen, encode_priv=True, auto_reset=True, skip_compact=True)

    view = pool.views(0)
    tok_pub_u16 = jnp.asarray(np.array(view["tok_pub_pad128_u16"], copy=True), dtype=jnp.uint16)
    tok_ext_u16 = jnp.asarray(np.array(view["tok_ext_u16"], copy=True), dtype=jnp.uint16)
    priv_extra_u16 = jnp.asarray(np.array(view["priv_extra_u16"], copy=True), dtype=jnp.uint16)
    events_u32 = jnp.asarray(np.array(view["events_u32"], copy=True), dtype=jnp.uint32)
    event_lens = np.array(view["event_lens"], dtype=np.int32, copy=True)
    desc_bk = jnp.asarray(np.array(view["desc_bk"], copy=True), dtype=jnp.int8)
    legal_counts = np.array(view["legal_counts"], dtype=np.int32, copy=True)
    b1_cd1_u8 = jnp.asarray(np.array(view["b1_cd1_u8"], copy=True), dtype=jnp.uint8)
    b2_wait_u32 = jnp.asarray(
        np.ascontiguousarray(view["b2_wait_u64"], dtype=np.uint64).view(np.uint32).reshape(B, 3, 2),
        dtype=jnp.uint32,
    )
    b2_danger_u32 = jnp.asarray(
        np.ascontiguousarray(view["b2_danger_u64"], dtype=np.uint64)
        .view(np.uint32)
        .reshape(B, 3, 2),
        dtype=jnp.uint32,
    )
    cand_feat_u16 = jnp.asarray(np.array(view["cand_feat_u16"], copy=True), dtype=jnp.uint16)

    # Sanity-check that real game state populated non-trivial wire tensors.
    tok_pub_f32_ref = _bf16_u16_to_f32(np.asarray(tok_pub_u16))
    tok_ext_f32_ref = _bf16_u16_to_f32(np.asarray(tok_ext_u16))
    priv_ex_f32_ref = _bf16_u16_to_f32(np.asarray(priv_extra_u16))
    assert float(np.sum(tok_pub_f32_ref[:, :34, 0])) > 0.0
    assert float(np.sum(tok_pub_f32_ref[:, 34:38, 45:48])) > 0.0
    assert bool(np.any(np.asarray(events_u32) != 0))
    assert bool(np.any(np.asarray(tok_ext_u16) != 0))
    assert bool(np.any(np.asarray(priv_extra_u16) != 0))
    assert int(np.sum(np.asarray(b1_cd1_u8))) > 0

    real_batch: dict[str, Any] = {
        "tok_pub_pad128_u16": tok_pub_u16,
        "tok_ext_u16": tok_ext_u16,
        "priv_extra_u16": priv_extra_u16,
        "events_u32": events_u32,
        "desc_bk": desc_bk,
        "b1_cd1_u8": b1_cd1_u8,
        "b2_wait_u32": b2_wait_u32,
        "b2_danger_u32": b2_danger_u32,
        "cand_feat_u16": cand_feat_u16,
    }
    perms_np = np.asarray(S3_PERMS, dtype=np.int32)
    chi_ref = np.asarray(_decode_chi_geom_onehot(desc_bk.astype(jnp.int32)))
    b2_w_unpacked_ref = np.asarray(unpack_b2_bits(b2_wait_u32))
    b2_d_unpacked_ref = np.asarray(unpack_b2_bits(b2_danger_u32))
    green_ref = np.asarray(S3_GREEN_MASK_34, dtype=np.float32)

    # 1. Verify all 6 scalar permutations on real wire_version=7 state.
    for p in range(S3_NUM_PERMS):
        inv_p = int(invert_perm_id(p))
        perm_b = permute_privq_batch(real_batch, p, preserve_green_mask=True)
        rt_b = permute_privq_batch(perm_b, inv_p, preserve_green_mask=True)

        if p == 0:
            for k, v in real_batch.items():
                assert _bit_equal(perm_b[k], v), f"Real v7 p=0 not bit-identical on {k}"

        for k, v in real_batch.items():
            assert _bit_equal(rt_b[k], v), f"Real v7 p={p} round-trip failed on {k}"

        # Conservation laws on tok_pub.
        tp_f = _bf16_u16_to_f32(np.asarray(perm_b["tok_pub_pad128_u16"]))
        # Hero hand tile counts & seen tile sums conserved per game.
        assert np.allclose(
            np.sum(tp_f[:, :34, 0], axis=-1), np.sum(tok_pub_f32_ref[:, :34, 0], axis=-1), atol=1e-5
        )
        assert np.allclose(
            np.sum(tp_f[:, :34, 4], axis=-1), np.sum(tok_pub_f32_ref[:, :34, 4], axis=-1), atol=1e-5
        )
        # Green mask col 95 stays strictly canonical on all active games.
        for b in range(B):
            assert np.array_equal(tp_f[b, :34, GREEN_COL_IDX], green_ref)
        # Trap #2: suit discard count sums conserved & permuted per S3_PERMS[p].
        assert np.allclose(
            np.sum(tp_f[:, 34:38, 45:48], axis=-1),
            np.sum(tok_pub_f32_ref[:, 34:38, 45:48], axis=-1),
            atol=1e-5,
        )
        for old_s in range(3):
            new_s = int(perms_np[p, old_s])
            assert np.array_equal(
                tp_f[:, 34:38, SUIT_DISC_COL_START + new_s],
                tok_pub_f32_ref[:, 34:38, SUIT_DISC_COL_START + old_s],
            )
        # Trap #3: meld presence & empty/honor/suited meld invariants.
        for ck, cs in zip(MELD_KIND_COLS, MELD_SUIT_COLS):
            assert np.array_equal(tp_f[:, 34:38, ck], tok_pub_f32_ref[:, 34:38, ck])
            present_m = tok_pub_f32_ref[:, 34:38, ck] > 0.0
            assert np.all(tp_f[:, 34:38, cs][~present_m] == 0.0)
            old_suit_i = np.rint(tok_pub_f32_ref[:, 34:38, cs] * 3.0).astype(np.int32)
            honor_m = present_m & (old_suit_i == 3)
            assert np.all(tp_f[:, 34:38, cs][honor_m] == 1.0)
            suited_m = present_m & (old_suit_i < 3)
            if bool(np.any(suited_m)):
                new_suit_i = np.rint(tp_f[:, 34:38, cs] * 3.0).astype(np.int32)
                assert np.array_equal(new_suit_i[suited_m], perms_np[p, old_suit_i[suited_m]])

        # Conservation laws on tok_ext and priv_extra.
        te_f = _bf16_u16_to_f32(np.asarray(perm_b["tok_ext_u16"]))
        pe_f = _bf16_u16_to_f32(np.asarray(perm_b["priv_extra_u16"]))
        assert np.array_equal(te_f[:, 27:, :], tok_ext_f32_ref[:, 27:, :])
        assert np.array_equal(pe_f[:, 27:, :], priv_ex_f32_ref[:, 27:, :])
        assert np.allclose(
            np.sum(te_f[:, :34, :], axis=1), np.sum(tok_ext_f32_ref[:, :34, :], axis=1), atol=1e-4
        )
        assert np.allclose(
            np.sum(pe_f[:, :34, :], axis=1), np.sum(priv_ex_f32_ref[:, :34, :], axis=1), atol=1e-4
        )

        # events_u32 padding zeros & kind/Chi geometry invariants.
        ev_p = np.asarray(perm_b["events_u32"], dtype=np.uint32)
        ev_ref = np.asarray(events_u32, dtype=np.uint32)
        for b in range(B):
            el = int(event_lens[b])
            assert np.all(ev_p[b, el:] == 0)
        assert np.array_equal(ev_p & np.uint32(0xFFC0F03F), ev_ref & np.uint32(0xFFC0F03F))

        # desc_bk zero-padded slots & Chi geometry conserved.
        db_p = np.asarray(perm_b["desc_bk"], dtype=np.int8)
        for b in range(B):
            lc = int(legal_counts[b])
            assert np.all(db_p[b, lc:, :] == 0)
        assert np.array_equal(
            np.asarray(_decode_chi_geom_onehot(perm_b["desc_bk"].astype(jnp.int32))), chi_ref
        )

        # b1_cd1_u8 row sums and red-five totals conserved.
        b1_p = np.asarray(perm_b["b1_cd1_u8"], dtype=np.uint8)
        b1_ref = np.asarray(b1_cd1_u8, dtype=np.uint8)
        assert np.array_equal(np.sum(b1_p, axis=-1), np.sum(b1_ref, axis=-1))
        assert np.array_equal(
            np.sum(b1_p[:, :, 34:37], axis=-1), np.sum(b1_ref[:, :, 34:37], axis=-1)
        )

        # b2 wait/danger popcounts conserved and unpack_b2_bits equivariant.
        gather34 = np.asarray(S3_TOKEN39_GATHER[p, :34], dtype=np.int32)
        b2w_p = np.asarray(perm_b["b2_wait_u32"], dtype=np.uint32)
        b2d_p = np.asarray(perm_b["b2_danger_u32"], dtype=np.uint32)
        assert np.array_equal(_popcount_u32(b2w_p), _popcount_u32(np.asarray(b2_wait_u32)))
        assert np.array_equal(_popcount_u32(b2d_p), _popcount_u32(np.asarray(b2_danger_u32)))
        assert np.array_equal(
            np.asarray(unpack_b2_bits(perm_b["b2_wait_u32"])), b2_w_unpacked_ref[:, :, gather34]
        )
        assert np.array_equal(
            np.asarray(unpack_b2_bits(perm_b["b2_danger_u32"])), b2_d_unpacked_ref[:, :, gather34]
        )

    # 2. Verify mixed per-sample perm_ids [B] round-trip cleanly on the real v7 batch.
    mixed_p = jnp.asarray(np.arange(B, dtype=np.int32) % S3_NUM_PERMS, dtype=jnp.int32)
    mixed_out = permute_privq_batch(real_batch, mixed_p, preserve_green_mask=True)
    mixed_rt = permute_privq_batch(mixed_out, invert_perm_id(mixed_p), preserve_green_mask=True)
    for k, v in real_batch.items():
        assert _bit_equal(mixed_rt[k], v), f"Real v7 mixed per-sample round-trip failed on {k}"
