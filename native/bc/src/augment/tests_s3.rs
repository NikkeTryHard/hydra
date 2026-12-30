use super::*;
use crate::mahjax_wire::{
    ACTION_COUNT, ACTION_WIDTH, KIND_ANKAN, KIND_CHI, KIND_DAIMINKAN, KIND_KAKAN, KIND_PON,
    TILE_FACES, TILE_WITH_RED,
};
use crate::mahjax_wire_v71::{TOKEN_ELEMS_V71, TOKEN_WIDTH_V71};
use crate::mjai_serve::H3MjaiPublicState;
use crate::replay_v72::H3BcV72RawDecision;

#[test]
fn s3_v72_group_inverses_and_ryuuiisou_guard() {
    for (p, &inv) in S3_SUIT_INV.iter().enumerate() {
        for f in -1..=33i8 {
            assert_eq!(permute_face_s3(permute_face_s3(f, p), inv), f);
        }
        for a in 0..=124i8 {
            assert_eq!(permute_action_id_s3(permute_action_id_s3(a, p), inv), a);
        }
        let m = 0x3_55AA_1234u64;
        assert_eq!(permute_waits_mask_s3(permute_waits_mask_s3(m, p), inv), m);
    }
    // Guarded mode (MpOnly) must NEVER move Souzu (perm in {0, 1} only);
    // FullS3 mode must cover all 6 S_3 permutations.
    let mut seen_full = [false; 6];
    for g in 0..200usize {
        assert!(pick_s3_perm_seeded(20261210, g, 7, S3GuardMode::MpOnly) <= 1);
        seen_full[pick_s3_perm_seeded(20261210, g, 7, S3GuardMode::FullS3)] = true;
    }
    assert!(seen_full.iter().all(|&x| x));
    // Perm 1 must match mp_swap identically on v7.1 token/action/belief layout.
    let mut tok_a = [0u16; TOKEN_ELEMS_V71];
    for (i, slot) in tok_a.iter_mut().enumerate() {
        *slot = (i as u16).wrapping_mul(37);
    }
    let mut tok_b = tok_a;
    let mut acts_a = vec![0i8; 2 * ACTION_WIDTH];
    acts_a[0] = 34;
    acts_a[3] = 4;
    acts_a[ACTION_WIDTH] = 122;
    acts_a[ACTION_WIDTH + 3] = 13;
    let mut acts_b = acts_a.clone();
    let mut b1_a = [0u8; TILE_FACES];
    for (i, slot) in b1_a.iter_mut().enumerate() {
        *slot = i as u8;
    }
    let mut b1_b = b1_a;
    let mut b2_a = [0x1_2345_6789u64, 0x2_AAAA_5555, 0x3_0F0F_F0F0];
    let mut b2_b = b2_a;
    augment_decision_mp_swap(&mut tok_a, &mut acts_a, 2, Some(&mut b1_a), Some(&mut b2_a));
    augment_decision_s3_v72(
        &mut tok_b,
        TOKEN_WIDTH_V71,
        &mut acts_b,
        2,
        1,
        S3AugmentAux {
            events_u32: None,
            b1_owner_u8: Some(&mut b1_b),
            b2b_waits_u64: Some(&mut b2_b),
        },
    );
    assert_eq!(tok_a, tok_b);
    assert_eq!(acts_a, acts_b);
    assert_eq!(b1_a, b1_b);
    assert_eq!(b2_a, b2_b);
}

fn s3_compose(a: usize, b: usize) -> usize {
    let pa = S3_SUIT_PERMS[a];
    let pb = S3_SUIT_PERMS[b];
    let target = [pb[pa[0]], pb[pa[1]], pb[pa[2]]];
    S3_SUIT_PERMS
        .iter()
        .position(|&p| p == target)
        .expect("S_3 must be closed under composition")
}

pub(super) fn assert_raw_decision_eq(
    got: &H3BcV72RawDecision,
    exp: &H3BcV72RawDecision,
    label: &str,
) {
    let H3BcV72RawDecision {
        r#pub: gp,
        all_hands_with_red: g_hands,
        pon_pos: g_ppos,
        pon_has_red: g_pred,
        term_ranks4: g_ranks,
        chosen_action_id: g_act,
        forced: g_forced,
        critic_keep: g_ck,
        pad0: g_pad0,
        kyoku_delta_pts: g_delta,
        actor_weight: g_w,
        final_scores4: g_fsc,
    } = got;
    let H3BcV72RawDecision {
        r#pub: ep,
        all_hands_with_red: e_hands,
        pon_pos: e_ppos,
        pon_has_red: e_pred,
        term_ranks4: e_ranks,
        chosen_action_id: e_act,
        forced: e_forced,
        critic_keep: e_ck,
        pad0: e_pad0,
        kyoku_delta_pts: e_delta,
        actor_weight: e_w,
        final_scores4: e_fsc,
    } = exp;

    let H3MjaiPublicState {
        scores: g_scores,
        river_pos: g_rpos,
        riichi_pos: g_ripos,
        meld_call_pos: g_mpos,
        valid: g_valid,
        seat: g_seat,
        round_index: g_ridx,
        dealer: g_dealer,
        honba: g_honba,
        kyotaku: g_kyo,
        live_wall: g_lw,
        dora_len: g_dlen,
        dora: g_dora,
        last_draw: g_ld,
        last_player: g_lp,
        target_tile: g_tt,
        kan_declared: g_kd,
        is_after_kan: g_iak,
        is_chankan: g_ich,
        init_wind: g_iw,
        seat_wind: g_sw,
        riichi_declared: g_rd,
        riichi_accepted: g_ra,
        double_riichi: g_dr,
        ippatsu: g_ip,
        furiten_by_discard: g_fbd,
        furiten_by_pass: g_fbp,
        n_kan: g_nk,
        hero_hand_with_red: g_hh,
        river_len: g_rlen,
        river_tile37: g_rt,
        river_flags: g_rf,
        meld_len: g_mlen,
        meld_kind: g_mk,
        meld_faces: g_mf,
        meld_red: g_mr,
        meld_called_slot: g_mcs,
        meld_source_abs: g_msa,
        pon_count: g_pc,
        legal_mask: g_lm,
    } = gp;
    let H3MjaiPublicState {
        scores: e_scores,
        river_pos: e_rpos,
        riichi_pos: e_ripos,
        meld_call_pos: e_mpos,
        valid: e_valid,
        seat: e_seat,
        round_index: e_ridx,
        dealer: e_dealer,
        honba: e_honba,
        kyotaku: e_kyo,
        live_wall: e_lw,
        dora_len: e_dlen,
        dora: e_dora,
        last_draw: e_ld,
        last_player: e_lp,
        target_tile: e_tt,
        kan_declared: e_kd,
        is_after_kan: e_iak,
        is_chankan: e_ich,
        init_wind: e_iw,
        seat_wind: e_sw,
        riichi_declared: e_rd,
        riichi_accepted: e_ra,
        double_riichi: e_dr,
        ippatsu: e_ip,
        furiten_by_discard: e_fbd,
        furiten_by_pass: e_fbp,
        n_kan: e_nk,
        hero_hand_with_red: e_hh,
        river_len: e_rlen,
        river_tile37: e_rt,
        river_flags: e_rf,
        meld_len: e_mlen,
        meld_kind: e_mk,
        meld_faces: e_mf,
        meld_red: e_mr,
        meld_called_slot: e_mcs,
        meld_source_abs: e_msa,
        pon_count: e_pc,
        legal_mask: e_lm,
    } = ep;

    assert_eq!(g_scores, e_scores, "{label}: scores");
    assert_eq!(g_rpos, e_rpos, "{label}: river_pos");
    assert_eq!(g_ripos, e_ripos, "{label}: riichi_pos");
    assert_eq!(g_mpos, e_mpos, "{label}: meld_call_pos");
    assert_eq!(g_valid, e_valid, "{label}: valid");
    assert_eq!(g_seat, e_seat, "{label}: seat");
    assert_eq!(g_ridx, e_ridx, "{label}: round_index");
    assert_eq!(g_dealer, e_dealer, "{label}: dealer");
    assert_eq!(g_honba, e_honba, "{label}: honba");
    assert_eq!(g_kyo, e_kyo, "{label}: kyotaku");
    assert_eq!(g_lw, e_lw, "{label}: live_wall");
    assert_eq!(g_dlen, e_dlen, "{label}: dora_len");
    assert_eq!(g_dora, e_dora, "{label}: dora");
    assert_eq!(g_ld, e_ld, "{label}: last_draw");
    assert_eq!(g_lp, e_lp, "{label}: last_player");
    assert_eq!(g_tt, e_tt, "{label}: target_tile");
    assert_eq!(g_kd, e_kd, "{label}: kan_declared");
    assert_eq!(g_iak, e_iak, "{label}: is_after_kan");
    assert_eq!(g_ich, e_ich, "{label}: is_chankan");
    assert_eq!(g_iw, e_iw, "{label}: init_wind");
    assert_eq!(g_sw, e_sw, "{label}: seat_wind");
    assert_eq!(g_rd, e_rd, "{label}: riichi_declared");
    assert_eq!(g_ra, e_ra, "{label}: riichi_accepted");
    assert_eq!(g_dr, e_dr, "{label}: double_riichi");
    assert_eq!(g_ip, e_ip, "{label}: ippatsu");
    assert_eq!(g_fbd, e_fbd, "{label}: furiten_by_discard");
    assert_eq!(g_fbp, e_fbp, "{label}: furiten_by_pass");
    assert_eq!(g_nk, e_nk, "{label}: n_kan");
    assert_eq!(g_hh, e_hh, "{label}: hero_hand_with_red");
    assert_eq!(g_rlen, e_rlen, "{label}: river_len");
    assert_eq!(g_rt, e_rt, "{label}: river_tile37");
    assert_eq!(g_rf, e_rf, "{label}: river_flags");
    assert_eq!(g_mlen, e_mlen, "{label}: meld_len");
    assert_eq!(g_mk, e_mk, "{label}: meld_kind");
    assert_eq!(g_mf, e_mf, "{label}: meld_faces");
    assert_eq!(g_mr, e_mr, "{label}: meld_red");
    assert_eq!(g_mcs, e_mcs, "{label}: meld_called_slot");
    assert_eq!(g_msa, e_msa, "{label}: meld_source_abs");
    assert_eq!(g_pc, e_pc, "{label}: pon_count");
    assert_eq!(g_lm, e_lm, "{label}: legal_mask");

    assert_eq!(g_hands, e_hands, "{label}: all_hands_with_red");
    assert_eq!(g_ppos, e_ppos, "{label}: pon_pos");
    assert_eq!(g_pred, e_pred, "{label}: pon_has_red");
    assert_eq!(g_ranks, e_ranks, "{label}: term_ranks4");
    assert_eq!(g_act, e_act, "{label}: chosen_action_id");
    assert_eq!(g_forced, e_forced, "{label}: forced");
    assert_eq!(g_ck, e_ck, "{label}: critic_keep");
    assert_eq!(g_pad0, e_pad0, "{label}: pad0");
    assert_eq!(g_delta, e_delta, "{label}: kyoku_delta_pts");
    assert_eq!(g_w.to_bits(), e_w.to_bits(), "{label}: actor_weight");
    assert_eq!(g_fsc, e_fsc, "{label}: final_scores4");
}

fn make_rich_raw_decision() -> H3BcV72RawDecision {
    let mut dec = H3BcV72RawDecision {
        r#pub: H3MjaiPublicState::default(),
        all_hands_with_red: [[0; TILE_WITH_RED]; 4],
        pon_pos: [[-1; 4]; 4],
        pon_has_red: [[0; 4]; 4],
        term_ranks4: [0, 1, 2, 3],
        chosen_action_id: 0,
        forced: 0,
        critic_keep: 1,
        pad0: 0,
        kyoku_delta_pts: 3900,
        actor_weight: 1.25,
        final_scores4: [35000, 27000, 22000, 16000],
    };
    dec.r#pub.valid = 1;
    dec.r#pub.seat = 1;
    dec.r#pub.dora_len = 3;
    dec.r#pub.dora = [0, 35, 31, -1, -1]; // 1m, 5pr, Haku
    dec.r#pub.last_draw = 36; // 5sr
    dec.r#pub.target_tile = 14; // 6p

    // Distinct suit profiles across all 4 seats including all three red fives and honors.
    dec.all_hands_with_red[0][0] = 2; // 1m
    dec.all_hands_with_red[0][34] = 1; // 5mr
    dec.all_hands_with_red[0][27] = 2; // East
    dec.all_hands_with_red[1][4] = 1; // 5m
    dec.all_hands_with_red[1][12] = 2; // 4p
    dec.all_hands_with_red[1][21] = 1; // 4s
    dec.all_hands_with_red[1][36] = 1; // 5sr
    dec.all_hands_with_red[1][32] = 1; // Hatsu
    dec.all_hands_with_red[2][9] = 3; // 1p
    dec.all_hands_with_red[2][25] = 2; // 8s
    dec.all_hands_with_red[3][18] = 1; // 1s
    dec.all_hands_with_red[3][33] = 3; // Chun
    dec.r#pub.hero_hand_with_red = dec.all_hands_with_red[1];

    // Rivers with suited tiles, red fives, and honors.
    dec.r#pub.river_len = [3, 2, 1, 2];
    dec.r#pub.river_tile37[0][..3].copy_from_slice(&[34, 17, 29]); // 5mr, 9p, West
    dec.r#pub.river_tile37[1][..2].copy_from_slice(&[20, 35]); // 3s, 5pr
    dec.r#pub.river_tile37[2][..1].copy_from_slice(&[36]); // 5sr
    dec.r#pub.river_tile37[3][..2].copy_from_slice(&[8, 30]); // 9m, North

    // All 5 meld kinds (Chi=4, Pon=5, Daiminkan=6, Ankan=7, Kakan=8).
    dec.r#pub.meld_len = [2, 1, 1, 1];
    dec.r#pub.meld_kind[0][0] = KIND_CHI as u8;
    dec.r#pub.meld_faces[0][0] = [3, 4, 5, 0]; // 4m-5m-6m, slot 3 unused
    dec.r#pub.meld_red[0][0] = [0, 1, 0, 0];
    dec.r#pub.meld_kind[0][1] = KIND_PON as u8;
    dec.r#pub.meld_faces[0][1] = [13, 13, 13, 0]; // 5p pon, slot 3 unused
    dec.r#pub.meld_red[0][1] = [0, 1, 0, 0];
    dec.r#pub.pon_count[0][13] = 1;
    dec.pon_pos[0][1] = 14;
    dec.pon_has_red[0][1] = 1;

    dec.r#pub.meld_kind[1][0] = KIND_DAIMINKAN as u8;
    dec.r#pub.meld_faces[1][0] = [22, 22, 22, 22]; // 5s daiminkan
    dec.r#pub.meld_red[1][0] = [1, 0, 0, 0];

    dec.r#pub.meld_kind[2][0] = KIND_ANKAN as u8;
    dec.r#pub.meld_faces[2][0] = [7, 7, 7, 7]; // 8m ankan

    dec.r#pub.meld_kind[3][0] = KIND_KAKAN as u8;
    dec.r#pub.meld_faces[3][0] = [31, 31, 31, 31]; // Haku kakan
    dec.r#pub.pon_count[3][31] = 1;

    // Legal mask covering suited discards, honors, red fives, suited/honor self-kans, calls.
    for a in [
        0usize, 4, 12, 21, 27, 34, 35, 36, 37, 46, 55, 64, 71, 72, 75, 84,
    ] {
        dec.r#pub.legal_mask[a] = 1;
    }
    dec
}

#[test]
fn raw_decision_s3_invariants_and_all_125_chosen_action_ids() {
    let base = make_rich_raw_decision();
    let base_hand_totals: [u32; 4] = std::array::from_fn(|s| {
        base.all_hands_with_red[s]
            .iter()
            .map(|&c| u32::from(c))
            .sum()
    });
    let base_legal_total: u32 = base.r#pub.legal_mask.iter().map(|&v| u32::from(v)).sum();

    for perm_id in 0..6usize {
        let p = S3_SUIT_PERMS[perm_id];
        let mut dec = base;
        permute_raw_decision_s3_inplace(&mut dec, perm_id);

        // Hero hand remains identical to all_hands_with_red[seat].
        assert_eq!(
            dec.r#pub.hero_hand_with_red,
            dec.all_hands_with_red[usize::from(dec.r#pub.seat)]
        );
        // Total tiles and red-5 counts preserved per seat; unused Chi/Pon slot [3] stays 0.
        for s in 0..4usize {
            let tot: u32 = dec.all_hands_with_red[s]
                .iter()
                .map(|&c| u32::from(c))
                .sum();
            assert_eq!(tot, base_hand_totals[s], "perm {perm_id} seat {s} tile sum");
            for suit in 0..3usize {
                assert_eq!(
                    dec.all_hands_with_red[s][34 + p[suit]],
                    base.all_hands_with_red[s][34 + suit],
                    "perm {perm_id} seat {s} red5[{suit}]"
                );
            }
        }
        assert_eq!(
            dec.r#pub.meld_faces[0][0][3], 0,
            "unused Chi slot 3 mutated"
        );
        assert_eq!(
            dec.r#pub.meld_faces[0][1][3], 0,
            "unused Pon slot 3 mutated"
        );

        // Legal mask preserves total popcount and maps every action bit consistently.
        let got_legal_total: u32 = dec.r#pub.legal_mask.iter().map(|&v| u32::from(v)).sum();
        assert_eq!(
            got_legal_total, base_legal_total,
            "perm {perm_id} legal count"
        );
        for (a, &base_v) in base.r#pub.legal_mask.iter().enumerate().take(ACTION_COUNT) {
            let pa = permute_action_id_s3(a as i8, perm_id) as usize;
            assert_eq!(
                dec.r#pub.legal_mask[pa], base_v,
                "perm {perm_id} legal_mask[{a}] -> [{pa}]"
            );
        }

        // Every chosen_action_id in 0..=124 (including 34..=36, 37..=70, 71..=86, 87..=120,
        // 121..=123, 124) transforms cleanly and round-trips through S3_SUIT_INV.
        for aid in 0..=124u8 {
            let mut d_aid = base;
            d_aid.chosen_action_id = aid;
            permute_raw_decision_s3_inplace(&mut d_aid, perm_id);
            let expected = permute_action_id_s3(aid as i8, perm_id) as u8;
            assert_eq!(
                d_aid.chosen_action_id, expected,
                "perm {perm_id} chosen_action_id {aid}"
            );
            assert!(d_aid.chosen_action_id <= 124);
            // Verify honor & special action IDs stay strictly invariant.
            let is_invariant = matches!(aid, 27..=33 | 64..=86 | 114..=120 | 124);
            if is_invariant {
                assert_eq!(d_aid.chosen_action_id, aid, "invariant aid {aid} moved");
            }
            permute_raw_decision_s3_inplace(&mut d_aid, S3_SUIT_INV[perm_id]);
            assert_eq!(
                d_aid.chosen_action_id, aid,
                "perm {perm_id} inv round-trip aid {aid}"
            );
        }
    }
}

#[test]
fn raw_decision_s3_group_composition_and_inverse_round_trip() {
    let mut base = make_rich_raw_decision();
    base.chosen_action_id = 122; // fused Riichi + 5pr

    // Identity perm_id == 0 is an exact no-op.
    let mut id_dec = base;
    permute_raw_decision_s3_inplace(&mut id_dec, 0);
    assert_raw_decision_eq(&id_dec, &base, "identity");

    // Inverse round-trip for all 6 permutations.
    for (p, &inv) in S3_SUIT_INV.iter().enumerate() {
        let mut rt = base;
        permute_raw_decision_s3_inplace(&mut rt, p);
        permute_raw_decision_s3_inplace(&mut rt, inv);
        assert_raw_decision_eq(&rt, &base, &format!("round-trip p={p}"));
    }

    // Full 6x6 S_3 group composition law: perm(perm(x, a), b) == perm(x, compose(a, b)).
    for a in 0..6usize {
        for b in 0..6usize {
            let ab = s3_compose(a, b);
            let mut seq = base;
            permute_raw_decision_s3_inplace(&mut seq, a);
            permute_raw_decision_s3_inplace(&mut seq, b);

            let mut direct = base;
            permute_raw_decision_s3_inplace(&mut direct, ab);

            assert_raw_decision_eq(&seq, &direct, &format!("compose({a}, {b})={ab}"));
        }
    }
}
