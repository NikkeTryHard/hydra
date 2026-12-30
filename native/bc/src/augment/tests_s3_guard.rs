use super::*;
use crate::mahjax_wire::{
    KIND_ANKAN, KIND_CHI, KIND_DAIMINKAN, KIND_KAKAN, KIND_PON, TILE_WITH_RED,
};
use crate::mjai_serve::H3MjaiPublicState;
use crate::replay_v72::H3BcV72RawDecision;

#[test]
fn raw_decision_ryuuiisou_guard_thresholds_hand_and_melds() {
    let empty = || H3BcV72RawDecision {
        r#pub: H3MjaiPublicState::default(),
        all_hands_with_red: [[0; TILE_WITH_RED]; 4],
        pon_pos: [[-1; 4]; 4],
        pon_has_red: [[0; 4]; 4],
        term_ranks4: [0, 1, 2, 3],
        chosen_action_id: 0,
        forced: 0,
        critic_keep: 1,
        pad0: 0,
        kyoku_delta_pts: 0,
        actor_weight: 1.0,
        final_scores4: [25000; 4],
    };

    // 1. Hero holds 5 green tiles (even with 5s, 5sr, 1s, 7s, 9s, Haku, Chun) -> FullS3.
    let mut d = empty();
    d.r#pub.seat = 0;
    for &t in &[19, 20, 21, 23, 32] {
        d.r#pub.hero_hand_with_red[t] = 1;
        d.all_hands_with_red[0][t] = 1;
    }
    d.r#pub.hero_hand_with_red[22] = 3; // 5s (NOT green)
    d.r#pub.hero_hand_with_red[36] = 1; // 5sr (NOT green)
    d.r#pub.hero_hand_with_red[18] = 1; // 1s (NOT green)
    d.r#pub.hero_hand_with_red[24] = 1; // 7s (NOT green)
    d.r#pub.hero_hand_with_red[26] = 1; // 9s (NOT green)
    d.r#pub.hero_hand_with_red[31] = 1; // Haku (NOT green)
    d.r#pub.hero_hand_with_red[33] = 1; // Chun (NOT green)
    assert_eq!(raw_decision_s3_guard_mode(&d), S3GuardMode::FullS3);

    // Adding 1 more green tile in Hero's hand (8s -> total 6 green) flips to MpOnly.
    d.r#pub.hero_hand_with_red[25] = 1;
    d.all_hands_with_red[0][25] = 1;
    assert_eq!(raw_decision_s3_guard_mode(&d), S3GuardMode::MpOnly);

    // 2. Concealed opponent green hands MUST NOT restrict S3 (zero hidden-hand prior skew!).
    let mut opp_hidden = empty();
    opp_hidden.r#pub.seat = 0;
    for opp_hand in opp_hidden.all_hands_with_red.iter_mut().skip(1) {
        opp_hand[19] = 3; // 3x 2s
        opp_hand[20] = 3; // 3x 3s
        opp_hand[21] = 3; // 3x 4s
        opp_hand[32] = 3; // 3x Hatsu (12 concealed green each!)
    }
    assert_eq!(raw_decision_s3_guard_mode(&opp_hidden), S3GuardMode::FullS3);

    // 3. Hero hand + Hero public melds: 2 in hand + Pon of 6s (3) = 5 -> FullS3,
    //    even when unused slot [3] contains a green face (proves Pon reads only 3 slots!).
    let mut hero_meld = empty();
    hero_meld.r#pub.seat = 2;
    hero_meld.r#pub.hero_hand_with_red[25] = 2; // 2x 8s in Hero seat 2 hand
    hero_meld.all_hands_with_red[2][25] = 2;
    hero_meld.r#pub.meld_len[2] = 1;
    hero_meld.r#pub.meld_kind[2][0] = KIND_PON as u8;
    hero_meld.r#pub.meld_faces[2][0] = [23, 23, 23, 19]; // 3x 6s; slot 3 unused garbage
    assert_eq!(raw_decision_s3_guard_mode(&hero_meld), S3GuardMode::FullS3);

    // 3 in Hero hand + Chi 2s-3s-4s (3) = 6 -> MpOnly.
    hero_meld.r#pub.hero_hand_with_red[25] = 3;
    hero_meld.all_hands_with_red[2][25] = 3;
    hero_meld.r#pub.meld_kind[2][0] = KIND_CHI as u8;
    hero_meld.r#pub.meld_faces[2][0] = [19, 20, 21, 0];
    assert_eq!(raw_decision_s3_guard_mode(&hero_meld), S3GuardMode::MpOnly);

    // 4. Hero Kan melds (Daiminkan=6, Ankan=7, Kakan=8) count all 4 slots: 2 hand + 4 kan = 6.
    for kan_kind in [KIND_DAIMINKAN as u8, KIND_ANKAN as u8, KIND_KAKAN as u8] {
        let mut kd = empty();
        kd.r#pub.seat = 3;
        kd.r#pub.hero_hand_with_red[19] = 2;
        kd.all_hands_with_red[3][19] = 2;
        kd.r#pub.meld_len[3] = 1;
        kd.r#pub.meld_kind[3][0] = kan_kind;
        kd.r#pub.meld_faces[3][0] = [32, 32, 32, 32]; // 4x Hatsu
        assert_eq!(
            raw_decision_s3_guard_mode(&kd),
            S3GuardMode::MpOnly,
            "kan_kind={kan_kind}"
        );
        kd.r#pub.hero_hand_with_red[19] = 1; // 1 + 4 = 5 -> FullS3
        kd.all_hands_with_red[3][19] = 1;
        assert_eq!(
            raw_decision_s3_guard_mode(&kd),
            S3GuardMode::FullS3,
            "kan_kind={kan_kind} at 5"
        );
    }

    // 5. Opponent public green melds >= 6 -> MpOnly (even with zero river discards).
    let mut opp_pub = empty();
    opp_pub.r#pub.seat = 0;
    opp_pub.r#pub.meld_len[1] = 2;
    opp_pub.r#pub.meld_kind[1][0] = KIND_PON as u8;
    opp_pub.r#pub.meld_faces[1][0] = [32, 32, 32, 0]; // 3x Hatsu
    opp_pub.r#pub.meld_kind[1][1] = KIND_CHI as u8;
    opp_pub.r#pub.meld_faces[1][1] = [19, 20, 21, 0]; // 2s-3s-4s -> total 6 public green
    assert_eq!(raw_decision_s3_guard_mode(&opp_pub), S3GuardMode::MpOnly);

    // 6. Opponent pure-green open meld (>= 3 green, 0 non-green) + >= 6 non-green river
    //    discards (0 green discards) -> MpOnly; < 6 or any green discard or mixed meld -> FullS3.
    let mut opp_river = empty();
    opp_river.r#pub.seat = 0;
    opp_river.r#pub.meld_len[1] = 1;
    opp_river.r#pub.meld_kind[1][0] = KIND_PON as u8;
    opp_river.r#pub.meld_faces[1][0] = [23, 23, 23, 0]; // 3x 6s (pure green)
    opp_river.r#pub.river_len[1] = 5;
    opp_river.r#pub.river_tile37[1][..5].copy_from_slice(&[0, 1, 9, 22, 36]); // includes 5s/5sr
    assert_eq!(raw_decision_s3_guard_mode(&opp_river), S3GuardMode::FullS3);

    opp_river.r#pub.river_len[1] = 6;
    opp_river.r#pub.river_tile37[1][5] = 27; // East (6th non-green discard) -> MpOnly
    assert_eq!(raw_decision_s3_guard_mode(&opp_river), S3GuardMode::MpOnly);

    // A single green river discard breaks the pure non-green river signature -> FullS3.
    opp_river.r#pub.river_len[1] = 7;
    opp_river.r#pub.river_tile37[1][6] = 19; // 2s (green)
    assert_eq!(raw_decision_s3_guard_mode(&opp_river), S3GuardMode::FullS3);

    // Mixed non-green meld also prevents the 3-green + 6-river trigger -> FullS3.
    opp_river.r#pub.river_len[1] = 6;
    opp_river.r#pub.meld_len[1] = 2;
    opp_river.r#pub.meld_kind[1][1] = KIND_PON as u8;
    opp_river.r#pub.meld_faces[1][1] = [0, 0, 0, 0]; // 3x 1m (non-green)
    assert_eq!(raw_decision_s3_guard_mode(&opp_river), S3GuardMode::FullS3);
}
