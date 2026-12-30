pub(crate) const TILE_FACES: usize = 34;
pub(crate) const TILE_WITH_RED: usize = 37;
pub(crate) const ACTION_COUNT: usize = 87;
pub(crate) const TOKEN_COUNT: usize = 39;
pub(crate) const TOKEN_WIDTH: usize = 48;
pub(crate) const TOKEN_ELEMS: usize = TOKEN_COUNT * TOKEN_WIDTH;
pub(crate) const ACTION_WIDTH: usize = 16;

pub(crate) const ACTION_TSUMOGIRI: usize = 71;
pub(crate) const ACTION_RIICHI: usize = 72;
pub(crate) const ACTION_TSUMO: usize = 73;
pub(crate) const ACTION_RON: usize = 74;
pub(crate) const ACTION_PON: usize = 75;
pub(crate) const ACTION_PON_RED: usize = 76;
pub(crate) const ACTION_OPEN_KAN: usize = 77;
pub(crate) const ACTION_CHI_L: usize = 78;
pub(crate) const ACTION_CHI_L_RED: usize = 79;
pub(crate) const ACTION_CHI_M: usize = 80;
pub(crate) const ACTION_CHI_M_RED: usize = 81;
pub(crate) const ACTION_CHI_R: usize = 82;
pub(crate) const ACTION_CHI_R_RED: usize = 83;
pub(crate) const ACTION_PASS: usize = 84;
pub(crate) const ACTION_KYUUSHU: usize = 85;

pub(crate) const KIND_PASS: i32 = 0;
pub(crate) const KIND_DISCARD: i32 = 1;
pub(crate) const KIND_TSUMOGIRI: i32 = 2;
pub(crate) const KIND_RIICHI_DISCARD: i32 = 3;
pub(crate) const KIND_CHI: i32 = 4;
pub(crate) const KIND_PON: i32 = 5;
pub(crate) const KIND_DAIMINKAN: i32 = 6;
pub(crate) const KIND_ANKAN: i32 = 7;
pub(crate) const KIND_KAKAN: i32 = 8;
pub(crate) const KIND_RON: i32 = 9;
pub(crate) const KIND_TSUMO: i32 = 10;
pub(crate) const KIND_ABORT_NINE_TERMINALS: i32 = 11;
pub(crate) const KIND_ACCEPT_ABORTIVE_DRAW: i32 = 12;

pub(crate) const SOURCE_ABSENT: i32 = 4;
pub(super) const POSITION_SCALE: f32 = 201.0;
pub(super) const SORT_POSITION_BASE: i64 = 202;

pub(super) const CHI_FIRST_OFFSET: [i32; 6] = [1, 1, -1, -1, -2, -2];
pub(super) const CHI_SECOND_OFFSET: [i32; 6] = [2, 2, 1, 1, -1, -1];
pub(super) const CHI_RED_ACTION: [bool; 6] = [false, true, false, true, false, true];

#[inline]
pub(crate) fn tile37_face(tile37: u8) -> u8 {
    match tile37 {
        34 => 4,
        35 => 13,
        36 => 22,
        t => t,
    }
}

#[inline]
pub(crate) fn tile37_is_red(tile37: u8) -> bool {
    (34..37).contains(&tile37)
}

#[inline]
pub(crate) fn is_five_face(face: u8) -> bool {
    face == 4 || face == 13 || face == 22
}

#[inline]
pub(crate) fn red_tile37_for_face(face: u8) -> Option<u8> {
    match face {
        4 => Some(34),
        13 => Some(35),
        22 => Some(36),
        _ => None,
    }
}

#[inline]
pub(crate) fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let rounding = 0x7FFF_u32.wrapping_add((bits >> 16) & 1);
    (bits.wrapping_add(rounding) >> 16) as u16
}
