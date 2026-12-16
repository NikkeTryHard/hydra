//! MJAI JSONL event schema, encoded v7 game payload, and tile-ID conversion helpers.

use serde::Deserialize;

use crate::mahjax_wire::is_five_face;

#[derive(Deserialize)]
pub(crate) struct PlayerMeta {
    pub(crate) final_score: Option<i32>,
}

#[derive(Deserialize)]
#[serde(tag = "type")]
pub(crate) enum RawEvent {
    #[serde(rename = "start_game")]
    StartGame {
        #[serde(default)]
        players: Option<Vec<PlayerMeta>>,
    },
    #[serde(rename = "start_kyoku")]
    StartKyoku {
        bakaze: String,
        kyoku: u8,
        honba: u8,
        #[serde(alias = "kyotaku", default)]
        kyoutaku: u8,
        oya: u8,
        scores: Vec<i32>,
        dora_marker: String,
        tehais: Vec<Vec<String>>,
    },
    #[serde(rename = "tsumo")]
    Tsumo { actor: usize, pai: String },
    #[serde(rename = "dahai")]
    Dahai {
        actor: usize,
        pai: String,
        #[serde(default)]
        tsumogiri: bool,
    },
    #[serde(rename = "reach")]
    Reach { actor: usize },
    #[serde(rename = "reach_accepted")]
    ReachAccepted { actor: usize },
    #[serde(rename = "chi")]
    Chi {
        actor: usize,
        target: usize,
        pai: String,
        consumed: Vec<String>,
    },
    #[serde(rename = "pon")]
    Pon {
        actor: usize,
        target: usize,
        pai: String,
        consumed: Vec<String>,
    },
    #[serde(rename = "kan", alias = "daiminkan")]
    Daiminkan {
        actor: usize,
        target: usize,
        pai: String,
        consumed: Vec<String>,
    },
    #[serde(rename = "ankan")]
    Ankan { actor: usize, consumed: Vec<String> },
    #[serde(rename = "kakan")]
    Kakan { actor: usize, pai: String },
    #[serde(rename = "dora")]
    Dora { dora_marker: String },
    #[serde(rename = "hora")]
    Hora {
        actor: usize,
        target: usize,
        pai: Option<String>,
        #[serde(alias = "ura_markers", default)]
        uradora_markers: Option<Vec<String>>,
        #[serde(default)]
        scores: Option<Vec<i32>>,
        #[serde(alias = "deltas", default)]
        delta: Option<Vec<i32>>,
    },
    #[serde(rename = "ryukyoku")]
    Ryukyoku {
        #[serde(default)]
        reason: Option<String>,
        #[serde(default)]
        scores: Option<Vec<i32>>,
        #[serde(alias = "deltas", default)]
        delta: Option<Vec<i32>>,
    },
    #[serde(rename = "end_kyoku")]
    EndKyoku,
    #[serde(rename = "end_game")]
    EndGame,
    #[serde(other)]
    Other,
}

pub(crate) struct EncodedGame {
    pub tokens_bf16: Vec<u16>,
    pub actions_i32: Vec<i32>,
    pub legal: Vec<u16>,
    pub max_readout_tokens: u8,
    pub chosen_index: Vec<u16>,
    pub seats: Vec<u8>,
    pub targets: Vec<f32>,
    pub scores: [i32; 4],
    pub ranks: [u8; 4],
}

pub(crate) fn parse_tile37(s: &str) -> Option<u8> {
    let b = s.as_bytes();
    if b.is_empty() {
        return None;
    }
    if b.len() == 1 {
        return match b[0] {
            b'E' => Some(27),
            b'S' => Some(28),
            b'W' => Some(29),
            b'N' => Some(30),
            b'P' => Some(31),
            b'F' => Some(32),
            b'C' => Some(33),
            _ => None,
        };
    }
    let red_suffix = b.len() == 3 && b[2] == b'r';
    if b.len() != 2 && !red_suffix {
        return None;
    }
    let digit = b[0];
    let suit = b[1];
    if suit == b'z' && !red_suffix && (b'1'..=b'7').contains(&digit) {
        return Some(27 + (digit - b'1'));
    }
    let suit_idx: u8 = match suit {
        b'm' => 0,
        b'p' => 1,
        b's' => 2,
        _ => return None,
    };
    if digit == b'0' || (digit == b'5' && red_suffix) {
        return Some(34 + suit_idx);
    }
    if (b'1'..=b'9').contains(&digit) && !red_suffix {
        return Some(suit_idx * 9 + (digit - b'1'));
    }
    None
}

pub(crate) fn tile37_to_tid136(tile37: u8, copy_offset: u8) -> u8 {
    match tile37 {
        34 => 16,
        35 => 52,
        36 => 88,
        f => {
            if is_five_face(f) {
                f * 4 + 1 + (copy_offset % 3)
            } else {
                f * 4 + (copy_offset % 4)
            }
        }
    }
}
