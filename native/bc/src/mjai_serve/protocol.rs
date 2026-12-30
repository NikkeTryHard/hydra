use serde::Deserialize;

use crate::mahjax_wire::TILE_WITH_RED;

pub(super) const TILE37_STR: [&str; TILE_WITH_RED] = [
    "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "4p", "5p", "6p", "7p",
    "8p", "9p", "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "E", "S", "W", "N", "P", "F",
    "C", "5mr", "5pr", "5sr",
];
pub(super) const CHI_OFF0: [i8; 6] = [1, 1, -1, -1, -2, -2];
pub(super) const CHI_OFF1: [i8; 6] = [2, 2, 1, 1, -1, -1];
pub(super) const CHI_RED: [bool; 6] = [false, true, false, true, false, true];

pub(super) fn t37_str(t: u8) -> Result<&'static str, String> {
    TILE37_STR
        .get(usize::from(t))
        .copied()
        .ok_or_else(|| format!("invalid tile37: {t}"))
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum LiveEvent {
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
    Tsumo {
        actor: usize,
        pai: String,
    },
    Dahai {
        actor: usize,
        pai: String,
        #[serde(default)]
        tsumogiri: bool,
    },
    Reach {
        actor: usize,
    },
    ReachAccepted {
        actor: usize,
    },
    Chi {
        actor: usize,
        target: usize,
        pai: String,
        consumed: Vec<String>,
    },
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
    Ankan {
        actor: usize,
        consumed: Vec<String>,
    },
    Kakan {
        actor: usize,
        pai: String,
    },
    Dora {
        dora_marker: String,
    },
    Hora {
        actor: usize,
    },
    Ryukyoku,
    EndKyoku,
    EndGame,
    #[serde(other)]
    Other,
}
