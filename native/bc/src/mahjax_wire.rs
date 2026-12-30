//! Exact 1:1 Rust port of Hydra3's MahJax token and legal-action wire
//! (`python/hydra3/mahjax_tokens.py` + `python/hydra3/mahjax_actions.py`).
//!
//! Emits BF16 `[39, 48]` actor tokens and dense INT32 `[K, 16]` legal action
//! descriptors directly from stack-allocated hand/river/meld state so BC
//! checkpoints transfer to MahJax PPO with zero wire mismatch.

mod actions;
mod constants;
mod state;
mod tokens;

pub(crate) use constants::{
    ACTION_CHI_L, ACTION_CHI_L_RED, ACTION_CHI_M, ACTION_CHI_M_RED, ACTION_CHI_R, ACTION_CHI_R_RED,
    ACTION_COUNT, ACTION_KYUUSHU, ACTION_OPEN_KAN, ACTION_PASS, ACTION_PON, ACTION_PON_RED,
    ACTION_RIICHI, ACTION_RON, ACTION_TSUMO, ACTION_TSUMOGIRI, ACTION_WIDTH,
    KIND_ABORT_NINE_TERMINALS, KIND_ACCEPT_ABORTIVE_DRAW, KIND_ANKAN, KIND_CHI, KIND_DAIMINKAN,
    KIND_DISCARD, KIND_KAKAN, KIND_PASS, KIND_PON, KIND_RIICHI_DISCARD, KIND_RON, KIND_TSUMO,
    KIND_TSUMOGIRI, SOURCE_ABSENT, TILE_FACES, TILE_WITH_RED, TOKEN_COUNT, TOKEN_ELEMS,
    TOKEN_WIDTH, f32_to_bf16, is_five_face, red_tile37_for_face, tile37_face, tile37_is_red,
};
pub(crate) use state::{RiverTile, WireMeld, WireState};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_tokens_wraps_round_wind_for_round_index_ge_16() {
        let legal = [false; ACTION_COUNT];
        let mut out_r0 = [0u16; TOKEN_ELEMS];
        let st_r0 = WireState::new_round(0, 0, 0, 0, [25_000; 4], 0, [0, 1, 2, 3]);
        st_r0.encode_tokens(0, &legal, &mut out_r0);

        for round_index in [16u8, 20, 24, 255] {
            let st = WireState::new_round(round_index, 0, 0, 0, [25_000; 4], 0, [0, 1, 2, 3]);
            let mut out = [0u16; TOKEN_ELEMS];
            st.encode_tokens(0, &legal, &mut out);
            let rw = (round_index / 4) % 4;
            let mbase = (TILE_FACES + 4) * TOKEN_WIDTH;
            assert_eq!(
                out[mbase + 1],
                f32_to_bf16(f32::from(rw) / 3.0),
                "round_index={round_index} match round_wind mismatch"
            );
            for (rel, &seat_wind) in st.seat_wind.iter().enumerate() {
                let sbase = (TILE_FACES + rel) * TOKEN_WIDTH;
                let expected = f32_to_bf16(f32::from((seat_wind + 4 - rw) % 4) / 3.0);
                assert_eq!(
                    out[sbase + 19],
                    expected,
                    "round_index={round_index} seat rel={rel} col 19 mismatch"
                );
            }
            if round_index == 16 {
                assert_eq!(out[mbase + 1], out_r0[mbase + 1]);
                for rel in 0..4usize {
                    let sbase = (TILE_FACES + rel) * TOKEN_WIDTH;
                    assert_eq!(out[sbase + 19], out_r0[sbase + 19]);
                }
            }
        }
    }
}
