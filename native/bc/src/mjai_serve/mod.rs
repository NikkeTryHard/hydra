//! Zero-leakage stateful live MJAI session adapter for `hydra3 mjai-serve`.
//! Tracks only the focal `player_id`'s private hand plus public table state,
//! accepts `"?"` masked opponent tiles, and matches `replay.rs` bit-for-bit.

mod encoder;
mod protocol;
mod server;
mod state;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_v71;

pub use server::H3MjaiSession;
pub(crate) use state::EncodedDecision;
pub use state::{H3MjaiOorasuMeta, H3MjaiPublicState};
