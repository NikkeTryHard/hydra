//! C ABI exports for the Hydra3 v7.2 raw omniscient BC streamer (parallel MJAI replay ->
//! rolling hugepage-advised cross-game reservoir -> recycled chunk copy) and byte replay hook.

mod c_api;
mod encode;
mod types;
mod worker;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_stream;

pub use c_api::{
    h3_bc_replay_v72_bytes, h3_bc_replay_v72_free, h3_bc_v72_stream_cancel, h3_bc_v72_stream_close,
    h3_bc_v72_stream_next, h3_bc_v72_stream_open,
};
pub use types::{H3BcReplayV72Result, H3BcV72ChunkDst, H3BcV72StreamOpts};
pub use worker::H3BcV72Stream;
