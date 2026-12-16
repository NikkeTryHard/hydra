//! C ABI entry points and `#[repr(C)]` FFI types matching `hydra3_cpp/include/hydra3/hydra3_bc.h`.

mod corpus;
mod error;
mod mjai;
mod replay;
mod stream_v7;
mod stream_v71;
#[cfg(test)]
mod tests;

pub use corpus::{
    H3BcManifest, H3BcManifestSummary, h3_bc_index_corpus, h3_bc_index_corpus_filtered,
    h3_bc_manifest_free,
};
pub use error::h3_bc_last_error;
pub use mjai::{
    h3_mjai_session_encode, h3_mjai_session_feed, h3_mjai_session_format_action,
    h3_mjai_session_free, h3_mjai_session_new, h3_mjai_session_new_v71,
    h3_mjai_session_oorasu_meta, h3_mjai_session_public_state, h3_mjai_session_reset_game,
};
pub use replay::{
    H3BcReplayResult, H3BcReplayV71Result, h3_bc_replay_bytes, h3_bc_replay_free,
    h3_bc_replay_v71_bytes, h3_bc_replay_v71_free,
};
pub use stream_v7::{
    H3BcChunkDst, H3BcChunkMeta, H3BcStream, h3_bc_stream_cancel, h3_bc_stream_close,
    h3_bc_stream_next, h3_bc_stream_open,
};
pub use stream_v71::{
    H3BcV71ChunkDst, H3BcV71Stream, H3BcV71StreamOpts, h3_bc_v71_augment_mp_swap_test,
    h3_bc_v71_stream_cancel, h3_bc_v71_stream_close, h3_bc_v71_stream_next, h3_bc_v71_stream_open,
};
