//! PyO3-free C ABI static library for multi-core deduplicated MJAI corpus indexing,
//! MahJax-wire replay, and double-buffered streaming into caller-owned pinned host buffers.

mod augment;
mod decompress;
mod ffi;
mod index;
pub(crate) mod legacy;
mod mahjax_wire;
mod mjai_serve;
mod replay;
mod replay_v72;
mod reservoir;
mod rng;

pub(crate) use self::legacy::{grp_eb, mahjax_wire_v71, replay_v71, shanten_v71};

pub use self::augment::{
    S3_SUIT_INV, S3_SUIT_PERMS, S3AugmentAux, S3GuardMode, augment_decision_s3_v72,
    permute_action_id_s3, permute_face_s3, permute_waits_mask_s3, pick_s3_perm_seeded,
};
pub use self::ffi::{
    H3BcChunkDst, H3BcChunkMeta, H3BcManifest, H3BcManifestSummary, H3BcReplayResult,
    H3BcReplayV71Result, H3BcReplayV72Result, H3BcStream, H3BcV71ChunkDst, H3BcV71Stream,
    H3BcV71StreamOpts, H3BcV72ChunkDst, H3BcV72Stream, H3BcV72StreamOpts, h3_bc_index_corpus,
    h3_bc_index_corpus_filtered, h3_bc_last_error, h3_bc_manifest_free, h3_bc_replay_bytes,
    h3_bc_replay_free, h3_bc_replay_v71_bytes, h3_bc_replay_v71_free, h3_bc_replay_v72_bytes,
    h3_bc_replay_v72_free, h3_bc_stream_cancel, h3_bc_stream_close, h3_bc_stream_next,
    h3_bc_stream_open, h3_bc_v71_augment_mp_swap_test, h3_bc_v71_stream_cancel,
    h3_bc_v71_stream_close, h3_bc_v71_stream_next, h3_bc_v71_stream_open, h3_bc_v72_stream_cancel,
    h3_bc_v72_stream_close, h3_bc_v72_stream_next, h3_bc_v72_stream_open, h3_mjai_session_encode,
    h3_mjai_session_feed, h3_mjai_session_format_action, h3_mjai_session_free, h3_mjai_session_new,
    h3_mjai_session_new_v71, h3_mjai_session_oorasu_meta, h3_mjai_session_public_state,
    h3_mjai_session_reset_game,
};
pub use self::mjai_serve::{H3MjaiOorasuMeta, H3MjaiPublicState, H3MjaiSession};
pub use self::replay_v72::H3BcV72RawDecision;
