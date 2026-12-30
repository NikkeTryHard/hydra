//! C ABI entry points and `#[repr(C)]` FFI types matching `hydra3_cpp/include/hydra3/hydra3_bc.h`.

mod corpus;
mod error;
mod mjai;
mod replay;
// Frozen v7/v7.1 streamers live under `legacy/ffi/` but remain ffi children so they can
// access ffi-private manifest and error helpers without widening internal visibility.
#[path = "../legacy/ffi/stream_v7.rs"]
mod stream_v7;
#[path = "../legacy/ffi/stream_v71.rs"]
mod stream_v71;
mod stream_v72;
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
pub use stream_v72::{
    H3BcReplayV72Result, H3BcV72ChunkDst, H3BcV72Stream, H3BcV72StreamOpts, h3_bc_replay_v72_bytes,
    h3_bc_replay_v72_free, h3_bc_v72_stream_cancel, h3_bc_v72_stream_close, h3_bc_v72_stream_next,
    h3_bc_v72_stream_open,
};

#[cfg(all(test, target_pointer_width = "64"))]
mod abi_layout_tests {
    use std::mem::{align_of, offset_of, size_of};

    use super::*;
    use crate::mjai_serve::{H3MjaiOorasuMeta, H3MjaiPublicState};
    use crate::replay_v72::H3BcV72RawDecision;

    /// Guards exact LP64 `#[repr(C)]` struct sizes, alignments, and field offsets against the
    /// matching C++ `static_assert`s in `hydra3_cpp/include/hydra3/hydra3_bc.h`.
    #[test]
    fn repr_c_abi_layout_matches_hydra3_bc_h() {
        assert_eq!(size_of::<H3BcManifestSummary>(), 40);
        assert_eq!(align_of::<H3BcManifestSummary>(), 8);
        assert_eq!(offset_of!(H3BcManifestSummary, train_count), 0);
        assert_eq!(offset_of!(H3BcManifestSummary, val_count), 8);
        assert_eq!(offset_of!(H3BcManifestSummary, total_files), 16);
        assert_eq!(offset_of!(H3BcManifestSummary, skipped_non_mjai), 24);
        assert_eq!(offset_of!(H3BcManifestSummary, dupes_dropped), 32);

        assert_eq!(size_of::<H3BcChunkDst>(), 112);
        assert_eq!(align_of::<H3BcChunkDst>(), 8);
        assert_eq!(offset_of!(H3BcChunkDst, tokens_bf16), 0);
        assert_eq!(offset_of!(H3BcChunkDst, tokens_cap_u16), 8);
        assert_eq!(offset_of!(H3BcChunkDst, actions_i8), 16);
        assert_eq!(offset_of!(H3BcChunkDst, actions_cap_i8), 24);
        assert_eq!(offset_of!(H3BcChunkDst, offsets_u32), 32);
        assert_eq!(offset_of!(H3BcChunkDst, offsets_cap), 40);
        assert_eq!(offset_of!(H3BcChunkDst, legal_u8), 48);
        assert_eq!(offset_of!(H3BcChunkDst, legal_cap), 56);
        assert_eq!(offset_of!(H3BcChunkDst, chosen_u8), 64);
        assert_eq!(offset_of!(H3BcChunkDst, chosen_cap), 72);
        assert_eq!(offset_of!(H3BcChunkDst, targets_f32), 80);
        assert_eq!(offset_of!(H3BcChunkDst, targets_cap), 88);
        assert_eq!(offset_of!(H3BcChunkDst, forced_u8), 96);
        assert_eq!(offset_of!(H3BcChunkDst, forced_cap), 104);

        assert_eq!(size_of::<H3BcChunkMeta>(), 56);
        assert_eq!(align_of::<H3BcChunkMeta>(), 8);
        assert_eq!(offset_of!(H3BcChunkMeta, decisions), 0);
        assert_eq!(offset_of!(H3BcChunkMeta, action_rows), 8);
        assert_eq!(offset_of!(H3BcChunkMeta, games_completed), 16);
        assert_eq!(offset_of!(H3BcChunkMeta, games_skipped), 24);
        assert_eq!(offset_of!(H3BcChunkMeta, next_game_cursor), 32);
        assert_eq!(offset_of!(H3BcChunkMeta, next_decision_offset), 40);
        assert_eq!(offset_of!(H3BcChunkMeta, max_readout_tokens), 48);

        assert_eq!(size_of::<H3BcReplayResult>(), 112);
        assert_eq!(align_of::<H3BcReplayResult>(), 8);
        assert_eq!(offset_of!(H3BcReplayResult, tokens_bf16), 0);
        assert_eq!(offset_of!(H3BcReplayResult, tokens_len_u16), 8);
        assert_eq!(offset_of!(H3BcReplayResult, actions_i8), 16);
        assert_eq!(offset_of!(H3BcReplayResult, actions_len_i8), 24);
        assert_eq!(offset_of!(H3BcReplayResult, offsets_u32), 32);
        assert_eq!(offset_of!(H3BcReplayResult, legal_u8), 40);
        assert_eq!(offset_of!(H3BcReplayResult, chosen_u8), 48);
        assert_eq!(offset_of!(H3BcReplayResult, seats_u8), 56);
        assert_eq!(offset_of!(H3BcReplayResult, targets_f32), 64);
        assert_eq!(offset_of!(H3BcReplayResult, decisions), 72);
        assert_eq!(offset_of!(H3BcReplayResult, action_rows), 80);
        assert_eq!(offset_of!(H3BcReplayResult, scores), 88);
        assert_eq!(offset_of!(H3BcReplayResult, ranks), 104);
        assert_eq!(offset_of!(H3BcReplayResult, max_readout_tokens), 108);

        assert_eq!(size_of::<H3BcReplayV71Result>(), 152);
        assert_eq!(align_of::<H3BcReplayV71Result>(), 8);
        assert_eq!(offset_of!(H3BcReplayV71Result, tokens_bf16), 0);
        assert_eq!(offset_of!(H3BcReplayV71Result, tokens_len_u16), 8);
        assert_eq!(offset_of!(H3BcReplayV71Result, actions_i8), 16);
        assert_eq!(offset_of!(H3BcReplayV71Result, actions_len_i8), 24);
        assert_eq!(offset_of!(H3BcReplayV71Result, offsets_u32), 32);
        assert_eq!(offset_of!(H3BcReplayV71Result, legal_u8), 40);
        assert_eq!(offset_of!(H3BcReplayV71Result, chosen_u8), 48);
        assert_eq!(offset_of!(H3BcReplayV71Result, seats_u8), 56);
        assert_eq!(offset_of!(H3BcReplayV71Result, targets_f32), 64);
        assert_eq!(offset_of!(H3BcReplayV71Result, b1_owner_u8), 72);
        assert_eq!(offset_of!(H3BcReplayV71Result, b2a_tenpai_u8), 80);
        assert_eq!(offset_of!(H3BcReplayV71Result, b2b_waits_u64), 88);
        assert_eq!(offset_of!(H3BcReplayV71Result, b3_delta_f32), 96);
        assert_eq!(offset_of!(H3BcReplayV71Result, b3_outcome_u8), 104);
        assert_eq!(offset_of!(H3BcReplayV71Result, decisions), 112);
        assert_eq!(offset_of!(H3BcReplayV71Result, action_rows), 120);
        assert_eq!(offset_of!(H3BcReplayV71Result, scores), 128);
        assert_eq!(offset_of!(H3BcReplayV71Result, ranks), 144);

        assert_eq!(size_of::<H3MjaiOorasuMeta>(), 52);
        assert_eq!(align_of::<H3MjaiOorasuMeta>(), 4);
        assert_eq!(offset_of!(H3MjaiOorasuMeta, valid), 0);
        assert_eq!(offset_of!(H3MjaiOorasuMeta, ron_target_seat), 11);
        assert_eq!(offset_of!(H3MjaiOorasuMeta, init_wind4), 12);
        assert_eq!(offset_of!(H3MjaiOorasuMeta, scores4), 16);
        assert_eq!(offset_of!(H3MjaiOorasuMeta, ron_pts), 32);
        assert_eq!(offset_of!(H3MjaiOorasuMeta, ron_pts_ura1), 36);
        assert_eq!(offset_of!(H3MjaiOorasuMeta, tsumo_basic_pts), 40);
        assert_eq!(offset_of!(H3MjaiOorasuMeta, tsumo_basic_ura1), 44);
        assert_eq!(offset_of!(H3MjaiOorasuMeta, win_han), 48);
        assert_eq!(offset_of!(H3MjaiOorasuMeta, win_fu), 49);
        assert_eq!(offset_of!(H3MjaiOorasuMeta, win_yakuman), 50);
        assert_eq!(offset_of!(H3MjaiOorasuMeta, pad0), 51);

        assert_eq!(size_of::<H3MjaiPublicState>(), 940);
        assert_eq!(align_of::<H3MjaiPublicState>(), 4);
        assert_eq!(offset_of!(H3MjaiPublicState, scores), 0);
        assert_eq!(offset_of!(H3MjaiPublicState, river_pos), 16);
        assert_eq!(offset_of!(H3MjaiPublicState, riichi_pos), 208);
        assert_eq!(offset_of!(H3MjaiPublicState, meld_call_pos), 216);
        assert_eq!(offset_of!(H3MjaiPublicState, valid), 248);
        assert_eq!(offset_of!(H3MjaiPublicState, dora), 256);
        assert_eq!(offset_of!(H3MjaiPublicState, last_draw), 261);
        assert_eq!(offset_of!(H3MjaiPublicState, kan_declared), 264);
        assert_eq!(offset_of!(H3MjaiPublicState, init_wind), 267);
        assert_eq!(offset_of!(H3MjaiPublicState, seat_wind), 271);
        assert_eq!(offset_of!(H3MjaiPublicState, riichi_declared), 275);
        assert_eq!(offset_of!(H3MjaiPublicState, riichi_accepted), 279);
        assert_eq!(offset_of!(H3MjaiPublicState, double_riichi), 283);
        assert_eq!(offset_of!(H3MjaiPublicState, ippatsu), 287);
        assert_eq!(offset_of!(H3MjaiPublicState, furiten_by_discard), 291);
        assert_eq!(offset_of!(H3MjaiPublicState, furiten_by_pass), 295);
        assert_eq!(offset_of!(H3MjaiPublicState, n_kan), 299);
        assert_eq!(offset_of!(H3MjaiPublicState, hero_hand_with_red), 303);
        assert_eq!(offset_of!(H3MjaiPublicState, river_len), 340);
        assert_eq!(offset_of!(H3MjaiPublicState, river_tile37), 344);
        assert_eq!(offset_of!(H3MjaiPublicState, river_flags), 440);
        assert_eq!(offset_of!(H3MjaiPublicState, meld_len), 536);
        assert_eq!(offset_of!(H3MjaiPublicState, meld_kind), 540);
        assert_eq!(offset_of!(H3MjaiPublicState, meld_faces), 556);
        assert_eq!(offset_of!(H3MjaiPublicState, meld_red), 620);
        assert_eq!(offset_of!(H3MjaiPublicState, meld_called_slot), 684);
        assert_eq!(offset_of!(H3MjaiPublicState, meld_source_abs), 700);
        assert_eq!(offset_of!(H3MjaiPublicState, pon_count), 716);
        assert_eq!(offset_of!(H3MjaiPublicState, legal_mask), 852);

        assert_eq!(size_of::<H3BcV71StreamOpts>(), 120);
        assert_eq!(align_of::<H3BcV71StreamOpts>(), 8);
        assert_eq!(offset_of!(H3BcV71StreamOpts, use_val), 0);
        assert_eq!(offset_of!(H3BcV71StreamOpts, chunk_decisions), 8);
        assert_eq!(offset_of!(H3BcV71StreamOpts, max_action_rows), 16);
        assert_eq!(offset_of!(H3BcV71StreamOpts, num_workers), 24);
        assert_eq!(offset_of!(H3BcV71StreamOpts, start_game), 32);
        assert_eq!(offset_of!(H3BcV71StreamOpts, start_decision), 40);
        assert_eq!(offset_of!(H3BcV71StreamOpts, has_shuffle_seed), 48);
        assert_eq!(offset_of!(H3BcV71StreamOpts, shuffle_seed), 56);
        assert_eq!(offset_of!(H3BcV71StreamOpts, reservoir_decisions), 64);
        assert_eq!(offset_of!(H3BcV71StreamOpts, augment_mode), 72);
        assert_eq!(offset_of!(H3BcV71StreamOpts, grp_lambda_mc), 76);
        assert_eq!(offset_of!(H3BcV71StreamOpts, assets_dir_or_null), 80);
        assert_eq!(offset_of!(H3BcV71StreamOpts, grp_weights_path_or_null), 88);
        assert_eq!(
            offset_of!(H3BcV71StreamOpts, player_weights_path_or_null),
            96
        );
        assert_eq!(offset_of!(H3BcV71StreamOpts, actor_weight_min), 104);
        assert_eq!(offset_of!(H3BcV71StreamOpts, actor_weight_max), 108);
        assert_eq!(offset_of!(H3BcV71StreamOpts, critic_subsample_kyoku), 112);

        assert_eq!(size_of::<H3BcV71ChunkDst>(), 224);
        assert_eq!(align_of::<H3BcV71ChunkDst>(), 8);
        assert_eq!(offset_of!(H3BcV71ChunkDst, tokens_bf16), 0);
        assert_eq!(offset_of!(H3BcV71ChunkDst, tokens_cap_u16), 8);
        assert_eq!(offset_of!(H3BcV71ChunkDst, actions_i8), 16);
        assert_eq!(offset_of!(H3BcV71ChunkDst, actions_cap_i8), 24);
        assert_eq!(offset_of!(H3BcV71ChunkDst, offsets_u32), 32);
        assert_eq!(offset_of!(H3BcV71ChunkDst, offsets_cap), 40);
        assert_eq!(offset_of!(H3BcV71ChunkDst, legal_u8), 48);
        assert_eq!(offset_of!(H3BcV71ChunkDst, legal_cap), 56);
        assert_eq!(offset_of!(H3BcV71ChunkDst, chosen_u8), 64);
        assert_eq!(offset_of!(H3BcV71ChunkDst, chosen_cap), 72);
        assert_eq!(offset_of!(H3BcV71ChunkDst, soft_target4_f32), 80);
        assert_eq!(offset_of!(H3BcV71ChunkDst, soft_target4_cap), 88);
        assert_eq!(offset_of!(H3BcV71ChunkDst, final_rank_u8), 96);
        assert_eq!(offset_of!(H3BcV71ChunkDst, final_rank_cap), 104);
        assert_eq!(offset_of!(H3BcV71ChunkDst, actor_weight_f32), 112);
        assert_eq!(offset_of!(H3BcV71ChunkDst, actor_weight_cap), 120);
        assert_eq!(offset_of!(H3BcV71ChunkDst, forced_u8), 128);
        assert_eq!(offset_of!(H3BcV71ChunkDst, forced_cap), 136);
        assert_eq!(offset_of!(H3BcV71ChunkDst, b1_owner_u8), 144);
        assert_eq!(offset_of!(H3BcV71ChunkDst, b1_owner_cap), 152);
        assert_eq!(offset_of!(H3BcV71ChunkDst, b2a_tenpai_u8), 160);
        assert_eq!(offset_of!(H3BcV71ChunkDst, b2a_tenpai_cap), 168);
        assert_eq!(offset_of!(H3BcV71ChunkDst, b2b_waits_u64), 176);
        assert_eq!(offset_of!(H3BcV71ChunkDst, b2b_waits_cap), 184);
        assert_eq!(offset_of!(H3BcV71ChunkDst, b3_delta_f32), 192);
        assert_eq!(offset_of!(H3BcV71ChunkDst, b3_delta_cap), 200);
        assert_eq!(offset_of!(H3BcV71ChunkDst, b3_outcome_u8), 208);
        assert_eq!(offset_of!(H3BcV71ChunkDst, b3_outcome_cap), 216);

        assert_eq!(size_of::<H3BcV72RawDecision>(), 1168);
        assert_eq!(align_of::<H3BcV72RawDecision>(), 4);
        assert_eq!(offset_of!(H3BcV72RawDecision, r#pub), 0);
        assert_eq!(offset_of!(H3BcV72RawDecision, all_hands_with_red), 940);
        assert_eq!(offset_of!(H3BcV72RawDecision, pon_pos), 1088);
        assert_eq!(offset_of!(H3BcV72RawDecision, pon_has_red), 1120);
        assert_eq!(offset_of!(H3BcV72RawDecision, term_ranks4), 1136);
        assert_eq!(offset_of!(H3BcV72RawDecision, chosen_action_id), 1140);
        assert_eq!(offset_of!(H3BcV72RawDecision, forced), 1141);
        assert_eq!(offset_of!(H3BcV72RawDecision, critic_keep), 1142);
        assert_eq!(offset_of!(H3BcV72RawDecision, pad0), 1143);
        assert_eq!(offset_of!(H3BcV72RawDecision, kyoku_delta_pts), 1144);
        assert_eq!(offset_of!(H3BcV72RawDecision, actor_weight), 1148);
        assert_eq!(offset_of!(H3BcV72RawDecision, final_scores4), 1152);

        assert_eq!(size_of::<H3BcV72StreamOpts>(), 88);
        assert_eq!(align_of::<H3BcV72StreamOpts>(), 8);
        assert_eq!(offset_of!(H3BcV72StreamOpts, use_val), 0);
        assert_eq!(offset_of!(H3BcV72StreamOpts, chunk_decisions), 8);
        assert_eq!(offset_of!(H3BcV72StreamOpts, num_workers), 16);
        assert_eq!(offset_of!(H3BcV72StreamOpts, start_game), 24);
        assert_eq!(offset_of!(H3BcV72StreamOpts, start_decision), 32);
        assert_eq!(offset_of!(H3BcV72StreamOpts, has_shuffle_seed), 40);
        assert_eq!(offset_of!(H3BcV72StreamOpts, shuffle_seed), 48);
        assert_eq!(offset_of!(H3BcV72StreamOpts, reservoir_decisions), 56);
        assert_eq!(
            offset_of!(H3BcV72StreamOpts, player_weights_path_or_null),
            64
        );
        assert_eq!(offset_of!(H3BcV72StreamOpts, actor_weight_min), 72);
        assert_eq!(offset_of!(H3BcV72StreamOpts, actor_weight_max), 76);
        assert_eq!(offset_of!(H3BcV72StreamOpts, critic_subsample_kyoku), 80);
        assert_eq!(offset_of!(H3BcV72StreamOpts, augment_mode), 84);

        assert_eq!(size_of::<H3BcV72ChunkDst>(), 16);
        assert_eq!(align_of::<H3BcV72ChunkDst>(), 8);
        assert_eq!(offset_of!(H3BcV72ChunkDst, decisions), 0);
        assert_eq!(offset_of!(H3BcV72ChunkDst, decisions_cap), 8);

        assert_eq!(size_of::<H3BcReplayV72Result>(), 40);
        assert_eq!(align_of::<H3BcReplayV72Result>(), 8);
        assert_eq!(offset_of!(H3BcReplayV72Result, decisions), 0);
        assert_eq!(offset_of!(H3BcReplayV72Result, decisions_len), 8);
        assert_eq!(offset_of!(H3BcReplayV72Result, scores), 16);
        assert_eq!(offset_of!(H3BcReplayV72Result, ranks), 32);
    }
}
