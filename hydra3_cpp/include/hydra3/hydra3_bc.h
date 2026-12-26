#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct H3BcManifest H3BcManifest;
typedef struct H3BcStream H3BcStream;
typedef struct H3BcV71Stream H3BcV71Stream;
typedef struct H3MjaiSession H3MjaiSession;

typedef struct H3BcManifestSummary {
    size_t train_count;
    size_t val_count;
    size_t total_files;
    size_t skipped_non_mjai;
    size_t dupes_dropped;
} H3BcManifestSummary;

// Caller-owned destination buffers (typically cudaHostAlloc pinned host RAM).
// Directly matches Hydra3 compact GPU ArchiveGatherSrc layout:
//   tokens_bf16 : [cap_decisions * 39 * 48] uint16_t
//   actions_i8  : [cap_action_rows * 16]    int8_t
//   offsets_u32 : [cap_decisions]           uint32_t
//   legal_u8    : [cap_decisions]           uint8_t
//   chosen_u8   : [cap_decisions]           uint8_t
//   targets_f32 : [cap_decisions]           float
//   forced_u8   : [cap_decisions]           uint8_t, 1 when only one legal action exists, else 0
typedef struct H3BcChunkDst {
    uint16_t* tokens_bf16;
    size_t tokens_cap_u16;
    int8_t* actions_i8;
    size_t actions_cap_i8;
    uint32_t* offsets_u32;
    size_t offsets_cap;
    uint8_t* legal_u8;
    size_t legal_cap;
    uint8_t* chosen_u8;
    size_t chosen_cap;
    float* targets_f32;
    size_t targets_cap;
    uint8_t* forced_u8;
    size_t forced_cap;
} H3BcChunkDst;

typedef struct H3BcChunkMeta {
    size_t decisions;
    size_t action_rows;
    size_t games_completed;
    size_t games_skipped;
    size_t next_game_cursor;
    size_t next_decision_offset;
    uint8_t max_readout_tokens;
} H3BcChunkMeta;

typedef struct H3BcReplayResult {
    uint16_t* tokens_bf16;
    size_t tokens_len_u16;
    int8_t* actions_i8;
    size_t actions_len_i8;
    uint32_t* offsets_u32;
    uint8_t* legal_u8;
    uint8_t* chosen_u8;
    uint8_t* seats_u8;
    float* targets_f32;
    size_t decisions;
    size_t action_rows;
    int32_t scores[4];
    uint8_t ranks[4];
    uint8_t max_readout_tokens;
} H3BcReplayResult;

typedef struct H3BcReplayV71Result {
    uint16_t* tokens_bf16;
    size_t tokens_len_u16;
    int8_t* actions_i8;
    size_t actions_len_i8;
    uint32_t* offsets_u32;
    uint8_t* legal_u8;
    uint8_t* chosen_u8;
    uint8_t* seats_u8;
    float* targets_f32;
    uint8_t* b1_owner_u8;
    uint8_t* b2a_tenpai_u8;
    uint64_t* b2b_waits_u64;
    float* b3_delta_f32;
    uint8_t* b3_outcome_u8;
    size_t decisions;
    size_t action_rows;
    int32_t scores[4];
    uint8_t ranks[4];
} H3BcReplayV71Result;

// 1. Index or load a deduplicated shuffled MJAI corpus manifest. Returns NULL on error.
H3BcManifest* h3_bc_index_corpus(
    const char* root_dir,
    uint64_t seed,
    size_t val_games,
    const char* manifest_path_or_null,
    H3BcManifestSummary* summary_out
);

H3BcManifest* h3_bc_index_corpus_filtered(
    const char* root_dir,
    uint64_t seed,
    size_t val_games,
    const char* manifest_path_or_null,
    const char* allow_dirs_csv_or_null,
    const char* val_dirs_csv_or_null,
    int tenhou_00a9_only,
    H3BcManifestSummary* summary_out
);

// 2. Free a manifest returned by h3_bc_index_corpus.
void h3_bc_manifest_free(H3BcManifest* manifest);

// 3. Open a multi-core background producer over the train split (use_val is 0) or
//    the validation split (use_val is nonzero). Pass a nonzero has_shuffle_seed to
//    re-shuffle the split deterministically with shuffle_seed.
H3BcStream* h3_bc_stream_open(
    const H3BcManifest* manifest,
    int use_val,
    size_t chunk_decisions,
    size_t max_action_rows,
    size_t num_workers,
    size_t start_game,
    size_t start_decision,
    int has_shuffle_seed,
    uint64_t shuffle_seed
);

// 4. Receive next chunk into caller-owned buffers.
//    Returns 1 if a chunk was filled, 0 on clean EOF, -1 on error (see h3_bc_last_error).
int h3_bc_stream_next(H3BcStream* stream, const H3BcChunkDst* dst, H3BcChunkMeta* meta_out);

// 5. Signal background producer to stop early (safe across threads).
void h3_bc_stream_cancel(H3BcStream* stream);

// 6. Stop, join producer thread, and free stream.
void h3_bc_stream_close(H3BcStream* stream);

// 7. Replay raw (or .gz/.zst compressed) MJAI bytes directly. Returns 0 on ok, -1 on error.
int h3_bc_replay_bytes(const uint8_t* raw, size_t raw_len, H3BcReplayResult* out);

// 8. Free buffers allocated by h3_bc_replay_bytes.
void h3_bc_replay_free(H3BcReplayResult* res);

// 8b. Replay raw (or .gz/.zst compressed) MJAI bytes directly into Hydra3 v7.1
//     [39, 64] BF16 tokens, fused-Riichi [K, 16] i8 descriptors (0..124), and B1/B2/B3 targets.
int h3_bc_replay_v71_bytes(
    const uint8_t* raw,
    size_t raw_len,
    const char* assets_dir_or_null,
    H3BcReplayV71Result* out
);

// 8c. Free buffers allocated by h3_bc_replay_v71_bytes.
void h3_bc_replay_v71_free(H3BcReplayV71Result* res);

// 9. Thread-local last error message (NUL-terminated, valid until next h3_bc_* call on thread).
const char* h3_bc_last_error(void);

// 10. Stateful zero-leakage live MJAI session pool for `hydra3 mjai-serve`.
//     Tracks only the focal `player_id`'s private hand plus public table state.
H3MjaiSession* h3_mjai_session_new(void);
H3MjaiSession* h3_mjai_session_new_v71(const char* assets_dir_or_null);
void h3_mjai_session_free(H3MjaiSession* s);
int h3_mjai_session_reset_game(H3MjaiSession* s, uint32_t slot, uint8_t player_id);
int h3_mjai_session_encode(
    H3MjaiSession* s,
    uint32_t slot,
    const char* events_json,
    size_t events_len,
    uint16_t* tokens_bf16_out,
    int8_t* actions_i8_out,
    size_t actions_cap_rows,
    uint8_t* legal_count_out,
    uint8_t* action_ids_out
);

typedef struct H3MjaiOorasuMeta {
    uint8_t valid;
    uint8_t is_all_last;
    uint8_t seat;
    uint8_t dealer;
    uint8_t round_num;
    uint8_t kyotaku;
    uint8_t honba;
    uint8_t live_wall;
    uint8_t riichi_accepted;
    uint8_t can_ron;
    uint8_t can_tsumo;
    uint8_t ron_target_seat;
    uint8_t init_wind4[4];
    int32_t scores4[4];
    int32_t ron_pts;
    int32_t ron_pts_ura1;
    int32_t tsumo_basic_pts;
    int32_t tsumo_basic_ura1;
    uint8_t win_han;
    uint8_t win_fu;
    uint8_t win_yakuman;
    uint8_t pad0;
} H3MjaiOorasuMeta;

int h3_mjai_session_format_action(
    H3MjaiSession* s,
    uint32_t slot,
    uint8_t action_id,
    char* json_buf_out,
    size_t json_buf_cap,
    size_t* json_len_out
);
int h3_mjai_session_oorasu_meta(const H3MjaiSession* s, uint32_t slot, H3MjaiOorasuMeta* meta_out);

typedef struct H3MjaiPublicState {
    int32_t scores[4];
    uint16_t river_pos[4][24];
    uint16_t riichi_pos[4];
    uint16_t meld_call_pos[4][4];
    uint8_t valid;
    uint8_t seat;
    uint8_t round_index;
    uint8_t dealer;
    uint8_t honba;
    uint8_t kyotaku;
    uint8_t live_wall;
    uint8_t dora_len;
    int8_t dora[5];
    int8_t last_draw;
    int8_t last_player;
    int8_t target_tile;
    uint8_t kan_declared;
    uint8_t is_after_kan;
    uint8_t is_chankan;
    uint8_t init_wind[4];
    uint8_t seat_wind[4];
    uint8_t riichi_declared[4];
    uint8_t riichi_accepted[4];
    uint8_t double_riichi[4];
    uint8_t ippatsu[4];
    uint8_t furiten_by_discard[4];
    uint8_t furiten_by_pass[4];
    uint8_t n_kan[4];
    uint8_t hero_hand_with_red[37];
    uint8_t river_len[4];
    uint8_t river_tile37[4][24];
    uint8_t river_flags[4][24];
    uint8_t meld_len[4];
    uint8_t meld_kind[4][4];
    uint8_t meld_faces[4][4][4];
    uint8_t meld_red[4][4][4];
    int8_t meld_called_slot[4][4];
    uint8_t meld_source_abs[4][4];
    uint8_t pon_count[4][34];
    uint8_t legal_mask[87];
} H3MjaiPublicState;

int h3_mjai_session_feed(
    H3MjaiSession* s,
    uint32_t slot,
    const char* events_json,
    size_t events_len
);
int h3_mjai_session_public_state(
    const H3MjaiSession* s,
    uint32_t slot,
    H3MjaiPublicState* state_out
);

// 11. Hydra3 v7.1 BC streamer with rolling cross-game reservoir shuffle, exact m<->p
//     symmetry augmentation, Rao-Blackwellized GRP 4-class soft targets, EB player
//     weights, and B1/B2/B3 belief targets.
typedef struct H3BcV71StreamOpts {
    int use_val;
    size_t chunk_decisions;
    size_t max_action_rows;
    size_t num_workers;
    size_t start_game;
    size_t start_decision;
    int has_shuffle_seed;
    uint64_t shuffle_seed;
    size_t reservoir_decisions;
    int augment_mode;
    float grp_lambda_mc;
    const char* assets_dir_or_null;
    const char* grp_weights_path_or_null;
    const char* player_weights_path_or_null;
    float actor_weight_min;
    float actor_weight_max;
    int critic_subsample_kyoku;
} H3BcV71StreamOpts;

typedef struct H3BcV71ChunkDst {
    uint16_t* tokens_bf16;
    size_t tokens_cap_u16;
    int8_t* actions_i8;
    size_t actions_cap_i8;
    uint32_t* offsets_u32;
    size_t offsets_cap;
    uint8_t* legal_u8;
    size_t legal_cap;
    uint8_t* chosen_u8;
    size_t chosen_cap;
    float* soft_target4_f32;
    size_t soft_target4_cap;
    uint8_t* final_rank_u8;
    size_t final_rank_cap;
    float* actor_weight_f32;
    size_t actor_weight_cap;
    uint8_t* forced_u8;
    size_t forced_cap;
    uint8_t* b1_owner_u8;
    size_t b1_owner_cap;
    uint8_t* b2a_tenpai_u8;
    size_t b2a_tenpai_cap;
    uint64_t* b2b_waits_u64;
    size_t b2b_waits_cap;
    float* b3_delta_f32;
    size_t b3_delta_cap;
    uint8_t* b3_outcome_u8;
    size_t b3_outcome_cap;
} H3BcV71ChunkDst;

H3BcV71Stream* h3_bc_v71_stream_open(const H3BcManifest* manifest, const H3BcV71StreamOpts* opts);

// Receive the next slice of v7.1 decisions into caller-owned destination buffers.
// Returns 1 if a slice was filled, 0 on clean EOF, -1 on error (see h3_bc_last_error).
//
// Checkpoint cursor contract (`meta_out->next_game_cursor`, `meta_out->next_decision_offset`):
//   - When `dst` capacities are smaller than an internally buffered chunk (`opts.chunk_decisions`),
//     the chunk is split across carryover calls. Non-final carryover slices report
//     `games_completed == 0` while `next_game_cursor` and `next_decision_offset` already reflect
//     the end of the whole buffered chunk (and under reservoir shuffling, decisions inside one
//     chunk interleave many games so no exact mid-chunk scalar cursor exists).
//   - Callers saving resumable checkpoints MUST commit cursors only on full chunk boundaries
//     (`games_completed > 0`, or when `dst` capacities satisfy `cap_dec >= opts.chunk_decisions`
//     and `cap_act_rows >= opts.max_action_rows` so each chunk completes in a single call).
int h3_bc_v71_stream_next(
    H3BcV71Stream* stream,
    const H3BcV71ChunkDst* dst,
    H3BcChunkMeta* meta_out
);
void h3_bc_v71_stream_cancel(H3BcV71Stream* stream);
void h3_bc_v71_stream_close(H3BcV71Stream* stream);

// Pure test hook: apply exact m<->p suit swap in-place to a single v7.1 decision.
int h3_bc_v71_augment_mp_swap_test(
    uint16_t* tokens_bf16,
    int8_t* actions_i8,
    size_t legal_count,
    uint8_t* b1_owner_u8,
    uint64_t* b2b_waits_u64
);

// 12. Hydra3 v7.2/v7.3 raw omniscient state streamer for GPU-encoded wire_version=7 BC.
//     Reuses index/decompress/reservoir/4p replay without v7.1 wire or shanten encoding so
//     mahcu::CudaBatch::encode_packet_v72_dense_async guarantees bit-exact train-vs-eval parity.
typedef struct H3BcV72Stream H3BcV72Stream;

typedef struct H3BcV72RawDecision {
    H3MjaiPublicState pub;
    uint8_t all_hands_with_red[4][37];
    int16_t pon_pos[4][4];
    uint8_t pon_has_red[4][4];
    uint8_t term_ranks4[4];
    uint8_t chosen_action_id;
    uint8_t forced;
    uint8_t critic_keep;
    uint8_t pad0;
    int32_t kyoku_delta_pts;
    float actor_weight;
    int32_t final_scores4[4];
} H3BcV72RawDecision;

typedef struct H3BcV72StreamOpts {
    int use_val;
    size_t chunk_decisions;
    size_t num_workers;
    size_t start_game;
    size_t start_decision;
    int has_shuffle_seed;
    uint64_t shuffle_seed;
    size_t reservoir_decisions;
    const char* player_weights_path_or_null;
    float actor_weight_min;
    float actor_weight_max;
    int critic_subsample_kyoku;
    // 0=off, 1=MpOnly (2x m<->p), 2=RyuuiisouGuardedS3 (6x S3 when max_green < 6, else MpOnly).
    int32_t augment_mode;
} H3BcV72StreamOpts;

typedef struct H3BcV72ChunkDst {
    H3BcV72RawDecision* decisions;
    size_t decisions_cap;
} H3BcV72ChunkDst;

typedef struct H3BcReplayV72Result {
    H3BcV72RawDecision* decisions;
    size_t decisions_len;
    int32_t scores[4];
    uint8_t ranks[4];
} H3BcReplayV72Result;

H3BcV72Stream* h3_bc_v72_stream_open(const H3BcManifest* manifest, const H3BcV72StreamOpts* opts);
int h3_bc_v72_stream_next(
    H3BcV72Stream* stream,
    const H3BcV72ChunkDst* dst,
    H3BcChunkMeta* meta_out
);
void h3_bc_v72_stream_cancel(H3BcV72Stream* stream);
void h3_bc_v72_stream_close(H3BcV72Stream* stream);

int h3_bc_replay_v72_bytes(const uint8_t* mjai_bytes, size_t mjai_len, H3BcReplayV72Result* out);
void h3_bc_replay_v72_free(H3BcReplayV72Result* r);

#ifdef __cplusplus
}

// Compile-time LP64 ABI layout parity guards paired with `abi_layout_tests` in
// `native/bc/src/ffi/mod.rs`. Catches silent field reordering or alignment drift across the
// C++ <-> Rust `#[repr(C)]` FFI boundary.
#if defined(__LP64__) || defined(_LP64)
static_assert(sizeof(H3BcManifestSummary) == 40U);
static_assert(alignof(H3BcManifestSummary) == 8U);
static_assert(offsetof(H3BcManifestSummary, train_count) == 0U);
static_assert(offsetof(H3BcManifestSummary, dupes_dropped) == 32U);

static_assert(sizeof(H3BcChunkDst) == 112U);
static_assert(alignof(H3BcChunkDst) == 8U);
static_assert(offsetof(H3BcChunkDst, tokens_bf16) == 0U);
static_assert(offsetof(H3BcChunkDst, forced_cap) == 104U);

static_assert(sizeof(H3BcChunkMeta) == 56U);
static_assert(alignof(H3BcChunkMeta) == 8U);
static_assert(offsetof(H3BcChunkMeta, decisions) == 0U);
static_assert(offsetof(H3BcChunkMeta, next_decision_offset) == 40U);
static_assert(offsetof(H3BcChunkMeta, max_readout_tokens) == 48U);

static_assert(sizeof(H3BcReplayResult) == 112U);
static_assert(alignof(H3BcReplayResult) == 8U);
static_assert(offsetof(H3BcReplayResult, targets_f32) == 64U);
static_assert(offsetof(H3BcReplayResult, scores) == 88U);
static_assert(offsetof(H3BcReplayResult, ranks) == 104U);
static_assert(offsetof(H3BcReplayResult, max_readout_tokens) == 108U);

static_assert(sizeof(H3BcReplayV71Result) == 152U);
static_assert(alignof(H3BcReplayV71Result) == 8U);
static_assert(offsetof(H3BcReplayV71Result, b1_owner_u8) == 72U);
static_assert(offsetof(H3BcReplayV71Result, b2b_waits_u64) == 88U);
static_assert(offsetof(H3BcReplayV71Result, decisions) == 112U);
static_assert(offsetof(H3BcReplayV71Result, scores) == 128U);
static_assert(offsetof(H3BcReplayV71Result, ranks) == 144U);

static_assert(sizeof(H3MjaiOorasuMeta) == 52U);
static_assert(alignof(H3MjaiOorasuMeta) == 4U);
static_assert(offsetof(H3MjaiOorasuMeta, valid) == 0U);
static_assert(offsetof(H3MjaiOorasuMeta, init_wind4) == 12U);
static_assert(offsetof(H3MjaiOorasuMeta, scores4) == 16U);
static_assert(offsetof(H3MjaiOorasuMeta, ron_pts) == 32U);
static_assert(offsetof(H3MjaiOorasuMeta, win_han) == 48U);
static_assert(offsetof(H3MjaiOorasuMeta, pad0) == 51U);

static_assert(sizeof(H3MjaiPublicState) == 940U);
static_assert(alignof(H3MjaiPublicState) == 4U);
static_assert(offsetof(H3MjaiPublicState, scores) == 0U);
static_assert(offsetof(H3MjaiPublicState, river_pos) == 16U);
static_assert(offsetof(H3MjaiPublicState, riichi_pos) == 208U);
static_assert(offsetof(H3MjaiPublicState, meld_call_pos) == 216U);
static_assert(offsetof(H3MjaiPublicState, valid) == 248U);
static_assert(offsetof(H3MjaiPublicState, dora) == 256U);
static_assert(offsetof(H3MjaiPublicState, hero_hand_with_red) == 303U);
static_assert(offsetof(H3MjaiPublicState, river_tile37) == 344U);
static_assert(offsetof(H3MjaiPublicState, river_flags) == 440U);
static_assert(offsetof(H3MjaiPublicState, meld_len) == 536U);
static_assert(offsetof(H3MjaiPublicState, meld_faces) == 556U);
static_assert(offsetof(H3MjaiPublicState, meld_red) == 620U);
static_assert(offsetof(H3MjaiPublicState, meld_called_slot) == 684U);
static_assert(offsetof(H3MjaiPublicState, pon_count) == 716U);
static_assert(offsetof(H3MjaiPublicState, legal_mask) == 852U);

static_assert(sizeof(H3BcV71StreamOpts) == 120U);
static_assert(alignof(H3BcV71StreamOpts) == 8U);
static_assert(offsetof(H3BcV71StreamOpts, use_val) == 0U);
static_assert(offsetof(H3BcV71StreamOpts, chunk_decisions) == 8U);
static_assert(offsetof(H3BcV71StreamOpts, has_shuffle_seed) == 48U);
static_assert(offsetof(H3BcV71StreamOpts, shuffle_seed) == 56U);
static_assert(offsetof(H3BcV71StreamOpts, augment_mode) == 72U);
static_assert(offsetof(H3BcV71StreamOpts, grp_lambda_mc) == 76U);
static_assert(offsetof(H3BcV71StreamOpts, assets_dir_or_null) == 80U);
static_assert(offsetof(H3BcV71StreamOpts, actor_weight_min) == 104U);
static_assert(offsetof(H3BcV71StreamOpts, critic_subsample_kyoku) == 112U);

static_assert(sizeof(H3BcV71ChunkDst) == 224U);
static_assert(alignof(H3BcV71ChunkDst) == 8U);
static_assert(offsetof(H3BcV71ChunkDst, tokens_bf16) == 0U);
static_assert(offsetof(H3BcV71ChunkDst, soft_target4_f32) == 80U);
static_assert(offsetof(H3BcV71ChunkDst, b1_owner_u8) == 144U);
static_assert(offsetof(H3BcV71ChunkDst, b2b_waits_u64) == 176U);
static_assert(offsetof(H3BcV71ChunkDst, b3_outcome_cap) == 216U);

static_assert(sizeof(H3BcV72RawDecision) == 1168U);
static_assert(alignof(H3BcV72RawDecision) == 4U);
static_assert(offsetof(H3BcV72RawDecision, pub) == 0U);
static_assert(offsetof(H3BcV72RawDecision, all_hands_with_red) == 940U);
static_assert(offsetof(H3BcV72RawDecision, pon_pos) == 1088U);
static_assert(offsetof(H3BcV72RawDecision, pon_has_red) == 1120U);
static_assert(offsetof(H3BcV72RawDecision, term_ranks4) == 1136U);
static_assert(offsetof(H3BcV72RawDecision, chosen_action_id) == 1140U);
static_assert(offsetof(H3BcV72RawDecision, forced) == 1141U);
static_assert(offsetof(H3BcV72RawDecision, critic_keep) == 1142U);
static_assert(offsetof(H3BcV72RawDecision, kyoku_delta_pts) == 1144U);
static_assert(offsetof(H3BcV72RawDecision, actor_weight) == 1148U);
static_assert(offsetof(H3BcV72RawDecision, final_scores4) == 1152U);

static_assert(sizeof(H3BcV72StreamOpts) == 88U);
static_assert(alignof(H3BcV72StreamOpts) == 8U);
static_assert(offsetof(H3BcV72StreamOpts, use_val) == 0U);
static_assert(offsetof(H3BcV72StreamOpts, chunk_decisions) == 8U);
static_assert(offsetof(H3BcV72StreamOpts, has_shuffle_seed) == 40U);
static_assert(offsetof(H3BcV72StreamOpts, shuffle_seed) == 48U);
static_assert(offsetof(H3BcV72StreamOpts, reservoir_decisions) == 56U);
static_assert(offsetof(H3BcV72StreamOpts, player_weights_path_or_null) == 64U);
static_assert(offsetof(H3BcV72StreamOpts, actor_weight_min) == 72U);
static_assert(offsetof(H3BcV72StreamOpts, actor_weight_max) == 76U);
static_assert(offsetof(H3BcV72StreamOpts, critic_subsample_kyoku) == 80U);
static_assert(offsetof(H3BcV72StreamOpts, augment_mode) == 84U);

static_assert(sizeof(H3BcV72ChunkDst) == 16U);
static_assert(alignof(H3BcV72ChunkDst) == 8U);
static_assert(offsetof(H3BcV72ChunkDst, decisions) == 0U);
static_assert(offsetof(H3BcV72ChunkDst, decisions_cap) == 8U);

static_assert(sizeof(H3BcReplayV72Result) == 40U);
static_assert(alignof(H3BcReplayV72Result) == 8U);
static_assert(offsetof(H3BcReplayV72Result, decisions) == 0U);
static_assert(offsetof(H3BcReplayV72Result, decisions_len) == 8U);
static_assert(offsetof(H3BcReplayV72Result, scores) == 16U);
static_assert(offsetof(H3BcReplayV72Result, ranks) == 32U);
#endif
#endif
