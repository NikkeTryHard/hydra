#pragma once

namespace hydra3::tpu_host {

using namespace mahcu;

struct FlatPartBuffer {
    FlatPartLayout layout{};
    AlignedSlab<u32> flat_u32;
    AlignedSlab<i32> maj_gids;
    AlignedSlab<i32> min_gids;
    int dirty_maj = 0;
    int dirty_min = 0;
    int last_n_maj = 0;
    int last_n_min = 0;
    int last_n_alive = 0;
    bool last_overflow = false;

    void init(
        int b_maj,
        int b_min,
        int wire_version = kWireVersionV72,
        bool packed_tok_pub = false
    ) {
        layout = compute_flat_part_layout(b_maj, b_min, wire_version, packed_tok_pub);
        flat_u32.allocate(layout.total_words);
        maj_gids.allocate(static_cast<std::size_t>(b_maj));
        min_gids.allocate(static_cast<std::size_t>(b_min));
        dirty_maj = 0;
        dirty_min = 0;
        last_n_maj = 0;
        last_n_min = 0;
        last_n_alive = 0;
        last_overflow = false;
    }
};

struct FlatPart4Buffer {
    FlatPart4Layout layout{};
    AlignedSlab<u32> flat_u32;
    AlignedSlab<i32> gids[4];
    AlignedSlab<i32> counts;
    int dirty[4] = {0, 0, 0, 0};
    int last_counts[4] = {0, 0, 0, 0};
    int last_n_alive = 0;
    bool last_overflow = false;

    void init(
        int b_h,
        int b_o0,
        int b_o1,
        int b_o2,
        int wire_version = kWireVersionV72,
        bool packed_tok_pub = false
    ) {
        layout = compute_flat_part4_layout(b_h, b_o0, b_o1, b_o2, wire_version, packed_tok_pub);
        flat_u32.allocate(layout.total_words);
        counts.allocate(4U);
        for (int k = 0; k < 4; ++k) {
            const auto bk = static_cast<std::size_t>(layout.b[k]);
            gids[k].allocate(bk);
            if (bk > 0U) {
                std::fill_n(gids[k].ptr, bk, -1);
            }
            dirty[k] = 0;
            last_counts[k] = 0;
        }
        last_n_alive = 0;
        last_overflow = false;
    }
};

struct RawKFlatBuffer {
    FlatRawKLayout layout{};
    AlignedSlab<u32> flat_u32;

    void ensure(
        int k_steps,
        int bc,
        int wire_version = kWireVersionV72,
        bool packed_tok_pub = false
    ) {
        const int wv = validate_wire_version(wire_version);
        validate_packed_tok_pub(wv, packed_tok_pub);
        if (layout.k_steps == k_steps && layout.bc == bc && layout.wire_version == wv &&
            layout.packed_tok_pub == packed_tok_pub && flat_u32.ptr != nullptr) {
            return;
        }
        layout = compute_flat_raw_k_layout(k_steps, bc, wv, packed_tok_pub);
        flat_u32.allocate(layout.total_words);
    }
};

// Zero-copy split-BF16 views into a 2-bucket FlatPartBuffer (BF16 prefix + u32 tail).
struct FlatPartSplitView {
    u16* bf16_u16 = nullptr;
    std::size_t bf16_u16_len = 0;
    u32* tail_u32 = nullptr;
    std::size_t tail_u32_len = 0;
    FlatPartBuffer* fb = nullptr;
};

// Zero-copy split-BF16 views into a 4-bucket FlatPart4Buffer (BF16 prefix + u32 tail).
struct FlatPart4SplitView {
    u16* bf16_u16 = nullptr;
    std::size_t bf16_u16_len = 0;
    u32* tail_u32 = nullptr;
    std::size_t tail_u32_len = 0;
    FlatPart4Buffer* fb = nullptr;
};

// Staging descriptor for fused single-barrier pack/step + raw-K staging into raw_k_bufs_.
struct RawKStageSpec {
    int buf_slot = -1;
    int tick_in_k = 0;
    int k_steps = 0;
    bool skip_belief_targets = false;
};

// Options bundle for fused step_encode_and_pack_flat_* calls.
struct StepEncodeOpts {
    bool encode_priv = true;
    bool auto_reset = true;
    bool skip_compact = true;
    bool stop_at_kyoku = false;
    bool compute_aivat = true;
    bool encode_belief = true;
    bool ch_local_input = false;
};

// Extended per-step telemetry layout (26 x uint32):
//   [0..9]  = exact mirror of CohortBuffers::step_stats_u32
//   [10]    = post-step ev_trunc_cnt (count of lanes with event_lens[g] >= max_events)
//   [11..25]= exact 1-player Hero step/kyoku/terminal outcomes (using pre-step hero_seat_mask)
inline constexpr std::size_t kStepStatsExtCount = 26U;
inline constexpr int kStepStatCallOpp = 0;
inline constexpr int kStepStatCallCh = 1;
inline constexpr int kStepStatRiichiOpp = 2;
inline constexpr int kStepStatRiichiCh = 3;
inline constexpr int kStepStatWinLegal = 4;
inline constexpr int kStepStatWinCh = 5;
inline constexpr int kStepStatRon = 6;
inline constexpr int kStepStatTsumo = 7;
inline constexpr int kStepStatKyokuDone = 8;
inline constexpr int kStepStatTermDone = 9;
inline constexpr int kStepStatEvTrunc = 10;
inline constexpr int kStepStatHeroKyoku = 11;
inline constexpr int kStepStatHeroFuuro = 12;
inline constexpr int kStepStatHeroDamaWins = 13;
inline constexpr int kStepStatHeroOpenWins = 14;
inline constexpr int kStepStatHeroRiichiDecl = 15;
inline constexpr int kStepStatHeroWins = 16;
inline constexpr int kStepStatHeroRon = 17;
inline constexpr int kStepStatHeroTsumo = 18;
inline constexpr int kStepStatHeroCallCh = 19;
inline constexpr int kStepStatHeroDealinX4 = 20;
inline constexpr int kStepStatHeroTermSeats = 21;
inline constexpr int kStepStatHeroS1 = 22;
inline constexpr int kStepStatHeroS2 = 23;
inline constexpr int kStepStatHeroS3 = 24;
inline constexpr int kStepStatHeroS4 = 25;

// Compact per-step telemetry summary accumulated inside the single WorkPool dispatch
// (replaces per-tick Python _accumulate_hero_kyoku_outcomes and ev_trunc counting).
struct StepStatsOut {
    u32 call_opp = 0U;
    u32 call_ch = 0U;
    u32 riichi_opp = 0U;
    u32 riichi_ch = 0U;
    u32 win_legal = 0U;
    u32 win_ch = 0U;
    u32 ron = 0U;
    u32 tsumo = 0U;
    u32 kyoku_done = 0U;
    u32 term_done = 0U;
    u32 ev_trunc_cnt = 0U;
    u32 hero_kyoku = 0U;
    u32 hero_fuuro = 0U;
    u32 hero_dama_wins = 0U;
    u32 hero_open_wins = 0U;
    u32 hero_riichi_decl = 0U;
    u32 hero_wins = 0U;
    u32 hero_ron = 0U;
    u32 hero_tsumo = 0U;
    u32 hero_call_ch = 0U;
    u32 hero_dealin_x4 = 0U;
    u32 hero_term_seats = 0U;
    u32 hero_s1 = 0U;
    u32 hero_s2 = 0U;
    u32 hero_s3 = 0U;
    u32 hero_s4 = 0U;

    [[nodiscard]] float hero_dealin() const noexcept {
        return static_cast<float>(hero_dealin_x4) * 0.25F;
    }

    void load_from_u32(const u32* src) noexcept {
        call_opp = src[kStepStatCallOpp];
        call_ch = src[kStepStatCallCh];
        riichi_opp = src[kStepStatRiichiOpp];
        riichi_ch = src[kStepStatRiichiCh];
        win_legal = src[kStepStatWinLegal];
        win_ch = src[kStepStatWinCh];
        ron = src[kStepStatRon];
        tsumo = src[kStepStatTsumo];
        kyoku_done = src[kStepStatKyokuDone];
        term_done = src[kStepStatTermDone];
        ev_trunc_cnt = src[kStepStatEvTrunc];
        hero_kyoku = src[kStepStatHeroKyoku];
        hero_fuuro = src[kStepStatHeroFuuro];
        hero_dama_wins = src[kStepStatHeroDamaWins];
        hero_open_wins = src[kStepStatHeroOpenWins];
        hero_riichi_decl = src[kStepStatHeroRiichiDecl];
        hero_wins = src[kStepStatHeroWins];
        hero_ron = src[kStepStatHeroRon];
        hero_tsumo = src[kStepStatHeroTsumo];
        hero_call_ch = src[kStepStatHeroCallCh];
        hero_dealin_x4 = src[kStepStatHeroDealinX4];
        hero_term_seats = src[kStepStatHeroTermSeats];
        hero_s1 = src[kStepStatHeroS1];
        hero_s2 = src[kStepStatHeroS2];
        hero_s3 = src[kStepStatHeroS3];
        hero_s4 = src[kStepStatHeroS4];
    }

    void store_to_u32(u32* dst) const noexcept {
        dst[kStepStatCallOpp] = call_opp;
        dst[kStepStatCallCh] = call_ch;
        dst[kStepStatRiichiOpp] = riichi_opp;
        dst[kStepStatRiichiCh] = riichi_ch;
        dst[kStepStatWinLegal] = win_legal;
        dst[kStepStatWinCh] = win_ch;
        dst[kStepStatRon] = ron;
        dst[kStepStatTsumo] = tsumo;
        dst[kStepStatKyokuDone] = kyoku_done;
        dst[kStepStatTermDone] = term_done;
        dst[kStepStatEvTrunc] = ev_trunc_cnt;
        dst[kStepStatHeroKyoku] = hero_kyoku;
        dst[kStepStatHeroFuuro] = hero_fuuro;
        dst[kStepStatHeroDamaWins] = hero_dama_wins;
        dst[kStepStatHeroOpenWins] = hero_open_wins;
        dst[kStepStatHeroRiichiDecl] = hero_riichi_decl;
        dst[kStepStatHeroWins] = hero_wins;
        dst[kStepStatHeroRon] = hero_ron;
        dst[kStepStatHeroTsumo] = hero_tsumo;
        dst[kStepStatHeroCallCh] = hero_call_ch;
        dst[kStepStatHeroDealinX4] = hero_dealin_x4;
        dst[kStepStatHeroTermSeats] = hero_term_seats;
        dst[kStepStatHeroS1] = hero_s1;
        dst[kStepStatHeroS2] = hero_s2;
        dst[kStepStatHeroS3] = hero_s3;
        dst[kStepStatHeroS4] = hero_s4;
    }
};

struct StepPackFlatResult {
    int actual_tc = 0;
    FlatPartBuffer* fb = nullptr;
};

struct StepPackFlatSplitResult {
    int actual_tc = 0;
    FlatPartSplitView view{};
};

// Input/output bundle for single-barrier 2-phase 4-bucket (3-opponent) step + stage + pack.
struct StepPack3OppArgs {
    const i32* actions_ext = nullptr;
    const i32* seat_opp_slot = nullptr;
    const i32* replacement_seat_opp_slot = nullptr;
    std::array<i32, 3> default_palette{0, 0, 0};
    int b_h = 0;
    int b_o0 = 0;
    int b_o1 = 0;
    int b_o2 = 0;
    StepEncodeOpts step_opts{};
    RawKStageSpec stage{};
    i32* comb_out = nullptr;
    const u8* hero_seat_mask = nullptr;
    StepStatsOut* out_stats = nullptr;
    u8* out_bucket_id_u8 = nullptr;
    i32* out_seat_slot_i32 = nullptr;
};

struct StepPackFlat4Result {
    int actual_tc = 0;
    FlatPart4Buffer* fb = nullptr;
    std::array<i32, 3> b_slots{0, 0, 0};
    int n_strag = 0;
};

struct StepPackFlat4SplitResult {
    int actual_tc = 0;
    FlatPart4SplitView view{};
    std::array<i32, 3> b_slots{0, 0, 0};
    int n_strag = 0;
};

// Raw pointer descriptors for zero-copy 1-copy TvHostRingBridge pending pool and verified rings.
struct TvPendingPoolPointers {
    int cap = 0;
    int max_events = kMaxEventsV72;
    u16* tok_pub = nullptr;  // [cap, 39, 128]
    u16* priv_extra = nullptr;  // [cap, 39, 16]
    u32* events = nullptr;  // [cap, max_events]
    i32* event_lens = nullptr;  // [cap]
    i8* ch_desc = nullptr;  // [cap, 16]
    i8* seat = nullptr;  // [cap]
    float* weight = nullptr;  // optional [cap]
    float* u4 = nullptr;  // optional [cap, 4]
    u16* tok_ext = nullptr;  // optional [cap, 39, 16]
    u16* ch_cand_feat = nullptr;  // optional [cap, 16]
    u32* tok_tile_u32 = nullptr;  // [cap, 384] when packed_tok_pub == true
    u16* tok_meta_u16 = nullptr;  // [cap, 5, 128] when packed_tok_pub == true
    bool packed_tok_pub = false;
};

struct TvVerifiedRingPointers {
    int cap = 0;
    int max_events = kMaxEventsV72;
    u16* tok_pub = nullptr;  // [cap, 39, 128]
    u16* priv_extra = nullptr;  // [cap, 39, 16]
    u32* events = nullptr;  // [cap, max_events]
    i32* event_lens = nullptr;  // [cap]
    i8* ch_desc = nullptr;  // [cap, 16]
    float* ret = nullptr;  // optional [cap] (TerminalVerifiedRing v_ret / u_ret)
    float* rk4 = nullptr;  // optional [cap, 4, 4] (TerminalVerifiedRing v_rk4 / u_rk4)
    i8* seat = nullptr;  // optional [cap]
    i8* rank4 = nullptr;  // optional [cap, 4]
    float* weight = nullptr;  // optional [cap]
    float* u4 = nullptr;  // optional [cap, 4]
    u16* tok_ext = nullptr;  // optional [cap, 39, 16]
    u16* ch_cand_feat = nullptr;  // optional [cap, 16]
    u32* tok_tile_u32 = nullptr;  // [cap, 384] when packed_tok_pub == true
    u16* tok_meta_u16 = nullptr;  // [cap, 5, 128] when packed_tok_pub == true
    bool packed_tok_pub = false;
};

struct TvDirectCaptureArgs {
    int cohort = 0;
    float c_tv = 0.0F;
    float p_calib = 0.0F;
    int crn_group = 1;
    int total_lanes = 0;
    u64 step_seed = 0ULL;
    const u8* hero_mask = nullptr;  // optional [B]
    const i32* ch_local = nullptr;  // required [B]
    const float* u4_act = nullptr;  // optional [B, 4]
    const i32* free_slots = nullptr;  // required when n_free_avail > 0
    int n_free_avail = 0;
    i32* out_gids = nullptr;  // required [out_cap]
    i32* out_used_slots = nullptr;  // required [out_cap]
    int out_cap = -1;  // if < 0, caller guarantees >= selected count
    bool uniform_train = true;
    const i32* u4_seat_prof = nullptr;  // optional [B, 4] profile IDs
    const float* mu_u4_table = nullptr;  // optional [mu_k, 4] utility table
    int mu_k = 0;
    bool pop_from_back = false;  // false: free_slots[0..n_sel-1]; true: LIFO from end
};

// Selection parameters for zero-allocation C++ TV capture (uniform or stratified).
struct TvCaptureParams {
    float c_tv = 0.0F;
    float p_calib = 0.0F;
    int crn_group = 1;
    int total_lanes = 0;
    u64 step_seed = 0ULL;
    const u8* hero_mask = nullptr;
    bool uniform_train = false;
};

// Caller-owned preallocated scratch buffers filled in-place by select_tv_capture_into.
struct TvCaptureOutBufs {
    int capacity = 0;
    i32* out_game_id = nullptr;
    const i32* ch_local = nullptr;
    u16* out_tok_pub = nullptr;
    u16* out_priv_extra = nullptr;
    u32* out_events = nullptr;
    i32* out_event_lens = nullptr;
    i8* out_ch_desc = nullptr;
    i8* out_seat_i8 = nullptr;
    i32* out_seat_i32 = nullptr;
    float* out_weight = nullptr;
    u16* out_tok_ext = nullptr;
    u16* out_ch_cand_feat = nullptr;
    u32* out_tok_tile_u32 = nullptr;
    u16* out_tok_meta_u16 = nullptr;
};

// Zero-copy 4 KiB-aligned PrivQ packet batch for VR-2 Channel-20 Imaginary Opening-Deal CV.
struct ImagDealBatch {
    int n_kyoku = 0;
    int n_imag = 0;
    int imag_deal_m = 0;
    bool include_real = false;
    int wire_version = kWireVersionV72;
    int max_events = kMaxEventsV72;
    int cap_rows = 0;

    AlignedSlab<i32> cohort_ids;  // [n_imag]
    AlignedSlab<i32> tick_ids;  // [n_imag] (-1 if immediate cohort materialize)
    AlignedSlab<i32> game_ids;  // [n_imag]
    AlignedSlab<i32> seat_ids;  // [n_imag] opening dealer / actor seat (0..3)
    AlignedSlab<i32> draw_idx;  // [n_imag] 0 = real (if include_real), 1..M = imaginary reshuffle
    AlignedSlab<u16> tok_pub_u16;  // [n_imag, 39, 128]
    AlignedSlab<u16> tok_pub_pad128_u16;  // [n_imag, 39, 128] (aliases tok_pub_u16)
    AlignedSlab<u16> priv_extra_u16;  // [n_imag, 39, 16]
    AlignedSlab<u16> tok_ext_u16;  // [n_imag, 39, 16] (allocated iff wire_version >= 7)
    AlignedSlab<u32> events_u32;  // [n_imag, max_events]
    AlignedSlab<i32> event_lens;  // [n_imag]
    std::vector<State> states;  // populated only when store_states=true (unit tests)

    void ensure(int n_rows, int wv = kWireVersionV72) {
        static_assert(
            kTpuTokenWidthV72 == 128 && kTpuTokenFloatsV72 == 39 * 128,
            "ImagDealBatch expects 128-wide v7.2 public wire"
        );
        const int vwv = validate_wire_version(wv);
        const int mev = max_events_for_wire(vwv);
        const int need = std::max(1, n_rows);
        if (cap_rows >= need && wire_version == vwv && tok_pub_u16.ptr != nullptr) {
            return;
        }
        wire_version = vwv;
        max_events = mev;
        cap_rows = need;
        const std::size_t nu = static_cast<std::size_t>(need);
        cohort_ids.allocate(nu);
        tick_ids.allocate(nu);
        game_ids.allocate(nu);
        seat_ids.allocate(nu);
        draw_idx.allocate(nu);
        tok_pub_u16.allocate(nu * static_cast<std::size_t>(kTpuTokenFloatsV72));
        tok_pub_pad128_u16.alias(tok_pub_u16.owner, tok_pub_u16.ptr, nu * 39U * 128U);
        priv_extra_u16.allocate(
            nu * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72)
        );
        if (wire_has_tok_ext(vwv)) {
            tok_ext_u16.allocate(nu * static_cast<std::size_t>(kTpuTokExtFloatsV73));
        } else {
            tok_ext_u16.reset();
        }
        events_u32.allocate(nu * static_cast<std::size_t>(mev));
        event_lens.allocate(nu);
    }
};

}  // namespace hydra3::tpu_host
