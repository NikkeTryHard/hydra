#pragma once

namespace hydra3::tpu_ext {
namespace detail {
struct RowWritePointers {
    i32* round_cat = nullptr;
    float* round_scalar = nullptr;
    i32* seat_cat = nullptr;
    float* seat_scalar = nullptr;
    i32* tile_cat = nullptr;
    i32* event_cat = nullptr;
    float* event_scalar = nullptr;
    i16* rel_codes = nullptr;
    i16* rel_attr = nullptr;
    i32* trans_cat = nullptr;
    float* trans_scalar = nullptr;
    i32* trans_code = nullptr;
    float* discard_exact = nullptr;
    i32* action_col = nullptr;
    float* action_exact = nullptr;
    float* prior = nullptr;
    i32* cand_mahcu_actions = nullptr;
    int max_ev = 0;
    int max_tr = 0;
    int max_act = 0;
    int rel_stride = 0;
    bool emit_rel_attr_only = false;
};

struct EncodeStats {
    int n_events = 0;
    int n_trans = 0;
    int n_actions = 0;
    bool is_trivial = false;
    int quick_action = -1;
    bool overflow = false;
};

// Scratch workspace allocated once per worker thread / call to avoid heap churn.
struct alignas(64) ThreadScratch {
    RawEv raw[108] = {};
    PubEv pub[kEpsMaxEvents] = {};
    i16 raw_to_pos[108] = {};
    i32 rel_attr[kEpsMaxSeq][kEpsRelAttrW] = {};
    LegalAct legal[kEpsMaxActions] = {};
    TransDesc tdesc[kEpsMaxTrans] = {};
    i8 sh_min[kEpsMaxTrans] = {};
    u8 live_uk[kEpsMaxTrans] = {};
    float riichi_delta[kEpsMaxActions][6] = {};
};
}  // namespace detail
}  // namespace hydra3::tpu_ext
