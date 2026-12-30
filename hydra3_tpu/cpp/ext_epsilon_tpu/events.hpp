#pragma once

namespace hydra3::tpu_ext {
namespace detail {
struct RawEv {
    u8 kind = 0U;  // 0=DISC, 1=CHI, 2=PON, 3=DMK, 4=ANKAN, 5=KAKAN
    u8 author = 0U;
    u8 tile = 0U;
    u8 flags = 0U;  // bit0=aka, bit1=tsumo, bit2=riichi_decl
    i8 called_by = -1;
    i8 called_tile = -1;
    i8 source = -1;
    u8 aka_src = 0U;
    u8 disc_idx = 0U;
    i16 link_raw = -1;
};

struct PubEv {
    u8 kind = 0U;  // 0..6 (6=DORA_INDICATOR)
    u8 author = 0U;
    u8 tile = 0U;
    u8 flags = 0U;
    i8 called_by = -1;
    i8 called_tile = -1;
    i8 source = -1;
    u8 aka_src = 0U;
    u8 disc_idx = 0U;
    i16 link_pos = -1;
};

struct EpsParsedState {
    u8 hand[34] = {};
    u8 hand_aka_mask = 0U;
    u8 meld_cnt = 0U;
    u8 meld_kind[4] = {};  // 0=CHI, 1=PON, 2=DAIMINKAN, 3=ANKAN, 4=KAKAN
    u8 meld_base[4] = {};
    u8 meld_called[4] = {};
    i8 meld_src[4] = {};
    u8 meld_aka_src[4] = {};
    u8 visible[34] = {};
    u8 unseen[34] = {};
    u8 unseen_aka_mask = 0U;
    u8 dora_mult[34] = {};
    u8 n_ind = 0U;
    u8 self_seat = 0U;
    u8 rel_dealer = 0U;
    u8 kyoku = 0U;
    u8 round_wind = 0U;
    u8 honba = 0U;
    u8 kyotaku = 0U;
    u8 remaining_wall = 0U;
    u8 decision_kind = 0U;  // 0=TURN, 1=RESPONSE, 2=CHANKAN, 3=POST_CALL_DAHAI
    u8 last_ev_kind = 0U;  // 0=absent, 1=DRAW, 2=DISCARD, 3=KAN_ATTEMPT
    i8 last_ev_seat = -1;
    i8 last_ev_tile = -1;
    u8 last_ev_aka = 0U;
    u8 last_ev_rinshan = 0U;
    u8 last_kan_kind = 0U;  // 0=absent, 1=ANKAN, 2=KAKAN, 3=DAIMINKAN
    u8 call_made = 0U;
    u8 self_riichi = 0U;  // 0=NONE, 1=RIICHI, 2=DOUBLE_RIICHI
    u8 self_ippatsu = 0U;
    u8 temp_furiten = 0U;
    u8 self_discards = 0U;
    u8 canon_suit[3] = {};
    u8 phys_tile[34] = {};
    u8 canon_tile[34] = {};
    u64 own_river_mask = 0ULL;
    i32 scores[4] = {};
    u8 abs_seat[4] = {};
    u32 em0 = 0U;
    u32 em1 = 0U;
    u32 em2 = 0U;
    i8 last_draw_t37 = -1;
};

struct LegalAct {
    u8 kind = 0U;
    i8 tile = -1;
    u8 sel = 0U;
    i8 base_tile = -1;
    u8 role = 0U;
    u8 rep = 0U;
    i8 base_act = -1;
    u8 t_cnt = 0U;
    u8 t_first = 0U;
    i16 mahcu_id = -1;
};

struct TransDesc {
    u8 act_idx = 0U;
    i8 call_disc_tile = -1;
    u8 call_disc_sel = 0U;
};

inline bool mask_bit(u32 m0, u32 m1, u32 m2, int bit) noexcept {
    if (bit < 32) {
        return ((m0 >> static_cast<u32>(bit)) & 1U) != 0U;
    }
    if (bit < 64) {
        return ((m1 >> static_cast<u32>(bit - 32)) & 1U) != 0U;
    }
    return ((m2 >> static_cast<u32>(bit - 64)) & 1U) != 0U;
}

inline void extract_env_mask(const mahcu::State& st, u32& m0, u32& m1, u32& m2) noexcept {
    m0 = 0U;
    m1 = 0U;
    m2 = 0U;
    for (int a = 0; a < 32; ++a) {
        if (st.legal_action_mask[a] != 0U) {
            m0 |= 1U << static_cast<u32>(a);
        }
    }
    for (int a = 0; a < 32; ++a) {
        if (st.legal_action_mask[32 + a] != 0U) {
            m1 |= 1U << static_cast<u32>(a);
        }
    }
    for (int a = 0; a < mahcu::kMaxActions - 64; ++a) {
        if (st.legal_action_mask[64 + a] != 0U) {
            m2 |= 1U << static_cast<u32>(a);
        }
    }
}

// Returns true if state is trivially bypassed without NN (terminated, dummy, or <=1 non-riichi act).
inline bool check_trivial_fast(const mahcu::State& st, int& out_action) noexcept {
    if (st.terminated) {
        out_action = mahcu::kActionDummy;
        return true;
    }
    u32 m0 = 0U;
    u32 m1 = 0U;
    u32 m2 = 0U;
    extract_env_mask(st, m0, m1, m2);
    const int tot_bits = std::popcount(m0) + std::popcount(m1) + std::popcount(m2);
    if (mask_bit(m0, m1, m2, mahcu::kActionDummy) ||
        (tot_bits <= 1 && !mask_bit(m0, m1, m2, mahcu::kActionRiichi))) {
        int single_a = mahcu::kActionDummy;
        if (!mask_bit(m0, m1, m2, mahcu::kActionDummy)) {
            if (m0 != 0U) {
                single_a = std::countr_zero(m0);
            } else if (m1 != 0U) {
                single_a = 32 + std::countr_zero(m1);
            } else if (m2 != 0U) {
                single_a = 64 + std::countr_zero(m2);
            }
        }
        out_action = single_a;
        return true;
    }
    out_action = -1;
    return false;
}
}  // namespace detail
}  // namespace hydra3::tpu_ext
