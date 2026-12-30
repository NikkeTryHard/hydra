#pragma once
// Single-source-of-truth MAHCU_HD Stage S4 (wire_version=7, Zero-Init v7.3) feature kernels:
//   - 16-family capacity-aware Miai dp_distance (Hero Seat[34] tok_ext, open-yaku readiness)
//   - Unconditional signed EV(Riichi) - EV(Dama) (both signs, zero hidden-state leakage)
//   - 1-meld + Riichi suji/honor/flush/dora danger (closes open_mc < 2 blindspot)
//   - Exact 16-col per-candidate cand_feat_u16 [32, 16] with individual black/red Pon & Chi
//     evaluation, Daiminkan/Ankan/Kakan lookahead, and kuikae-legal optimal post-call discard.
// Strictly leak-free (omote dora only, zero opponent-hand/deck/ura/pending_winners reads) and
// register-only (zero local arrays -> STACK: 0 on sm_120 and sm_90a).

#include <cstddef>
#include <cstdint>

// clang-format off
#include "mahcu/action.hpp"
#include "mahcu/agari_order_certified.hpp"
#include "mahcu/common.hpp"
#include "mahcu/hand.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/s3_tiebreak.hpp"
#include "mahcu/swar_hand.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/token_wire.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/token_wire_v72.hpp"
#include "mahcu/v72_wire_features_v2.hpp"
#include "mahcu/yaku.hpp"

#if defined(__CUDACC__)
#define MAHCU_V73_INLINE __forceinline__
#else
#define MAHCU_V73_INLINE inline
#endif

#include "mahcu/wire_v73/types_and_detail.hpp"
#include "mahcu/wire_v73/yaku_dist16.hpp"
#include "mahcu/wire_v73/yaku_readiness.hpp"
#include "mahcu/wire_v73/dama_riichi_ev.hpp"
#include "mahcu/wire_v73/cand_feat.hpp"
// clang-format on
