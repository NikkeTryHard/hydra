#pragma once
// Single-source-of-truth MAHCU_HD Stage 2B / 2B+ (wire_version=6, 128-wide public / 144-wide priv):
//   - Offered-win value, post-rank, CertBottom, and CertTop (Seat[34] 112..115, Match[38] 112..116)
//   - Per-discard / 13-tile-claim Dama-vs-Riichi yaku & placement utility (Tile[0..33] 112..122, Match[38] 117)
//   - Exact Ryukyoku tenpai-vs-noten placement swing (Match[38] 118..125, Seat[35..37] 112..114)
//   - 13-tile post-call Pon/Chi lookahead with exact kuikae & yaku readiness (Seat[34] 116..127, Tile 123..125)
// Strictly leak-free: omote_dora ONLY, zero pending_winners reads, zero STACK spills.

#include <cstddef>
#include <cstdint>

// clang-format off
#include <cstddef>
#include <cstdint>

#include "mahcu/action.hpp"
#include "mahcu/agari_order_certified.hpp"
#include "mahcu/common.hpp"
#include "mahcu/hand.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/s3_tiebreak.hpp"
#include "mahcu/swar_hand.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/yaku.hpp"
#include "mahcu/wire_v72_features/api_types.hpp"
#if defined(__CUDACC__)
#define MAHCU_STAGE2B_INLINE __forceinline__
#else
#define MAHCU_STAGE2B_INLINE inline
#endif

#include "mahcu/wire_v72_features/stage2b_detail.hpp"
#include "mahcu/wire_v72_features/offered_and_dama.hpp"
#include "mahcu/wire_v72_features/ryukyoku.hpp"
#include "mahcu/wire_v72_features/claim_lookahead.hpp"
// clang-format on
