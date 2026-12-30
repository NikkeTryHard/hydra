// Hydra3 v7.2 lossless [39, 128] public wire, strictly public 4-byte
// PublicEventV72[<=72] buffer (ZERO PASS_call leakage), stem-privileged
// [39, 144] critic extension (unordered wall bag only), and Ryuuiisou-guarded
// 6x S_3 suit-permutation helpers.
// Canonical contract: v7/v7.2/plan/HYDRA3_V72_MASTER_PLAN.md (§2.1).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

// clang-format off
#include "mahcu/common.hpp"
#include "mahcu/hand.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"
#include "mahcu/state.hpp"
#include "mahcu/swar_hand.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/token_wire.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/unseen_pool.hpp"
#include "mahcu/v72_wire_features_v2.hpp"
#include "mahcu/token_wire_v72/constants.hpp"
#include "mahcu/token_wire_v72/detail.hpp"
#include "mahcu/token_wire_v72/s3_guard.hpp"
#include "mahcu/token_wire_v72/actor_tokens.hpp"
#include "mahcu/token_wire_v72/public_events.hpp"
#include "mahcu/token_wire_v72/priv_tokens.hpp"
// clang-format on
