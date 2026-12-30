#pragma once
// Bit-exact pure-CPU C++20/23 host feature/transition encoder for Epsilon-Prism v760
// (`epsilon-prism-v2`, 1.77M params) operating directly on `mahcu::State` + `mahcu::Tables`.
// Zero CUDA dependencies; matches `hydra3_cpp/cuda/ext/epsilon_prism_{obs,trans,engine}.cu`
// field-for-field including suit canonicalization, deferred kan-dora interleaving, ScoreLadder,
// WaitProjection, WinFacts + Pao, Slice-B Kokushi Ankan Chankan `last_kan_kind`, PostCallDiscards
// kuikae expansion, 7-nibble relational bias packing, RulePrior, and fused Riichi (87..124).

#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/yaku.hpp"

// clang-format off
#include "ext_epsilon_tpu/core.hpp"
#include "ext_epsilon_tpu/math.hpp"
#include "ext_epsilon_tpu/events.hpp"
#include "ext_epsilon_tpu/state_facts.hpp"
#include "ext_epsilon_tpu/scratch.hpp"
#include "ext_epsilon_tpu/history.hpp"
#include "ext_epsilon_tpu/seat_tile.hpp"
#include "ext_epsilon_tpu/actions.hpp"
#include "ext_epsilon_tpu/waits.hpp"
#include "ext_epsilon_tpu/transitions.hpp"
#include "ext_epsilon_tpu/state_encoder.hpp"
#include "ext_epsilon_tpu/batch.hpp"
// clang-format on
