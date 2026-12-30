// Hand queries and updates over red-aware count arrays.
//
// Every function mirrors the corresponding MahJax helper line for line. Callers
// pass counts indexed by the 37 faces (0-33 plus the three red fives), exactly
// like the JAX state, so the two engines can be compared array by array.
#pragma once

// clang-format off
#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/swar_hand.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/hand/hand_queries.hpp"
#include "mahcu/hand/hand_tenpai.hpp"
// clang-format on
