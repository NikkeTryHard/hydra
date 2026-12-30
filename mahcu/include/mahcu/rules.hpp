// Rule transitions: one action in, one decision state out.
//
// Each function is a direct port of the corresponding MahJax `_apply_action`
// branch. Keeping the branches separate rather than evaluating all of them
// (as JAX's pure switch does) avoids work without changing which state is
// selected; side effects only ever land in the chosen branch.
#pragma once

// clang-format off
#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/evaluate.hpp"
#include "mahcu/hand.hpp"
#include "mahcu/mask.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"
#include "mahcu/round.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/wall.hpp"
#include "mahcu/rules/rules_state.hpp"
#include "mahcu/rules/rules_calls.hpp"
#include "mahcu/rules/rules_outcomes.hpp"
// clang-format on
