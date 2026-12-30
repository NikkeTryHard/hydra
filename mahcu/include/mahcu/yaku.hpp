// Yaku detection, fan and fu, ported from the pinned MahJax scorer.
//
// The per-suit decomposition comes from MahJax's own packed cache: each entry
// already lists the three candidate meld layouts with their chow/pung bit
// masks, exactly as the JAX judge consumes them. Keeping that table and the
// judge's selection rule is what makes scores line up bit for bit instead of
// merely "usually".
//
// The judge is written for device code first: it keeps no arrays in local
// memory. Counts live in a six-word, 5-bit-per-face register pack, the three
// MahJax decomposition patterns are three scalars instead of three accumulator
// arrays, and the yaku set is a 64-bit mask. `ptxas` reports STACK 0 for the
// look-ahead kernel that calls this on every lane.
#pragma once

// clang-format off
#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/hand.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/yaku/yaku_pattern_tables.hpp"
#include "mahcu/yaku/yaku_evaluate.hpp"
// clang-format on
