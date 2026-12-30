// Actor-visible MahJax token wire, produced directly from a simulator State.
//
// This is a self-contained port of python/hydra3/mahjax_tokens.py and
// python/hydra3/mahjax_actions.py.  It deliberately reproduces the Python
// producer, including its sentinels, masked values and known quirks; the
// column layout is documented at each encoder below, and the places where this
// wire differs from the Rust native encoder are marked inline.
//
// The functions are MAHCU_HD so the CUDA kernel may call them per game.  No
// shanten, yaku, tables or observation construction happens here: the encoder
// reads only fields already present in State.
#pragma once

#include <cstdint>

#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"
#include "mahcu/state.hpp"

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#endif

// clang-format off
#include "mahcu/token_wire/constants.hpp"
#include "mahcu/token_wire/detail_columns.hpp"
#include "mahcu/token_wire/detail_state_context.hpp"
#include "mahcu/token_wire/actor_tokens.hpp"
#include "mahcu/token_wire/action_descriptors.hpp"
// clang-format on
