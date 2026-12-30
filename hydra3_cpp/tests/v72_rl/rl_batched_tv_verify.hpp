#pragma once

#include "../../cuda/v72/runtime/v72_terminal_critic.cuh"

void verify_rl_batched_uint4_tv_roundtrip(
    const hydra3::v72::detail::V72TerminalCriticRing& ring_leg,
    const hydra3::v72::detail::V72TerminalCriticRing& ring_bat
);
