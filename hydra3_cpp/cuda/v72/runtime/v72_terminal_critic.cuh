// On-GPU Delayed Terminal-Verified Critic Ring (`G1-TV`) for Zero-Bootstrap PrivQCritic Training.
// Lock-free flat global pending pool (zero per-lane cap truncation bias) + horizon-independent
// stratified Bernoulli capture + physically split `train_ring` ((g&7)!=0) and `calib_ring`
// ((g&7)==0) for 0.00% held-out leakage and direct O(1) gather.
// Shared cleanly by both `v72_rl_trainer.cu` and `v72_ddp.cu`.
#pragma once

#include "v72_terminal_critic_eval.cuh"
#include "v72_terminal_critic_ring.cuh"
#include "v72_terminal_critic_ring_capture.cuh"
#include "v72_terminal_critic_ring_lifecycle.cuh"
#include "v72_terminal_critic_types.cuh"
