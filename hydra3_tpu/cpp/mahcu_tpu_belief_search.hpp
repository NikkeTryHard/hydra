#pragma once
// Pure C++23 host V_GRP (H3GRP2), B1+B2 belief sampler, DealIn34, and multi-slot B=512 search pool.
// Zero CUDA dependencies; reuses mahcu exact rules/SWAR/agari_order_certified and mahcu_tpu_pool.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

// clang-format off
#include "mahcu/agari_order_certified.hpp"
#include "mahcu/swar_hand.hpp"
#include "mahcu/unseen_pool.hpp"
#include "mahcu_tpu_pool.hpp"
#include "mahcu_tpu_belief_search/common.hpp"
#include "mahcu_tpu_belief_search/riichi_snap_slot.hpp"
#include "mahcu_tpu_belief_search/mlp.hpp"
#include "mahcu_tpu_belief_search/belief_util.hpp"
#include "mahcu_tpu_belief_search/belief_features.hpp"
#include "mahcu_tpu_belief_search/belief_repair_riichi.hpp"
#include "mahcu_tpu_belief_search/belief_repair_shanten.hpp"
#include "mahcu_tpu_belief_search/belief_meta.hpp"
#include "mahcu_tpu_belief_search/belief_constructive_core.hpp"
#include "mahcu_tpu_belief_search/belief_constructive_hand.hpp"
#include "mahcu_tpu_belief_search/belief_open_tpl_core.hpp"
#include "mahcu_tpu_belief_search/belief_open_tpl_cands.hpp"
#include "mahcu_tpu_belief_search/belief_world_sample.hpp"
#include "mahcu_tpu_belief_search/worlds_sample.hpp"
#include "mahcu_tpu_belief_search/worlds_dealin.hpp"
#include "mahcu_tpu_belief_search/search_bank.hpp"
#include "mahcu_tpu_belief_search/pool_decl.hpp"
#include "mahcu_tpu_belief_search/pool_lifecycle.hpp"
#include "mahcu_tpu_belief_search/pool_access.hpp"
#include "mahcu_tpu_belief_search/pool_step.hpp"
#include "mahcu_tpu_belief_search/pool_pack_pub.hpp"
#include "mahcu_tpu_belief_search/pool_step_pack.hpp"
#include "mahcu_tpu_belief_search/pool_fused.hpp"
#include "mahcu_tpu_belief_search/pool_pack_boot.hpp"
#include "mahcu_tpu_belief_search/pool_riichi_rb.hpp"
#include "mahcu_tpu_belief_search/pool_latch.hpp"
#include "mahcu_tpu_belief_search/pool_pub_copy.hpp"
#include "mahcu_tpu_belief_search/repair.hpp"
#include "mahcu_tpu_belief_search/fast_priv_extra.hpp"
#include "mahcu_tpu_belief_search/fast_dealin.hpp"
#include "mahcu_tpu_belief_search/world_physics.hpp"
#include "mahcu_tpu_belief_search/world_physics_batch.hpp"
#include "mahcu_tpu_belief_search/inject_worlds_core.hpp"
#include "mahcu_tpu_belief_search/inject_worlds.hpp"
#include "mahcu_tpu_belief_search/sample_worlds_batch.hpp"
#include "mahcu_tpu_belief_search/extract_worlds.hpp"
#include "mahcu_tpu_belief_search/endgame_le3_action.hpp"
#include "mahcu_tpu_belief_search/live_wall_le3.hpp"
#include "mahcu_tpu_belief_search/safebayes_collect.hpp"
#include "mahcu_tpu_belief_search/safebayes.hpp"
// clang-format on
