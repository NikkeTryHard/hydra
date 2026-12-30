#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include "ext_mortal_tpu.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/round.hpp"
#include "mahcu/tables_io.hpp"

namespace hydra3_tpu_tests::ext_mortal_host {
using hydra3::tpu_ext::encode_mortal_single;
using hydra3::tpu_ext::kMortalActSpace;
using hydra3::tpu_ext::kMortalInCh;
using hydra3::tpu_ext::kMortalLen;
using hydra3::tpu_ext::kMortalObsFloats;
using hydra3::tpu_ext::mortal_decode_pass1;
using hydra3::tpu_ext::mortal_decode_pass2_kan;
using hydra3::tpu_ext::mortal_decode_step2_riichi;
using hydra3::tpu_ext::mortal_try_quick_eval;
using hydra3::tpu_ext::MortalBatchEncoder;
using hydra3::tpu_ext::MortalDecodeResult;
using hydra3::tpu_ext::MortalThreadCache;
using mahcu::EngineConfig;
using mahcu::i8;
using mahcu::kActionDummy;
using mahcu::kActionKyuushu;
using mahcu::kActionPass;
using mahcu::kActionRiichi;
using mahcu::kActionRiichiDiscardFirst;
using mahcu::kActionRiichiTsumogiri;
using mahcu::kActionRon;
using mahcu::kActionTsumo;
using mahcu::kActionTsumogiri;
using mahcu::kMaxActions;
using mahcu::kTileTypes;
using mahcu::kTileTypesWithRed;
using mahcu::kWinCurrentTile;
using mahcu::load_tables;
using mahcu::reset_state;
using mahcu::reset_with_seed;
using mahcu::RuleConfig;
using mahcu::set_player_hand;
using mahcu::State;
using mahcu::step_with_seed;
using mahcu::Tables;
using mahcu::TableSet;
using mahcu::u32;
using mahcu::u64;
using mahcu::u8;
float obs_at_nchw(const std::vector<float>& obs, int ch, int col) noexcept;
float obs_at_nlc(const std::vector<float>& obs, int ch, int col) noexcept;
State make_crafted_discard_state(
    const Tables& tables,
    const std::vector<int>& tiles37,
    int last_draw,
    int live_wall_tiles
);
bool test_opening_hands_and_mask(const Tables& tables);
bool test_nlc_vs_nchw_transpose(const Tables& tables);
bool test_quick_eval_bypass(const Tables& tables);
bool test_sp_ev_channels(const Tables& tables);
bool test_decode_agari_guard_and_pass2(const Tables& tables);
bool test_multithreaded_batch_parity(const Tables& tables);
}  // namespace hydra3_tpu_tests::ext_mortal_host
