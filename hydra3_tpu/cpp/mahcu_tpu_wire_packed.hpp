#pragma once
// Bit-exact shared packed Hydra3 v7.2 public token wire (2,816 B/lane = 384 u32 + 640 u16).
// Encodes directly from mahcu::State into word-major S0/S1/S2 bitfields + 5 raw BF16 meta rows
// without allocating a 10 KB [39, 128] scratch buffer, and mirrors the Pallas VMEM F32 unpacker.

// clang-format off
#include "mahcu_tpu_wire_packed/config.hpp"
#include "mahcu_tpu_wire_packed/river_scan.hpp"
#include "mahcu_tpu_wire_packed/tile_words_encoder.hpp"
#include "mahcu_tpu_wire_packed/meta_encoder.hpp"
#include "mahcu_tpu_wire_packed/stage2b_encoder.hpp"
#include "mahcu_tpu_wire_packed/tokens_packed.hpp"
#include "mahcu_tpu_wire_packed/unpack_packed.hpp"
// clang-format on
