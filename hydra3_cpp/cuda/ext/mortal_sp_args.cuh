#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "mortal_sp_common.cuh"

namespace hydra3::ext::mortal_detail {

struct SpPrepArgs {
    const MortalExtractedState* ext;
    Tables tables;
    SpSlotState* slots;
    SpTask* tasks_hi;
    u16* hi_slots;
    u32* d_cnt_hi_slots;
    SpTask* tasks_lo;
    u16* lo_slots;
    u32* d_cnt_lo_slots;
    u16* lo_sh2_slots;
    u32* d_cnt_lo_sh2_slots;
    u16* lo_sh1_slots;
    u32* d_cnt_lo_sh1_slots;
    float* obs_nchw;
    int active_count;
};

struct SpBuildWaveArgs {
    const SpSlotState* slots;
    const u16* wave_slots;
    u32* wave_task_idx;
    u32* d_wave_total;
    u32* d_work_cursor;
    int wave_begin;
    int wave_count;
    int is_hi_wave;
};

struct SpHopperBuildUnifiedArgs {
    const SpSlotState* slots;
    const u16* hi_slots;
    const u32* d_cnt_hi_slots;
    const u16* lo_sh2_slots;
    const u32* d_cnt_lo_sh2_slots;
    const u16* lo_sh1_slots;
    const u32* d_cnt_lo_sh1_slots;
    const u16* lo_sh0_slots;
    const u32* d_cnt_lo_sh0_slots;
    u32* wave_task_idx;
    u32* d_wave_total;
    u32* d_work_cursor;
    u32* d_hi_group_slots;
    u32 num_sub_tables;
};

struct SpWorkerArgs {
    const MortalExtractedState* ext;
    Tables tables;
    SpSlotState* slots;
    const SpTask* tasks_hi;
    const SpTask* tasks_lo;
    const u16* wave_slots;
    const u32* wave_task_idx;
    const u32* d_wave_total;
    u32* d_work_cursor;
    SpCacheVal* wave_res;
    SpCacheKey* cache_keys;
    SpCacheVal* cache_vals;
    u32 cache_mask;
    u32 launch_gen;
    int wave_begin;
    int is_hi_wave;
};

struct SpHopperUnifiedWorkerArgs {
    const MortalExtractedState* ext;
    Tables tables;
    SpSlotState* slots;
    const SpTask* tasks_hi;
    const SpTask* tasks_lo;
    const u16* hi_slots;
    const u32* wave_task_idx;
    const u32* d_wave_total;
    u32* d_work_cursor;
    SpCacheVal* wave_res;
    SpCacheKey* cache_keys;
    SpCacheVal* cache_vals;
    const u32* d_hi_group_slots;
    u32 launch_gen;
};

struct SpHopperHiReduceArgs {
    SpSlotState* slots;
    const u16* hi_slots;
    const u32* d_cnt_hi_slots;
    const SpCacheVal* wave_res;
};

struct SpHiReduceArgs {
    SpSlotState* slots;
    const u16* hi_slots;
    const SpCacheVal* wave_res;
    int wave_begin;
    int wave_count;
};

struct SpWriteObsArgs {
    const MortalExtractedState* ext;
    const SpSlotState* slots;
    float* obs_nchw;
    int active_count;
};

}  // namespace hydra3::ext::mortal_detail
