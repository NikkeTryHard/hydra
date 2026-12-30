#pragma once

#include "mahcu/wire_v73/cand_feat_context.hpp"

namespace mahcu {

struct CandFeatMeldState {
    i8* hand37_scratch = nullptr;
    const u16* cur_melds = nullptr;
    u16* melds_scratch = nullptr;
    int rm1 = -1;
    int cnt1 = 0;
    int rm2 = -1;
    int cnt2 = 0;
    int post_mc = 0;
    bool post_conc = false;
    bool needs_discard = false;
    bool is_red_call = false;
    int kan_disc_danger_face = -1;
    u64 forbid = 0ULL;
    int new_tsets = 0;
    int bc0 = 0;
    int bc1 = 0;
    int bc2 = 0;
    int bc3 = 0;
    stage2b_detail::Stage2BShDp32 bd0{};
    stage2b_detail::Stage2BShDp32 bd1{};
    stage2b_detail::Stage2BShDp32 bd2{};
    stage2b_detail::Stage2BShDp32 bd3{};
    stage2b_detail::Stage2BShDp32 bd01{};
    stage2b_detail::Stage2BShDp32 bd23{};
    stage2b_detail::Stage2BShDp32 bm_no0{};
    stage2b_detail::Stage2BShDp32 bm_no1{};
    stage2b_detail::Stage2BShDp32 bm_no2{};
    stage2b_detail::Stage2BShDp32 bm_no3{};
    int post_sh = 99;
    int post_uk = 0;
    int best_d = -1;
    int best_d_rm = -1;
    u64 best_mask = 0ULL;
    int tie_cnt = 0;
};

}  // namespace mahcu
