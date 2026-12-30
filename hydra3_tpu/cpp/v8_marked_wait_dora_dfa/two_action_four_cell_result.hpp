#pragma once

namespace hydra3::v8_joint_dfa {

struct TwoActionFourCellResult {
    double log_scale = 0.0;
    double z_00 = 0.0;
    double z_10 = 0.0;
    double z_01 = 0.0;
    double z_11 = 0.0;
    double z_fn_gn = 0.0;
    double z_fp_gn = 0.0;
    double z_fn_gp = 0.0;
    double z_fp_gp = 0.0;
    double p_fn_gn = 0.0;
    double p_fp_gn = 0.0;
    double p_fn_gp = 0.0;
    double p_fp_gp = 0.0;
    bool valid = false;
};
}  // namespace hydra3::v8_joint_dfa
