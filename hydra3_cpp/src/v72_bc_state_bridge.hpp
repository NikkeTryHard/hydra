#pragma once

#include "mahcu/state.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

namespace hydra3::v72 {

int run_bc_v72_cli(int argc, char** argv);

#ifdef HYDRA3_HAS_BC_RUST
void v72_bc_raw_to_mahcu_state(const H3BcV72RawDecision& raw, mahcu::State& st_out);
#endif

}  // namespace hydra3::v72
