#include <gtest/gtest.h>

#include "hydra3/v72/v72_gpu_target.hpp"

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    // Explicitly bind the exact verified physical GPU target for v7.2 unit tests.
    // Fails fast on any unrecognized GPU (zero silent generic fallback).
    hydra3::v72::v72_select_gpu_target(hydra3::v72::v72_detect_exact_gpu_target());
    return RUN_ALL_TESTS();
}
