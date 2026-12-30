#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../v72_test_tmp.hpp"
#include "hydra3/v72/v72_ddp.hpp"
#include "hydra3/v72/v72_model.hpp"
