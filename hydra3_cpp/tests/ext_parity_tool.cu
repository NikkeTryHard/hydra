// Bit-exact parity verification tool for native 100% GPU mahcu adapters:
//   - mortal-net: verify MortalV4GpuEngine::forward_net_async vs libriichi+PyTorch
//   - epsilon-net: verify EpsilonPrismGpuEngine::forward_tokenized_row_sync vs EpsilonJAX/Prism
//   - dump-mahcu-trace: run real mahcu games, emit exact MJAI JSONL + GPU Mortal/Epsilon decisions
//     for 1,000-state end-to-end verification against libriichi+PyTorch AND Epsilon-Prism v760 JAR!
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ext_parity_tool/ext_parity_tool_support.hpp"
#include "hydra3/ext/epsilon_prism_gpu.hpp"
#include "hydra3/ext/mortal_v4_gpu.hpp"
#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables_io.hpp"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr
            << "Usage: hydra3_ext_parity_tool <mortal-net|epsilon-net|dump-mahcu-trace> ...\n";
        return 1;
    }
    const std::string mode = argv[1];
    try {
        if (mode == "mortal-net") {
            if (argc < 5)
                return 1;
            return run_mortal_net(argv[2], argv[3], argv[4]);
        }
        if (mode == "epsilon-net") {
            if (argc < 5)
                return 1;
            return run_epsilon_net(argv[2], argv[3], argv[4]);
        }
        if (mode == "dump-mahcu-trace") {
            if (argc < 9)
                return 1;
            return run_dump_mahcu_trace(
                argv[2],
                argv[3],
                argv[4],
                argv[5],
                std::stoi(argv[6]),
                std::stoi(argv[7]),
                argv[8]
            );
        }
    } catch (const std::exception& ex) {
        std::cerr << "ERROR: " << ex.what() << "\n";
        return 2;
    }
    return 1;
}
