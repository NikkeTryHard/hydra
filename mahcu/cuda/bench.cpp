// Self-play throughput benchmark for the CUDA batch engine.
//
// Prints decisions/s for the rules-only path and, optionally, for the path that
// also materialises a full observation every decision.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "mahcu/common.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/tables_io.hpp"

namespace {

struct Options {
    int games = 8192;
    int decisions = 1024;
    int warmup = 128;
    int repeats = 1;
    int observe_each = 0;
    int warp_layout = 0;
    int packet_each = 0;
    int lookahead = 0;
    unsigned long long seed = 20261123;
    std::string tables = "mahcu/assets";
};

void usage(const char* program) {
    std::printf(
        "usage: %s [--games N] [--decisions N] [--warmup N] [--repeats N]\n"
        "          [--observe] [--packet] [--lookahead] [--seed N] [--tables DIR]\n",
        program
    );
}

bool parse_int(const char* text, int& value) {
    char* end = nullptr;
    const long parsed = std::strtol(text, &end, 10);
    if (end == nullptr || *end != '\0') {
        return false;
    }
    value = static_cast<int>(parsed);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const char* arg = argv[index];
        if (std::strcmp(arg, "--games") == 0 && index + 1 < argc) {
            parse_int(argv[++index], options.games);
        } else if (std::strcmp(arg, "--decisions") == 0 && index + 1 < argc) {
            parse_int(argv[++index], options.decisions);
        } else if (std::strcmp(arg, "--warmup") == 0 && index + 1 < argc) {
            parse_int(argv[++index], options.warmup);
        } else if (std::strcmp(arg, "--repeats") == 0 && index + 1 < argc) {
            parse_int(argv[++index], options.repeats);
        } else if (std::strcmp(arg, "--observe") == 0) {
            options.observe_each = 1;
        } else if (std::strcmp(arg, "--warp") == 0) {
            options.warp_layout = 1;
        } else if (std::strcmp(arg, "--packet") == 0) {
            options.packet_each = 1;
        } else if (std::strcmp(arg, "--lookahead") == 0) {
            options.lookahead = 1;
        } else if (std::strcmp(arg, "--seed") == 0 && index + 1 < argc) {
            options.seed = std::strtoull(argv[++index], nullptr, 10);
        } else if (std::strcmp(arg, "--tables") == 0 && index + 1 < argc) {
            options.tables = argv[++index];
        } else if (std::strcmp(arg, "--help") == 0) {
            usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", arg);
            usage(argv[0]);
            return 2;
        }
    }

    mahcu::TableSet tables;
    std::string error;
    if (!mahcu::load_tables(options.tables, tables, error)) {
        std::fprintf(stderr, "tables: %s\n", error.c_str());
        return 1;
    }
    mahcu::EngineConfig config;
    mahcu::CudaBatch
        batch(tables.view, config, options.games, options.seed, options.warp_layout != 0);

    if (options.lookahead != 0) {
        mahcu::u64 decisions = 0;
        const double seconds = batch.time_lookahead(options.repeats, &decisions);
        const double per_second = static_cast<double>(decisions) / seconds;
        std::printf(
            "games=%d lookahead_repeats=%d elapsed=%.3fs decisions_per_s=%.0f\n",
            options.games,
            options.repeats,
            seconds,
            per_second
        );
        return 0;
    }

    for (int repeat = 0; repeat < options.repeats; ++repeat) {
        mahcu::u64 decisions = 0;
        const double seconds = batch.time_self_play(
            options.decisions,
            options.warmup,
            options.observe_each,
            options.packet_each,
            &decisions
        );
        const double per_second = static_cast<double>(decisions) / seconds;
        std::printf(
            "games=%d decisions=%d observe=%d packet=%d warp=%d elapsed=%.3fs "
            "decisions_per_s=%.0f steps_per_s=%.1f\n",
            options.games,
            options.decisions,
            options.observe_each,
            options.packet_each,
            options.warp_layout,
            seconds,
            per_second,
            per_second / static_cast<double>(options.games)
        );
    }
    return 0;
}
