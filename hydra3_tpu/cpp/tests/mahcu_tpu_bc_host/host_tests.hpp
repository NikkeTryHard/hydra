#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/token_wire_v72.hpp"
#include "mahcu_tpu_bc.hpp"

#ifdef HYDRA3_HAS_BC_RUST
namespace hydra3_tpu_tests::mahcu_tpu_bc_host {
using namespace hydra3::tpu_host;
constexpr const char* kRealisticMjaiGame = R"json({"type":"start_game"}
{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"4m","tehais":[["1m","2m","3m","1p","2p","3p","1s","2s","3s","5mr","5m","E","S"],["E","E","4m","6m","8m","4p","6p","8p","4s","6s","8s","N","C"],["1m","3m","7m","1p","3p","7p","1s","3s","7s","S","N","P","F"],["2m","4m","9m","2p","4p","9p","2s","4s","9s","W","N","P","F"]]}
{"type":"tsumo","actor":0,"pai":"W"}
{"type":"dahai","actor":0,"pai":"E","tsumogiri":false}
{"type":"pon","actor":1,"target":0,"pai":"E","consumed":["E","E"]}
{"type":"dahai","actor":1,"pai":"C","tsumogiri":false}
{"type":"tsumo","actor":2,"pai":"C"}
{"type":"dahai","actor":2,"pai":"C","tsumogiri":true}
{"type":"tsumo","actor":3,"pai":"C"}
{"type":"dahai","actor":3,"pai":"C","tsumogiri":true}
{"type":"tsumo","actor":0,"pai":"S"}
{"type":"reach","actor":0}
{"type":"dahai","actor":0,"pai":"W","tsumogiri":false}
{"type":"reach_accepted","actor":0}
{"type":"tsumo","actor":1,"pai":"P"}
{"type":"dahai","actor":1,"pai":"P","tsumogiri":true}
{"type":"tsumo","actor":2,"pai":"F"}
{"type":"dahai","actor":2,"pai":"S","tsumogiri":false}
{"type":"hora","actor":0,"target":2,"pai":"S","scores":[36000,25000,14000,25000]}
{"type":"end_kyoku"}
{"type":"end_game"}
)json";
constexpr const char* kTwoKyokuMjaiWithForced =
    R"json({"type":"start_game","names":["Alice","Bob","Carol","Dave"]}
{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"N","tehais":[["2m","3m","4m","5mr","6m","7m","2p","3p","4p","5s","6s","7s","E"],["1m","1m","P","P","P","P","1s","2s","3s","7s","8s","9s","S"],["8m","9m","1p","2p","3p","4p","5p","6p","7p","8p","9p","W","F"],["2m","3m","4m","7m","8m","9m","1s","2s","3s","7p","8p","9p","C"]]}
{"type":"tsumo","actor":0,"pai":"1m"}
{"type":"reach","actor":0}
{"type":"dahai","actor":0,"pai":"1m","tsumogiri":true}
{"type":"reach_accepted","actor":0}
{"type":"pon","actor":1,"target":0,"pai":"1m","consumed":["1m","1m"]}
{"type":"dahai","actor":1,"pai":"S","tsumogiri":false}
{"type":"tsumo","actor":2,"pai":"W"}
{"type":"dahai","actor":2,"pai":"W","tsumogiri":true}
{"type":"tsumo","actor":3,"pai":"C"}
{"type":"dahai","actor":3,"pai":"C","tsumogiri":true}
{"type":"tsumo","actor":0,"pai":"9p"}
{"type":"dahai","actor":0,"pai":"9p","tsumogiri":true}
{"type":"tsumo","actor":1,"pai":"E"}
{"type":"dahai","actor":1,"pai":"E","tsumogiri":true}
{"type":"hora","actor":0,"target":1,"pai":"E","deltas":[8000,-8000,0,0]}
{"type":"end_kyoku"}
{"type":"start_kyoku","bakaze":"E","kyoku":2,"honba":0,"kyoutaku":0,"oya":1,"scores":[33000,17000,25000,25000],"dora_marker":"2p","tehais":[["1m","2m","3m","4m","5m","6m","1s","2s","3s","7s","8s","9s","E"],["2p","3p","4p","5p","6p","7p","2s","3s","4s","7m","8m","9m","S"],["1m","2m","3m","7m","8m","9m","1p","2p","3p","7p","8p","9p","W"],["4m","5m","6m","7m","8m","9m","4s","5s","6s","7s","8s","9s","N"]]}
{"type":"tsumo","actor":1,"pai":"9p"}
{"type":"dahai","actor":1,"pai":"S","tsumogiri":false}
{"type":"tsumo","actor":2,"pai":"W"}
{"type":"dahai","actor":2,"pai":"W","tsumogiri":true}
{"type":"ryukyoku","reason":"fanpai","scores":[33000,17000,25000,25000]}
{"type":"end_kyoku"}
{"type":"end_game"}
)json";

struct TempDirGuard {
    std::filesystem::path dir;

    explicit TempDirGuard(const char* tag) {
        const auto stamp =
            static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        dir = std::filesystem::temp_directory_path() /
            (std::string("hydra3_tpu_bc_test_") + tag + "_" + std::to_string(stamp));
        std::filesystem::create_directories(dir);
    }

    ~TempDirGuard() noexcept {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }

    TempDirGuard(const TempDirGuard&) = delete;
    TempDirGuard& operator=(const TempDirGuard&) = delete;
};

struct ReplayGuard {
    H3BcReplayV72Result res{};

    ~ReplayGuard() {
        h3_bc_replay_v72_free(&res);
    }
};

struct RefPrivqRow {
    std::vector<mahcu::u16> tok_pub;
    std::vector<mahcu::u16> priv_extra;
};

void write_file_text(const std::filesystem::path& path, const std::string& content);
std::string tenhou_filename(int idx);
void check_padded_tail(const BcTpuSlotBuffers& sl, int valid_count, int B, int E, int K, bool v73);
void check_privq_padded_tail(
    const BcTpuPrivqSlotBuffers& sl,
    int valid_count,
    int B_pq,
    int E,
    int K,
    bool v73
);
std::vector<RefPrivqRow> build_nonforced_ref_rows(
    const H3BcReplayV72Result& rep,
    const mahcu::Tables& tables
);
void verify_compact_privq_for_version(
    const std::string& tables_dir,
    const std::filesystem::path& train_dir,
    const std::filesystem::path& val_dir,
    const std::vector<RefPrivqRow>& ref_rows,
    std::size_t expected_raw_total,
    std::size_t expected_forced_total,
    int wire_version,
    int max_events
);
void verify_wire_parity_for_version(
    const std::string& tables_dir,
    const std::filesystem::path& single_dir,
    const H3BcReplayV72Result& rep,
    const mahcu::Tables& tables,
    int wire_version,
    int max_events
);
}  // namespace hydra3_tpu_tests::mahcu_tpu_bc_host
#endif  // HYDRA3_HAS_BC_RUST
