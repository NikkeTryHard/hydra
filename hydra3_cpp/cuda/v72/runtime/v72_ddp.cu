#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "hydra3/kernels/v8_heads_opt.cuh"
#include "hydra3/v71/bc_ddp.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/model.hpp"
#include "hydra3/v72/all_actions_qpriv.hpp"
#include "hydra3/v72/arch/gh200_opt.hpp"
#include "hydra3/v72/v72_ddp.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_rng.hpp"
#include "hydra3/v72/v72_wave4_ops.hpp"
#include "mahcu/aivat.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/packet_v72.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/wall.hpp"
#include "v72_critic_replay.cuh"
#include "v72_terminal_critic.cuh"

namespace hydra3::v72 {
bool read_v72_safetensors_metadata_gen(const std::string& path, std::int64_t& gen_out);

namespace {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

constexpr U32 kFullMask = 0xFFFFFFFFU;
constexpr int kMaxActV71 = 125;

void ck(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

volatile std::sig_atomic_t g_v72_ddp_preempt_requested = 0;

extern "C" void handle_v72_ddp_sigusr1(int) noexcept {
    g_v72_ddp_preempt_requested = 1;
}

struct ScopedDdpSigusr1Guard {
    struct sigaction prev_sa{};
    bool installed = false;

    ScopedDdpSigusr1Guard() noexcept {
        g_v72_ddp_preempt_requested = 0;
        struct sigaction sa{};
        sa.sa_handler = &handle_v72_ddp_sigusr1;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = SA_RESTART;
        if (::sigaction(SIGUSR1, &sa, &prev_sa) == 0) {
            installed = true;
        }
    }

    ScopedDdpSigusr1Guard(const ScopedDdpSigusr1Guard&) = delete;
    ScopedDdpSigusr1Guard& operator=(const ScopedDdpSigusr1Guard&) = delete;

    ~ScopedDdpSigusr1Guard() noexcept {
        if (installed) {
            static_cast<void>(::sigaction(SIGUSR1, &prev_sa, nullptr));
            installed = false;
        }
        g_v72_ddp_preempt_requested = 0;
    }
};

std::string resolve_ddp_critic_arch_name(const V72RlConfig& cfg) {
    if (cfg.critic_arch.empty() || cfg.critic_arch == "auto") {
        if (cfg.arch == "54m" || cfg.arch == "fast12m" || cfg.arch == "5m" ||
            cfg.arch == "5m_clean" || cfg.arch == "4m" || cfg.arch == "6m") {
            return cfg.arch;
        }
        return "14m";
    }
    return cfg.critic_arch;
}

struct DdpPosixFdGuard {
    int fd = -1;

    DdpPosixFdGuard() = default;

    explicit DdpPosixFdGuard(int f) noexcept : fd(f) {}

    DdpPosixFdGuard(const DdpPosixFdGuard&) = delete;
    DdpPosixFdGuard& operator=(const DdpPosixFdGuard&) = delete;

    ~DdpPosixFdGuard() {
        if (fd >= 0) {
            static_cast<void>(::close(fd));
            fd = -1;
        }
    }
};

void ddp_posix_write_all(int fd, const void* buf, Sz nbytes, const std::string& path) {
    const auto* ptr = static_cast<const std::uint8_t*>(buf);
    Sz rem = nbytes;
    while (rem > 0U) {
        const ssize_t w = ::write(fd, ptr, rem);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(
                "v72 ddp opt_state: write error on " + path + ": " + std::strerror(errno)
            );
        }
        if (w == 0) {
            throw std::runtime_error("v72 ddp opt_state: short write on " + path);
        }
        ptr += static_cast<Sz>(w);
        rem -= static_cast<Sz>(w);
    }
}

constexpr char kDdpOptStateMagic[8] = {'H', '3', 'V', '7', '2', 'O', 'P', 'T'};
constexpr U32 kDdpOptStateVersion = 2U;
constexpr U32 kDdpOptFlagMuon = 1U;
constexpr U32 kDdpOptFlagActorGpaZ = 2U;

struct DdpOptStateHeader {
    char magic[8] = {'H', '3', 'V', '7', '2', 'O', 'P', 'T'};
    U32 version = kDdpOptStateVersion;
    U32 use_muon = 0U;  // bit0 = use_muon, bit1 = has_actor_gpa_z (version >= 2)
    std::int64_t gen = 0;
    U64 total_decisions = 0ULL;
    std::int64_t actor_opt_step = 0;
    std::int64_t privq_opt_step = 0;
    U64 actor_total_numel = 0ULL;
    U64 actor_muon_numel = 0ULL;
    U64 actor_adamw_numel = 0ULL;
    U64 privq_total_numel = 0ULL;
    U64 privq_muon_numel = 0ULL;
    U64 privq_adamw_numel = 0ULL;
};

static_assert(sizeof(DdpOptStateHeader) == 96U, "DdpOptStateHeader must match 96-byte v72 schema");

struct DdpOptPtrs {
    float* am = nullptr;
    float* av = nullptr;
    float* qm = nullptr;
    float* qv = nullptr;
    V72OptState* a_muon = nullptr;
    V72OptState* q_muon = nullptr;
    float* actor_gpa_z = nullptr;
};

void save_v72_ddp_opt_state(
    const std::string& path,
    bool use_muon,
    int cur_gen,
    U64 total_decisions,
    int actor_opt_step,
    int privq_opt_step,
    const V72ModelParams& actor,
    const V72ModelParams& privq,
    const DdpOptPtrs& opt
) {
    const bool has_gpa_z = (opt.actor_gpa_z != nullptr && actor.total_numel > 0U);
    DdpOptStateHeader hdr{};
    hdr.version = kDdpOptStateVersion;
    hdr.use_muon = (use_muon ? kDdpOptFlagMuon : 0U) | (has_gpa_z ? kDdpOptFlagActorGpaZ : 0U);
    hdr.gen = static_cast<std::int64_t>(cur_gen);
    hdr.total_decisions = total_decisions;
    hdr.actor_opt_step = static_cast<std::int64_t>(actor_opt_step);
    hdr.privq_opt_step = static_cast<std::int64_t>(privq_opt_step);
    hdr.actor_total_numel = static_cast<U64>(actor.total_numel);
    hdr.actor_muon_numel = static_cast<U64>(actor.muon_numel);
    hdr.actor_adamw_numel = static_cast<U64>(actor.adamw_numel);
    hdr.privq_total_numel = static_cast<U64>(privq.total_numel);
    hdr.privq_muon_numel = static_cast<U64>(privq.muon_numel);
    hdr.privq_adamw_numel = static_cast<U64>(privq.adamw_numel);

    const Sz max_n = std::max(actor.total_numel, privq.total_numel);
    std::vector<float> h_buf(max_n);

    const std::string tmp_path = path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
    DdpPosixFdGuard guard(::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644));
    if (guard.fd < 0) {
        throw std::runtime_error(
            "v72 ddp save_opt_state: failed to open " + tmp_path + ": " + std::strerror(errno)
        );
    }
    auto write_dev_f32 = [&](const float* dev_ptr, Sz n, const char* tag) {
        if (n == 0U) {
            return;
        }
        ck(cudaMemcpy(h_buf.data(), dev_ptr, n * sizeof(float), cudaMemcpyDeviceToHost), tag);
        ddp_posix_write_all(guard.fd, h_buf.data(), n * sizeof(float), tmp_path);
    };
    try {
        ddp_posix_write_all(guard.fd, &hdr, sizeof(hdr), tmp_path);
        if (use_muon) {
            write_dev_f32(opt.a_muon->muon_m_f32, actor.muon_numel, "ddp opt save a_mm");
            write_dev_f32(opt.a_muon->adam_m_f32, actor.adamw_numel, "ddp opt save a_am");
            write_dev_f32(opt.a_muon->adam_v_f32, actor.adamw_numel, "ddp opt save a_av");
            write_dev_f32(opt.q_muon->muon_m_f32, privq.muon_numel, "ddp opt save q_mm");
            write_dev_f32(opt.q_muon->adam_m_f32, privq.adamw_numel, "ddp opt save q_am");
            write_dev_f32(opt.q_muon->adam_v_f32, privq.adamw_numel, "ddp opt save q_av");
        } else {
            write_dev_f32(opt.am, actor.total_numel, "ddp opt save a_m");
            write_dev_f32(opt.av, actor.total_numel, "ddp opt save a_v");
            write_dev_f32(opt.qm, privq.total_numel, "ddp opt save q_m");
            write_dev_f32(opt.qv, privq.total_numel, "ddp opt save q_v");
        }
        if (has_gpa_z) {
            write_dev_f32(opt.actor_gpa_z, actor.total_numel, "ddp opt save a_gpa_z");
        }
        if (::fsync(guard.fd) != 0) {
            throw std::runtime_error(
                "v72 ddp save_opt_state: fsync failed on " + tmp_path + ": " + std::strerror(errno)
            );
        }
        const int close_rc = ::close(guard.fd);
        guard.fd = -1;
        if (close_rc != 0) {
            throw std::runtime_error(
                "v72 ddp save_opt_state: close failed on " + tmp_path + ": " + std::strerror(errno)
            );
        }
        if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
            throw std::runtime_error(
                "v72 ddp save_opt_state: atomic rename failed " + tmp_path + " -> " + path + ": " +
                std::strerror(errno)
            );
        }
    } catch (...) {
        if (guard.fd >= 0) {
            static_cast<void>(::close(guard.fd));
            guard.fd = -1;
        }
        static_cast<void>(::unlink(tmp_path.c_str()));
        throw;
    }
}

void write_v72_ddp_checkpoint_meta_atomic(
    const std::string& path,
    int gen,
    U64 total_decisions,
    int actor_opt_step,
    int privq_opt_step,
    bool use_muon,
    bool from_scratch,
    int edm2_step = 0
) {
    char buf[384];
    const int n = std::snprintf(
        buf,
        sizeof(buf),
        "{\"gen\": %d, \"total_decisions\": %llu, \"actor_opt_step\": %d, \"privq_opt_step\": %d, "
        "\"edm2_step\": %d, \"use_muon\": %s, \"from_scratch\": %s}\n",
        gen,
        static_cast<unsigned long long>(total_decisions),
        actor_opt_step,
        privq_opt_step,
        edm2_step,
        use_muon ? "true" : "false",
        from_scratch ? "true" : "false"
    );
    if (n <= 0 || static_cast<Sz>(n) >= sizeof(buf)) {
        throw std::runtime_error("v72 ddp write_checkpoint_meta: failed to format JSON payload");
    }
    const std::string tmp_path = path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
    DdpPosixFdGuard guard(::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644));
    if (guard.fd < 0) {
        throw std::runtime_error(
            "v72 ddp write_checkpoint_meta: failed to open " + tmp_path + ": " +
            std::strerror(errno)
        );
    }
    try {
        ddp_posix_write_all(guard.fd, buf, static_cast<Sz>(n), tmp_path);
        if (::fsync(guard.fd) != 0) {
            throw std::runtime_error(
                "v72 ddp write_checkpoint_meta: fsync failed on " + tmp_path + ": " +
                std::strerror(errno)
            );
        }
        const int close_rc = ::close(guard.fd);
        guard.fd = -1;
        if (close_rc != 0) {
            throw std::runtime_error(
                "v72 ddp write_checkpoint_meta: close failed on " + tmp_path + ": " +
                std::strerror(errno)
            );
        }
        if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
            throw std::runtime_error(
                "v72 ddp write_checkpoint_meta: atomic rename failed " + tmp_path + " -> " + path +
                ": " + std::strerror(errno)
            );
        }
    } catch (...) {
        if (guard.fd >= 0) {
            static_cast<void>(::close(guard.fd));
            guard.fd = -1;
        }
        static_cast<void>(::unlink(tmp_path.c_str()));
        throw;
    }
}

struct DdpOptStemExpandSpec {
    bool active = false;
    Sz stem_rel_off = 0U;
    Sz rows = 0U;
    Sz src_cols = 0U;
    Sz dst_cols = 0U;
    bool is_privq = false;
};

DdpOptStemExpandSpec resolve_ddp_opt_stem_expand(
    const V72ModelParams& model,
    U64 file_total,
    U64 file_muon,
    U64 file_adamw,
    const char* role,
    const std::string& path
) {
    if (file_total == static_cast<U64>(model.total_numel) &&
        file_muon == static_cast<U64>(model.muon_numel) &&
        file_adamw == static_cast<U64>(model.adamw_numel)) {
        return {};
    }
    const V72TensorSlice* stem_sl = nullptr;
    for (const auto& sl : model.slices) {
        if (sl.name == "stem.w") {
            stem_sl = &sl;
            break;
        }
    }
    const bool can_try_v5_v6 = (file_muon == static_cast<U64>(model.muon_numel)) &&
        (stem_sl != nullptr) && (stem_sl->shape.size() == 2U) &&
        (stem_sl->offset >= model.muon_numel);
    if (can_try_v5_v6) {
        const Sz rows = stem_sl->shape[0];
        const Sz dst_cols = stem_sl->shape[1];
        const bool is_privq = model.cfg.is_priv_qcritic;
        const bool valid_v6_cols =
            (!is_privq && dst_cols == 128U) || (is_privq && dst_cols == 144U);
        const Sz src_cols = is_privq ? 128U : 112U;
        const Sz stem_rel_off = stem_sl->offset - model.muon_numel;
        const Sz delta = 16U * rows;
        const bool aligned_stem = rows > 0U && stem_sl->numel == rows * dst_cols &&
            ((rows * src_cols) % 32U) == 0U && ((rows * dst_cols) % 32U) == 0U;
        if (valid_v6_cols && aligned_stem &&
            file_adamw + static_cast<U64>(delta) == static_cast<U64>(model.adamw_numel) &&
            file_total + static_cast<U64>(delta) == static_cast<U64>(model.total_numel) &&
            file_adamw >= static_cast<U64>(stem_rel_off + rows * src_cols)) {
            std::printf(
                "[v72 ddp load_opt_state] expanding %s stem.w moments v5->v6 [%zu,%zu] -> "
                "[%zu,%zu] (+%zu floats, adamw %llu->%zu) from %s\n",
                role,
                rows,
                src_cols,
                rows,
                dst_cols,
                delta,
                static_cast<unsigned long long>(file_adamw),
                model.adamw_numel,
                path.c_str()
            );
            std::fflush(stdout);
            return {true, stem_rel_off, rows, src_cols, dst_cols, is_privq};
        }
    }
    throw std::runtime_error(
        std::string("v72 ddp load_opt_state: ") + role + " shape mismatch in " + path +
        " (file total=" + std::to_string(file_total) + " muon=" + std::to_string(file_muon) +
        " adamw=" + std::to_string(file_adamw) + ", runtime total=" +
        std::to_string(model.total_numel) + " muon=" + std::to_string(model.muon_numel) +
        " adamw=" + std::to_string(model.adamw_numel) + ")"
    );
}

DdpOptStateHeader load_v72_ddp_opt_state(
    const std::string& path,
    bool use_muon,
    int expected_start_gen,
    const V72ModelParams& actor,
    const V72ModelParams& privq,
    const DdpOptPtrs& opt
) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("v72 ddp load_opt_state: cannot open " + path);
    }
    DdpOptStateHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), static_cast<std::streamsize>(sizeof(hdr)));
    if (!in.good()) {
        throw std::runtime_error("v72 ddp load_opt_state: truncated header in " + path);
    }
    if (std::memcmp(hdr.magic, kDdpOptStateMagic, sizeof(kDdpOptStateMagic)) != 0) {
        throw std::runtime_error("v72 ddp load_opt_state: invalid schema magic in " + path);
    }
    if (hdr.version != 1U && hdr.version != kDdpOptStateVersion) {
        throw std::runtime_error(
            "v72 ddp load_opt_state: unsupported schema version " + std::to_string(hdr.version) +
            " in " + path
        );
    }
    if (expected_start_gen > 1 && hdr.gen != static_cast<std::int64_t>(expected_start_gen - 1)) {
        throw std::runtime_error(
            "v72 ddp load_opt_state: gen mismatch in " + path + " (file gen=" +
            std::to_string(hdr.gen) + ", expected " + std::to_string(expected_start_gen - 1) +
            " for start_gen=" + std::to_string(expected_start_gen) + ")"
        );
    }
    const bool file_muon = ((hdr.use_muon & kDdpOptFlagMuon) != 0U);
    const bool file_has_gpa_z =
        (hdr.version >= 2U) && ((hdr.use_muon & kDdpOptFlagActorGpaZ) != 0U);
    if (file_muon != use_muon) {
        throw std::runtime_error(
            "v72 ddp load_opt_state: optimizer mode mismatch in " + path +
            " (file use_muon=" + std::to_string(file_muon ? 1 : 0) +
            ", runtime use_muon=" + std::to_string(use_muon ? 1 : 0) + ")"
        );
    }
    const DdpOptStemExpandSpec actor_exp = resolve_ddp_opt_stem_expand(
        actor,
        hdr.actor_total_numel,
        hdr.actor_muon_numel,
        hdr.actor_adamw_numel,
        "actor",
        path
    );
    const DdpOptStemExpandSpec privq_exp = resolve_ddp_opt_stem_expand(
        privq,
        hdr.privq_total_numel,
        hdr.privq_muon_numel,
        hdr.privq_adamw_numel,
        "privq",
        path
    );
    if (hdr.actor_opt_step < 0 || hdr.privq_opt_step < 0 ||
        hdr.actor_opt_step > static_cast<std::int64_t>(INT_MAX) ||
        hdr.privq_opt_step > static_cast<std::int64_t>(INT_MAX)) {
        throw std::runtime_error("v72 ddp load_opt_state: invalid step counts in " + path);
    }
    const U64 base_floats = use_muon
        ? (hdr.actor_muon_numel + 2ULL * hdr.actor_adamw_numel + hdr.privq_muon_numel +
           2ULL * hdr.privq_adamw_numel)
        : (2ULL * hdr.actor_total_numel + 2ULL * hdr.privq_total_numel);
    const U64 expected_floats = base_floats + (file_has_gpa_z ? hdr.actor_total_numel : 0ULL);
    const U64 expected_bytes =
        static_cast<U64>(sizeof(hdr)) + expected_floats * static_cast<U64>(sizeof(float));
    in.seekg(0, std::ios::end);
    const std::streamoff end_pos = in.tellg();
    if (end_pos < 0 || static_cast<U64>(end_pos) != expected_bytes) {
        throw std::runtime_error(
            "v72 ddp load_opt_state: payload size mismatch in " + path + " (expected " +
            std::to_string(expected_bytes) + " bytes)"
        );
    }
    in.seekg(static_cast<std::streamoff>(sizeof(hdr)), std::ios::beg);

    const Sz max_n = std::max(actor.total_numel, privq.total_numel);
    std::vector<float> h_buf(max_n);
    std::vector<float> h_exp;
    auto read_dev_f32 = [&](float* dev_ptr,
                            Sz file_n,
                            Sz dst_n,
                            const DdpOptStemExpandSpec& exp,
                            Sz region_b_base_off,
                            const char* tag,
                            bool require_nonneg) {
        if (dst_n == 0U) {
            return;
        }
        if (file_n > 0U) {
            in.read(
                reinterpret_cast<char*>(h_buf.data()),
                static_cast<std::streamsize>(file_n * sizeof(float))
            );
            if (!in.good()) {
                throw std::runtime_error("v72 ddp load_opt_state: truncated payload in " + path);
            }
            for (Sz k = 0U; k < file_n; ++k) {
                const float val = h_buf[k];
                if (!std::isfinite(val) || (require_nonneg && val < 0.0F)) {
                    throw std::runtime_error(
                        std::string("v72 ddp load_opt_state: invalid moment value in ") + tag +
                        " at index " + std::to_string(k) + " in " + path
                    );
                }
            }
        }
        if (!exp.active) {
            ck(cudaMemcpy(dev_ptr, h_buf.data(), dst_n * sizeof(float), cudaMemcpyHostToDevice),
               tag);
            return;
        }
        h_exp.assign(dst_n, 0.0F);
        const Sz stem_off = region_b_base_off + exp.stem_rel_off;
        const Sz old_stem_n = exp.rows * exp.src_cols;
        const Sz new_stem_n = exp.rows * exp.dst_cols;
        const Sz tail_n = file_n - (stem_off + old_stem_n);
        if (stem_off > 0U) {
            std::memcpy(h_exp.data(), h_buf.data(), stem_off * sizeof(float));
        }
        for (Sz r = 0U; r < exp.rows; ++r) {
            const float* src_row = h_buf.data() + stem_off + r * exp.src_cols;
            float* dst_row = h_exp.data() + stem_off + r * exp.dst_cols;
            std::memcpy(dst_row, src_row, 112U * sizeof(float));
            if (exp.is_privq) {
                std::memcpy(dst_row + 128U, src_row + 112U, 16U * sizeof(float));
            }
        }
        if (tail_n > 0U) {
            std::memcpy(
                h_exp.data() + stem_off + new_stem_n,
                h_buf.data() + stem_off + old_stem_n,
                tail_n * sizeof(float)
            );
        }
        ck(cudaMemcpy(dev_ptr, h_exp.data(), dst_n * sizeof(float), cudaMemcpyHostToDevice), tag);
    };
    const DdpOptStemExpandSpec no_exp{};
    if (use_muon) {
        read_dev_f32(
            opt.a_muon->muon_m_f32,
            static_cast<Sz>(hdr.actor_muon_numel),
            actor.muon_numel,
            no_exp,
            0U,
            "ddp opt load a_mm",
            false
        );
        read_dev_f32(
            opt.a_muon->adam_m_f32,
            static_cast<Sz>(hdr.actor_adamw_numel),
            actor.adamw_numel,
            actor_exp,
            0U,
            "ddp opt load a_am",
            false
        );
        read_dev_f32(
            opt.a_muon->adam_v_f32,
            static_cast<Sz>(hdr.actor_adamw_numel),
            actor.adamw_numel,
            actor_exp,
            0U,
            "ddp opt load a_av",
            true
        );
        read_dev_f32(
            opt.q_muon->muon_m_f32,
            static_cast<Sz>(hdr.privq_muon_numel),
            privq.muon_numel,
            no_exp,
            0U,
            "ddp opt load q_mm",
            false
        );
        read_dev_f32(
            opt.q_muon->adam_m_f32,
            static_cast<Sz>(hdr.privq_adamw_numel),
            privq.adamw_numel,
            privq_exp,
            0U,
            "ddp opt load q_am",
            false
        );
        read_dev_f32(
            opt.q_muon->adam_v_f32,
            static_cast<Sz>(hdr.privq_adamw_numel),
            privq.adamw_numel,
            privq_exp,
            0U,
            "ddp opt load q_av",
            true
        );
    } else {
        read_dev_f32(
            opt.am,
            static_cast<Sz>(hdr.actor_total_numel),
            actor.total_numel,
            actor_exp,
            actor.muon_numel,
            "ddp opt load a_m",
            false
        );
        read_dev_f32(
            opt.av,
            static_cast<Sz>(hdr.actor_total_numel),
            actor.total_numel,
            actor_exp,
            actor.muon_numel,
            "ddp opt load a_v",
            true
        );
        read_dev_f32(
            opt.qm,
            static_cast<Sz>(hdr.privq_total_numel),
            privq.total_numel,
            privq_exp,
            privq.muon_numel,
            "ddp opt load q_m",
            false
        );
        read_dev_f32(
            opt.qv,
            static_cast<Sz>(hdr.privq_total_numel),
            privq.total_numel,
            privq_exp,
            privq.muon_numel,
            "ddp opt load q_v",
            true
        );
    }
    if (file_has_gpa_z) {
        if (opt.actor_gpa_z != nullptr) {
            read_dev_f32(
                opt.actor_gpa_z,
                static_cast<Sz>(hdr.actor_total_numel),
                actor.total_numel,
                actor_exp,
                actor.muon_numel,
                "ddp opt load a_gpa_z",
                false
            );
        } else if (hdr.actor_total_numel > 0U) {
            const Sz file_n = static_cast<Sz>(hdr.actor_total_numel);
            in.read(
                reinterpret_cast<char*>(h_buf.data()),
                static_cast<std::streamsize>(file_n * sizeof(float))
            );
            if (!in.good()) {
                throw std::runtime_error(
                    "v72 ddp load_opt_state: truncated actor_gpa_z payload in " + path
                );
            }
        }
    } else if (opt.actor_gpa_z != nullptr && actor.total_numel > 0U) {
        ck(cudaMemcpy(
               opt.actor_gpa_z,
               actor.master_f32,
               actor.total_numel * sizeof(float),
               cudaMemcpyDeviceToDevice
           ),
           "ddp opt fallback init a_gpa_z");
    }
    return hdr;
}

void prune_ddp_edm2_step_snaps(
    const std::string& out_dir,
    const std::string& edm2_key,
    int max_snaps
) {
    if (max_snaps <= 0) {
        return;
    }
    const std::string prefix = "actor." + edm2_key + ".gen";
    const std::string suffix = ".safetensors";
    std::vector<std::pair<std::int64_t, std::filesystem::path>> snaps;
    std::error_code ec;
    for (const auto& ent : std::filesystem::directory_iterator(out_dir, ec)) {
        if (!ent.is_regular_file(ec)) {
            continue;
        }
        const std::string fn = ent.path().filename().string();
        if (fn.size() <= prefix.size() + suffix.size()) {
            continue;
        }
        if (fn.compare(0U, prefix.size(), prefix) != 0 ||
            fn.compare(fn.size() - suffix.size(), suffix.size(), suffix) != 0) {
            continue;
        }
        const std::string num_s =
            fn.substr(prefix.size(), fn.size() - prefix.size() - suffix.size());
        bool all_digits = !num_s.empty();
        for (char ch : num_s) {
            if (ch < '0' || ch > '9') {
                all_digits = false;
                break;
            }
        }
        if (!all_digits) {
            continue;
        }
        snaps.emplace_back(std::stoll(num_s), ent.path());
    }
    if (snaps.size() <= static_cast<Sz>(max_snaps)) {
        return;
    }
    std::sort(snaps.begin(), snaps.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.first < rhs.first;
    });
    const Sz drop_n = snaps.size() - static_cast<Sz>(max_snaps);
    for (Sz i = 0U; i < drop_n; ++i) {
        std::filesystem::remove(snaps[i].second, ec);
    }
}

void apply_ddp_smooth_gpa_step(
    V72ModelParams& actor,
    float* gpa_z_f32,
    const float* y_old_f32,
    const float* init_or_anc_f32,
    const U32* nonfinite_dev,
    const std::uint8_t* full_wd_mask,
    const V72RlConfig& cfg,
    float cur_actor_lr,
    float eff_adam_wd,
    float eff_l2_init_wd,
    float cur_v73_lr_mult,
    cudaStream_t stream
) {
    RlSmoothGpaEq12Args ga{};
    ga.y_f32 = actor.master_f32;
    ga.y_bf16_opt = actor.weight_bf16;
    ga.z_f32 = gpa_z_f32;
    ga.y_old_f32 = y_old_f32;
    ga.init_f32_opt = init_or_anc_f32;
    ga.nonfinite_dev_opt = nonfinite_dev;
    ga.live_mask4_opt = actor.adam_live_lane_mask4;
    ga.wd_mask4_opt = actor.adam_wd_lane_mask4;
    ga.v73_mask4_opt = actor.adam_v73_lane_mask4;
    ga.full_wd_mask_opt = full_wd_mask;
    ga.total_numel = actor.total_numel;
    ga.muon_numel = actor.muon_numel;
    const Sz w_sq = static_cast<Sz>(actor.cfg.width) * static_cast<Sz>(actor.cfg.width);
    if (actor.f32.w_sb1 != nullptr) {
        ga.sb1_beg = static_cast<Sz>(actor.f32.w_sb1 - actor.master_f32);
        ga.sb1_end = ga.sb1_beg + w_sq;
    }
    if (actor.f32.w_sb2 != nullptr) {
        ga.sb2_beg = static_cast<Sz>(actor.f32.w_sb2 - actor.master_f32);
        ga.sb2_end = ga.sb2_beg + w_sq;
    }
    if (actor.f32.w_hero_seat != nullptr) {
        ga.hero_beg = static_cast<Sz>(actor.f32.w_hero_seat - actor.master_f32);
        ga.hero_end = ga.hero_beg + w_sq;
    }
    if (actor.cfg.enable_event_gru) {
        const Sz dw_n =
            static_cast<Sz>(actor.cfg.event_conv_k) * static_cast<Sz>(actor.cfg.event_dim);
        if (actor.f32.eg_dw1_w != nullptr) {
            ga.dw1_beg = static_cast<Sz>(actor.f32.eg_dw1_w - actor.master_f32);
            ga.dw1_end = ga.dw1_beg + dw_n;
        }
        if (actor.f32.eg_dw2_w != nullptr) {
            ga.dw2_beg = static_cast<Sz>(actor.f32.eg_dw2_w - actor.master_f32);
            ga.dw2_end = ga.dw2_beg + dw_n;
        }
    }
    ga.mu_x = cfg.actor_gpa_mu_x;
    ga.mu_y = cfg.actor_gpa_mu_y;
    ga.lr_muon = cur_actor_lr * cfg.muon_lr_ratio;
    ga.lr_adamw = cur_actor_lr;
    ga.muon_wd = cfg.muon_wd;
    ga.adam_wd = eff_adam_wd;
    ga.l2_init_wd = eff_l2_init_wd;
    ga.dw_lr_mult = cfg.event_gru_dw_lr_mult;
    ga.v73_lr_mult = cur_v73_lr_mult;
    ga.use_muon = cfg.use_muon;
    launch_v72_smooth_gpa_eq12(ga, cfg.cautious_wd, stream);

    const int W = actor.cfg.width;
    if (actor.f32.w_sb1 != nullptr) {
        hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
            W,
            W,
            actor.f32.w_sb1,
            actor.bf16.w_sb1,
            1.0e-6F,
            stream,
            nonfinite_dev
        );
        hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
            W,
            W,
            gpa_z_f32 + ga.sb1_beg,
            nullptr,
            1.0e-6F,
            stream,
            nonfinite_dev
        );
    }
    if (actor.f32.w_sb2 != nullptr) {
        hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
            W,
            W,
            actor.f32.w_sb2,
            actor.bf16.w_sb2,
            1.0e-6F,
            stream,
            nonfinite_dev
        );
        hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
            W,
            W,
            gpa_z_f32 + ga.sb2_beg,
            nullptr,
            1.0e-6F,
            stream,
            nonfinite_dev
        );
    }
    if (actor.cfg.enable_s3_equiv) {
        v72_project_s3_equiv(actor, stream);
        v72_project_s3_equiv_flat(actor, gpa_z_f32, stream);
    }
}

struct EvalEmaSaveGuardDdp {
    V72ModelParams& actor;
    float* saved_ema = nullptr;

    EvalEmaSaveGuardDdp(V72ModelParams& a, float* eval_ema_f32) noexcept : actor(a) {
        if (eval_ema_f32 != nullptr) {
            saved_ema = actor.ema_f32;
            actor.ema_f32 = eval_ema_f32;
        }
    }

    EvalEmaSaveGuardDdp(const EvalEmaSaveGuardDdp&) = delete;
    EvalEmaSaveGuardDdp& operator=(const EvalEmaSaveGuardDdp&) = delete;

    ~EvalEmaSaveGuardDdp() noexcept {
        if (saved_ema != nullptr) {
            actor.ema_f32 = saved_ema;
        }
    }
};

void apply_muon_recipe_cfg_ddp(const V72RlConfig& cfg, V72OptConfig& ocfg) noexcept {
    ocfg.adam_beta2 = cfg.adam_beta2;
    ocfg.cautious_mask = cfg.cautious_adamw;
    ocfg.cautious_wd = cfg.cautious_wd;
    ocfg.bf16_ns = cfg.bf16_ns;
    if constexpr (requires { ocfg.ns_mode; }) {
        if (cfg.ns_mode == "polar5" || cfg.ns_mode == "polar") {
            ocfg.ns_mode = V72NsMode::PolarExpress5;
            if constexpr (requires { ocfg.per_head_pion; }) {
                ocfg.per_head_pion = false;
            }
        } else if (cfg.ns_mode == "pion23") {
            ocfg.ns_mode = V72NsMode::Pion23;
            if constexpr (requires { ocfg.per_head_pion; }) {
                ocfg.per_head_pion = false;
            }
        } else if (cfg.ns_mode == "pion32") {
            ocfg.ns_mode = V72NsMode::Pion32;
            if constexpr (requires { ocfg.per_head_pion; }) {
                ocfg.per_head_pion = false;
            }
        } else {
            ocfg.ns_mode = V72NsMode::Pion32;
            if constexpr (requires { ocfg.per_head_pion; }) {
                ocfg.per_head_pion = true;
            }
        }
    }
    if constexpr (requires { ocfg.enable_hyperball; }) {
        ocfg.enable_hyperball = cfg.enable_hyperball;
    }
    ocfg.event_gru_dw_lr_mult = cfg.event_gru_dw_lr_mult;
}

double edm2_sigma_rel_to_gamma_ddp(double sigma_rel) {
    if (!std::isfinite(sigma_rel) || !(sigma_rel > 0.0)) {
        throw std::invalid_argument("v72 ddp edm2 sigma_rel must be finite and > 0");
    }
    const double target = sigma_rel * sigma_rel;
    if (target >= (1.0 / 12.0)) {
        return 0.0;
    }
    double lo = 0.0;
    double hi = 1.0e6;
    for (int it = 0; it < 64; ++it) {
        const double mid = 0.5 * (lo + hi);
        const double val = (mid + 1.0) / (((mid + 2.0) * (mid + 2.0)) * (mid + 3.0));
        if (val > target) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

float edm2_power_ema_beta_ddp(int step, double gamma) noexcept {
    const int t = std::max(1, step);
    if (t <= 1) {
        return 0.0F;
    }
    return static_cast<float>(std::pow(1.0 - 1.0 / static_cast<double>(t), gamma + 1.0));
}

std::string edm2_key_for_sigma_ddp(float sigma) {
    const double s = static_cast<double>(sigma);
    constexpr double kMaxSigmaRel = 0.2886751345948129;
    if (!std::isfinite(s) || !(s > 0.0) || !(s < kMaxSigmaRel)) {
        throw std::invalid_argument(
            "v72 ddp edm2 sigma_rel must be finite and in (0, sqrt(1/12)), got " + std::to_string(s)
        );
    }
    const double scaled = s * 100.0;
    const double rounded = std::round(scaled);
    char buf[32];
    if (std::fabs(scaled - rounded) < 1.0e-6) {
        std::snprintf(buf, sizeof(buf), "edm2_%03d", static_cast<int>(rounded));
        return std::string(buf);
    }
    std::snprintf(buf, sizeof(buf), "%.4f", s);
    std::string raw(buf);
    while (!raw.empty() && raw.back() == '0') {
        raw.pop_back();
    }
    std::string out = "edm2_";
    for (char ch : raw) {
        if (ch != '.') {
            out.push_back(ch);
        }
    }
    return out;
}

float v73_new_layer_lr_mult_for_gen_ddp(int gen, float base_mult, int warmup_gens = 320) noexcept {
    if (std::fabs(base_mult - 1.0F) <= 1.0e-7F) {
        return 1.0F;
    }
    if (warmup_gens <= 0) {
        return base_mult;
    }
    if (gen > warmup_gens) {
        return 1.0F;
    }
    const float frac = std::min(
        1.0F,
        static_cast<float>(std::max(0, gen - 1)) / static_cast<float>(std::max(1, warmup_gens))
    );
    return base_mult + frac * (1.0F - base_mult);
}

V72ModelConfig make_ddp_rl_actor_cfg(const V72RlConfig& cfg) {
    V72ModelConfig c = v72_actor_config_from_name(cfg.arch);
    if (cfg.wire_version >= 7) {
        c.wire_version = cfg.wire_version;
    }
    if (cfg.max_events > 0) {
        c.max_events = cfg.max_events;
    } else if (c.is_v73_wire() && c.max_events < kV73MaxEvents) {
        c.max_events = kV73MaxEvents;
    }
    c.directed_graph_bias = cfg.directed_graph_bias;
    c.enable_s3_equiv = cfg.enable_s3_equiv;
    c.enable_cand_direct = cfg.enable_cand_direct && c.is_v73_wire();
    c.enable_cand_target = (cfg.cand_target_weight > 0.0F);
    if (cfg.actor_qpub_rank4_weight > 0.0F && !cfg.dist_q_rank4) {
        throw std::invalid_argument(
            "run_v72_stage2a_ppo_ddp: actor_qpub_rank4_weight > 0 requires --dist-q-rank4"
        );
    }
    c.enable_actor_q_pub_rank4 = (cfg.actor_qpub_rank4_weight > 0.0F);
    c.enable_reading_heads = (cfg.reading_target_weight > 0.0F) || (cfg.reading_target_end > 0.0F);
    return c;
}

V72ModelConfig make_ddp_rl_privq_cfg(const V72RlConfig& cfg, const V72ModelConfig& acfg) {
    V72ModelConfig q = v72_privq_config_from_names(cfg.critic_arch, cfg.arch);
    q.enable_dist_q_rank4 = cfg.dist_q_rank4;
    q.privq_factorization_a = cfg.privq_factorization_a;
    if (acfg.is_v73_wire()) {
        q.wire_version = acfg.wire_version;
    }
    q.max_events = acfg.effective_max_events();
    q.directed_graph_bias = cfg.directed_graph_bias;
    q.enable_s3_equiv = cfg.enable_s3_equiv;
    q.enable_cand_direct = false;
    q.enable_cand_target = false;
    q.enable_reading_heads = false;
    return q;
}

void update_tether_eb_cstar_ddp(
    const double sum_num[4],
    const double sum_den[4],
    double ema_num[4],
    double ema_den[4],
    bool has_ema[4],
    float cstar_cat[4]
) noexcept {
    for (int k = 0; k < 4; ++k) {
        if (sum_den[k] > 1.0e-12) {
            if (!has_ema[k]) {
                ema_num[k] = sum_num[k];
                ema_den[k] = sum_den[k];
                has_ema[k] = true;
            } else {
                ema_num[k] = 0.85 * ema_num[k] + 0.15 * sum_num[k];
                ema_den[k] = 0.85 * ema_den[k] + 0.15 * sum_den[k];
            }
        }
    }
    double tot_num = 0.0;
    double tot_den = 0.0;
    int active_k = 0;
    for (int k = 0; k < 4; ++k) {
        if (has_ema[k] && ema_den[k] > 1.0e-12) {
            tot_num += ema_num[k];
            tot_den += ema_den[k];
            ++active_k;
        }
    }
    if (active_k == 0 || tot_den <= 1.0e-12) {
        return;
    }
    const double c_pool = std::clamp(tot_num / tot_den, 0.0, 1.0);
    const double d0 = 0.05 * (tot_den / static_cast<double>(active_k));
    for (int k = 0; k < 4; ++k) {
        if (has_ema[k] && ema_den[k] > 1.0e-12) {
            const double c_eb = (ema_num[k] + d0 * c_pool) / (ema_den[k] + d0);
            cstar_cat[k] = std::clamp(static_cast<float>(c_eb), 0.0F, 1.0F);
        } else {
            cstar_cat[k] = static_cast<float>(c_pool);
        }
    }
}

int compute_imag_cap_ddp(int games, int horizon) {
    const std::int64_t dec = static_cast<std::int64_t>(games) * static_cast<std::int64_t>(horizon);
    const int raw = static_cast<int>(dec / 16LL);
    const int aligned = (raw + 31) & ~31;
    const int dec_cap = static_cast<int>((dec / 64LL + 31LL) & ~31LL);
    const int upper = std::max(4096, std::max(games * 4, dec_cap));
    return std::max(64, std::min(upper, aligned));
}

int pick_imag_pad_batch_ddp(int chunk, int chunk_max, int avail_rows) noexcept {
    const int lim = std::min(chunk_max, avail_rows);
    if (chunk >= lim) {
        return chunk;
    }
    int pad_b = chunk;
    if (chunk <= 256) {
        pad_b = 256;
    } else if (chunk <= 512) {
        pad_b = 512;
    } else if (chunk <= 1024) {
        pad_b = 1024;
    } else {
        pad_b = 2048;
    }
    if (pad_b > lim) {
        return (lim >= 256) ? lim : chunk;
    }
    return std::max(chunk, pad_b);
}

bool wait_for_ddp_mid_eval_handshake(
    const std::string& out_dir,
    int gen,
    V72ModelParams& actor,
    V72ModelParams& privq,
    float* eval_ema_f32,
    const std::map<std::string, std::string>& actor_ema_meta,
    const std::map<std::string, std::string>& actor_eval_ema_meta,
    const std::map<std::string, std::string>& privq_ema_meta,
    cudaStream_t stream,
    std::chrono::steady_clock::time_point& t_start
) {
    const auto pause_t0 = std::chrono::steady_clock::now();
    ck(cudaStreamSynchronize(stream), "sync ddp mid-eval");
    const std::filesystem::path eval_dir = std::filesystem::path(out_dir) / "evals";
    std::filesystem::create_directories(eval_dir);
    char tag_buf[32];
    std::snprintf(tag_buf, sizeof(tag_buf), "gen%04d", gen);
    const std::string tag(tag_buf);
    const std::string ckpt = out_dir + "/actor.ema." + tag + ".safetensors";
    actor.save_safetensors(ckpt, true, &actor_ema_meta);
    std::string eval_ckpt = ckpt;
    if (eval_ema_f32 != nullptr) {
        eval_ckpt = out_dir + "/actor.eval_ema." + tag + ".safetensors";
        EvalEmaSaveGuardDdp ema_guard(actor, eval_ema_f32);
        actor.save_safetensors(eval_ckpt, true, &actor_eval_ema_meta);
    }
    const std::string privq_ckpt = out_dir + "/privq.ema." + tag + ".safetensors";
    privq.save_safetensors(privq_ckpt, true, &privq_ema_meta);
    if (g_v72_ddp_preempt_requested != 0) {
        t_start += std::chrono::steady_clock::now() - pause_t0;
        std::printf(
            "[ppo-v72-ddp mid-eval] SIGUSR1 received before eval request at gen %d; aborting wait "
            "for preemption flush.\n",
            gen
        );
        std::fflush(stdout);
        return false;
    }
    const std::filesystem::path done_path = eval_dir / (".eval_done_" + tag);
    const std::filesystem::path fail_path = eval_dir / (".eval_fail_" + tag);
    const std::filesystem::path req_tmp = eval_dir / (".eval_req_" + tag + ".tmp");
    const std::filesystem::path req_path = eval_dir / (".eval_req_" + tag);
    std::error_code ec;
    std::filesystem::remove(done_path, ec);
    std::filesystem::remove(fail_path, ec);
    {
        std::ofstream reqf(req_tmp, std::ios::trunc);
        reqf << gen << "\n" << eval_ckpt << "\n";
        reqf.flush();
    }
    std::filesystem::rename(req_tmp, req_path);
    std::printf("[ppo-v72-ddp mid-eval] paused at gen %d waiting for %s\n", gen, done_path.c_str());
    std::fflush(stdout);
    while (!std::filesystem::exists(done_path)) {
        if (g_v72_ddp_preempt_requested != 0) {
            const auto pause_dur = std::chrono::steady_clock::now() - pause_t0;
            t_start += pause_dur;
            const double pause_sec = std::chrono::duration<double>(pause_dur).count();
            std::printf(
                "[ppo-v72-ddp mid-eval] SIGUSR1 received while waiting for %s after %.1fs; "
                "aborting wait for preemption flush.\n",
                done_path.c_str(),
                pause_sec
            );
            std::fflush(stdout);
            return false;
        }
        if (std::filesystem::exists(fail_path)) {
            throw std::runtime_error("ppo-v72-ddp mid-eval failed at " + tag);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    const auto pause_dur = std::chrono::steady_clock::now() - pause_t0;
    t_start += pause_dur;
    const double pause_sec = std::chrono::duration<double>(pause_dur).count();
    std::printf("[ppo-v72-ddp mid-eval] resumed gen %d after %.1fs\n", gen, pause_sec);
    std::fflush(stdout);
    return (g_v72_ddp_preempt_requested == 0);
}

template <typename Fn>
void run_ranks(const std::vector<int>& devs, bool sequential, Fn&& fn) {
    const int W = static_cast<int>(devs.size());
    if (sequential || W <= 1) {
        for (int r = 0; r < W; ++r) {
            ck(cudaSetDevice(devs[static_cast<Sz>(r)]), "ddp setDevice");
            fn(r);
        }
        return;
    }
    std::vector<std::exception_ptr> errs(static_cast<Sz>(W), nullptr);
    std::vector<std::thread> th;
    th.reserve(static_cast<Sz>(W));
    for (int r = 0; r < W; ++r) {
        th.emplace_back([&, r]() {
            try {
                ck(cudaSetDevice(devs[static_cast<Sz>(r)]), "ddp setDevice");
                fn(r);
            } catch (...) {
                errs[static_cast<Sz>(r)] = std::current_exception();
            }
        });
    }
    for (auto& t : th) {
        t.join();
    }
    for (auto& e : errs) {
        if (e) {
            std::rethrow_exception(e);
        }
    }
}

struct DdpCompactArgs {
    const std::int8_t* dense_desc = nullptr;
    const std::int32_t* event_lens = nullptr;
    std::int8_t* compact_desc = nullptr;
    U32* offsets_out = nullptr;
    std::uint8_t* lc_out = nullptr;
    U32* d_tc2 = nullptr;  // [2] {total_cands, max_evlen}
    int games = 0;
    U32 cap_cands = 0U;
    const std::uint16_t* dense_cand_feat = nullptr;  // optional [games, 125, 16] BF16 (wire v7)
    std::uint16_t* compact_cand_feat = nullptr;  // optional [cap_cands, 16] BF16 (wire v7)
};

__global__ void __launch_bounds__(128, 6) v72_ddp_compact_desc_kernel(DdpCompactArgs a) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = static_cast<int>(blockIdx.x) * 4 + warp;
    if (g >= a.games) {
        return;
    }
    const auto* src_u4 = reinterpret_cast<const uint4*>(
        a.dense_desc + static_cast<Sz>(g) * static_cast<Sz>(kMaxActV71) * 16U
    );
    const U32 lt_mask = (1U << static_cast<unsigned int>(lane)) - 1U;
    U32 m[4] = {0U, 0U, 0U, 0U};
    U32 c[4] = {0U, 0U, 0U, 0U};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int act = p * 32 + lane;
        const bool ok = (act < kMaxActV71) &&
            (a.dense_desc[(static_cast<Sz>(g) * kMaxActV71 + act) * 16U] >= 0);
        m[p] = __ballot_sync(kFullMask, ok);
        c[p] = static_cast<U32>(__popc(m[p]));
    }
    const U32 lc = c[0] + c[1] + c[2] + c[3];
    U32 base = 0U;
    if (lane == 0) {
        if (a.event_lens != nullptr) {
            const int ev = a.event_lens[g];
            if (ev > 0) {
                atomicMax(a.d_tc2 + 1, static_cast<U32>(ev));
            }
        }
        base = (lc > 0U) ? atomicAdd(a.d_tc2, lc) : 0U;
        if (base + lc > a.cap_cands) {
            a.lc_out[g] = 0U;
            a.offsets_out[g] = 0U;
        } else {
            a.offsets_out[g] = base;
            a.lc_out[g] = static_cast<std::uint8_t>(lc);
        }
    }
    base = __shfl_sync(kFullMask, base, 0);
    if (lc == 0U || base + lc > a.cap_cands) {
        return;
    }
    auto* dst_u4 = reinterpret_cast<uint4*>(a.compact_desc);
    const bool copy_cf = (a.dense_cand_feat != nullptr && a.compact_cand_feat != nullptr);
    U32 prefix = 0U;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int act = p * 32 + lane;
        if (((m[p] >> static_cast<unsigned int>(lane)) & 1U) != 0U) {
            const U32 idx = base + prefix + static_cast<U32>(__popc(m[p] & lt_mask));
            dst_u4[idx] = src_u4[act];
            if (copy_cf) {
                const auto* src_cf = reinterpret_cast<const uint4*>(
                    a.dense_cand_feat +
                    (static_cast<Sz>(g) * static_cast<Sz>(kMaxActV71) + static_cast<Sz>(act)) *
                        static_cast<Sz>(kV73CandFeatCols)
                );
                auto* dst_cf = reinterpret_cast<uint4*>(
                    a.compact_cand_feat + static_cast<Sz>(idx) * static_cast<Sz>(kV73CandFeatCols)
                );
                dst_cf[0] = src_cf[0];
                dst_cf[1] = src_cf[1];
            }
        }
        prefix += c[p];
    }
}

struct DdpCandTargetArgs {
    const U32* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    const std::uint8_t* chosen_idx = nullptr;
    const float* hlgauss_tgt = nullptr;
    const float* hlgauss_mask = nullptr;
    const std::uint8_t* hero_mask = nullptr;
    float* cand_target_out = nullptr;
    float* cand_target_mask_out = nullptr;
    int batch = 0;
};

__global__ void __launch_bounds__(256, 4) v72_ddp_scatter_cand_target_kernel(DdpCandTargetArgs a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.batch) {
        return;
    }
    if (a.hero_mask != nullptr && a.hero_mask[g] == 0U) {
        return;
    }
    const float m = a.hlgauss_mask[g];
    if (!(m > 0.0F)) {
        return;
    }
    const int lc = static_cast<int>(a.lc[g]);
    const int ch = static_cast<int>(a.chosen_idx[g]);
    if (lc <= 0 || ch < 0 || ch >= lc) {
        return;
    }
    const U32 c = a.offsets[g] + static_cast<U32>(ch);
    const float h = a.hlgauss_tgt[g];
    a.cand_target_mask_out[c] = m;
    float* dst = a.cand_target_out + static_cast<Sz>(c) * static_cast<Sz>(kV73CandTargetDim);
    dst[0] = (h >= 1000.0F) ? 1.0F : 0.0F;
    dst[1] = (h >= 3900.0F) ? 1.0F : 0.0F;
    dst[2] = (h <= -2000.0F) ? 1.0F : 0.0F;
    dst[3] = fminf(3.0F, fmaxf(-3.0F, h * (1.0F / 8000.0F)));
}

struct DdpCstarOppArgs {
    const float* adv_raw = nullptr;
    const float* opp_cv_unit = nullptr;
    const std::uint8_t* valid_opt = nullptr;
    const std::uint8_t* hero_mask_opt = nullptr;
    double* stats5_out = nullptr;  // {sum_x, sum_z, sum_xz, sum_z2, cnt}
    int n = 0;
};

__device__ __forceinline__ double ddp_warp_sum_f64_early(double v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__global__ void __launch_bounds__(256, 4) v72_ddp_cstar_opp_stats_kernel(DdpCstarOppArgs a) {
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * 256;
    double sx = 0.0;
    double sz = 0.0;
    double sxz = 0.0;
    double sz2 = 0.0;
    double cnt = 0.0;
    for (int i = static_cast<int>(blockIdx.x) * 256 + tid; i < a.n; i += stride) {
        if ((a.valid_opt != nullptr && a.valid_opt[i] == 0U) ||
            (a.hero_mask_opt != nullptr && a.hero_mask_opt[i] == 0U)) {
            continue;
        }
        const double x = static_cast<double>(a.adv_raw[i]);
        const double z = static_cast<double>(a.opp_cv_unit[i]);
        sx += x;
        sz += z;
        sxz += x * z;
        sz2 += z * z;
        cnt += 1.0;
    }
    sx = ddp_warp_sum_f64_early(sx);
    sz = ddp_warp_sum_f64_early(sz);
    sxz = ddp_warp_sum_f64_early(sxz);
    sz2 = ddp_warp_sum_f64_early(sz2);
    cnt = ddp_warp_sum_f64_early(cnt);
    __shared__ double sh[5][8];
    if ((tid & 31) == 0) {
        const int w = tid >> 5;
        sh[0][w] = sx;
        sh[1][w] = sz;
        sh[2][w] = sxz;
        sh[3][w] = sz2;
        sh[4][w] = cnt;
    }
    __syncthreads();
    if (tid < 5) {
        const double tot = sh[tid][0] + sh[tid][1] + sh[tid][2] + sh[tid][3] + sh[tid][4] +
            sh[tid][5] + sh[tid][6] + sh[tid][7];
        if (tot != 0.0) {
            atomicAdd(a.stats5_out + tid, tot);
        }
    }
}

__global__ void __launch_bounds__(
    256,
    4
) v72_ddp_bf16_to_f32_kernel(const std::uint16_t* src_u16, float* dst_f32, Sz numel) {
    const Sz idx = (static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x)) * 8U;
    if (idx + 8U <= numel) {
        const uint4 u = *reinterpret_cast<const uint4*>(src_u16 + idx);
        __nv_bfloat162 b0, b1, b2, b3;
        *reinterpret_cast<U32*>(&b0) = u.x;
        *reinterpret_cast<U32*>(&b1) = u.y;
        *reinterpret_cast<U32*>(&b2) = u.z;
        *reinterpret_cast<U32*>(&b3) = u.w;
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        const float2 f2 = __bfloat1622float2(b2);
        const float2 f3 = __bfloat1622float2(b3);
        *reinterpret_cast<float4*>(dst_f32 + idx) = make_float4(f0.x, f0.y, f1.x, f1.y);
        *reinterpret_cast<float4*>(dst_f32 + idx + 4U) = make_float4(f2.x, f2.y, f3.x, f3.y);
    } else {
        for (Sz i = idx; i < numel; ++i) {
            Bf16 h;
            *reinterpret_cast<std::uint16_t*>(&h) = src_u16[i];
            dst_f32[i] = __bfloat162float(h);
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_ddp_unpack_b2_wait_danger_kernel(
    const U64* b2_wait_u64,
    const U64* b2_danger_u64,
    float* b2_wait_out,
    float* b2_danger_out,
    int games
) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(games) * 102U;
    if (idx >= total) {
        return;
    }
    const Sz go = idx / 34U;
    const unsigned int f = static_cast<unsigned int>(idx - go * 34U);
    b2_wait_out[idx] = (((b2_wait_u64[go] >> f) & 1ULL) != 0ULL) ? 1.0F : 0.0F;
    b2_danger_out[idx] = (((b2_danger_u64[go] >> f) & 1ULL) != 0ULL) ? 1.0F : 0.0F;
}

__global__ void __launch_bounds__(
    256,
    4
) v72_ddp_teacher_soft_rank4_kernel(const float* teacher_val4c, float* rank4_soft_out, int games) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= games) {
        return;
    }
    const float* v4 = teacher_val4c + static_cast<Sz>(g) * 4U;
    float mx = v4[0];
#pragma unroll
    for (int r = 1; r < 4; ++r) {
        mx = fmaxf(mx, v4[r]);
    }
    float e[4];
    float sm = 0.0F;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        e[r] = expf(v4[r] - mx);
        sm += e[r];
    }
    const float inv_s = 1.0F / fmaxf(sm, 1.0e-12F);
    float* dst = rank4_soft_out + static_cast<Sz>(g) * 16U;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        dst[r] = e[r] * inv_s;
    }
#pragma unroll
    for (int i = 4; i < 16; ++i) {
        dst[i] = 0.0F;
    }
}

struct DdpReward4Args {
    const mahcu::LaneRolloutMeta* pre = nullptr;
    const mahcu::LaneRolloutMeta* post = nullptr;
    std::uint8_t* actor_seat_out = nullptr;
    std::uint8_t* valid_out = nullptr;
    float* rewards4_out = nullptr;
    float* ds4_pts_out = nullptr;
    std::uint8_t* term_done_out = nullptr;
    std::uint8_t* kyoku_done_out = nullptr;
    std::uint8_t* term_rank4_abs_out = nullptr;
    U32* game_stats4_out = nullptr;
    int games = 0;
    float uma_lambda = 8.5F;
    V72UtilityMode utility_mode = V72UtilityMode::TenhouUma;
    float score_shaping_weight = 1.0F;
    std::uint8_t* round_id_out = nullptr;
    const float* lane_lambda = nullptr;
};

struct DdpStampLambdaArgs {
    std::uint16_t* tok_pub = nullptr;
    std::uint16_t* tok_priv = nullptr;
    const std::uint8_t* lane_lid = nullptr;
    const float* lane_lambda = nullptr;
    int games = 0;
    const int* fork_src_lane = nullptr;
    int num_forks = 0;
    int src_games = 0;
};

__global__ void __launch_bounds__(256, 4) v72_ddp_stamp_lambda_kernel(DdpStampLambdaArgs a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.games) {
        return;
    }
    int src_g = g;
    if (a.fork_src_lane != nullptr) {
        const int fi = (g < a.num_forks) ? g : (g - a.num_forks);
        src_g = a.fork_src_lane[fi];
        if (src_g < 0 || src_g >= a.src_games) {
            return;
        }
    }
    const int raw_lid = static_cast<int>(a.lane_lid[src_g]);
    const int lid = (raw_lid < 0) ? 0 : ((raw_lid > 4) ? 4 : raw_lid);
    const float lnorm = fminf(1.5F, fmaxf(0.0F, a.lane_lambda[src_g] * (1.0F / 12.0F)));
    const std::uint16_t one_u16 = __bfloat16_as_ushort(__float2bfloat16(1.0F));
    const std::uint16_t zero_u16 = __bfloat16_as_ushort(__float2bfloat16(0.0F));
    const std::uint16_t val_u16 = __bfloat16_as_ushort(__float2bfloat16(lnorm));

    if (a.tok_pub != nullptr) {
        std::uint16_t* r_pub = a.tok_pub +
            (static_cast<Sz>(g) * static_cast<Sz>(kV72SeqLen) + 38U) *
                static_cast<Sz>(kV72PublicWireWidth);
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            r_pub[81 + i] = zero_u16;
        }
        r_pub[81 + lid] = one_u16;
        r_pub[86] = val_u16;
    }
    if (a.tok_priv != nullptr) {
        std::uint16_t* r_priv = a.tok_priv +
            (static_cast<Sz>(g) * static_cast<Sz>(kV72SeqLen) + 38U) *
                static_cast<Sz>(kV72PrivWireWidth);
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            r_priv[81 + i] = zero_u16;
        }
        r_priv[81 + lid] = one_u16;
        r_priv[86] = val_u16;
    }
}

__device__ __forceinline__ int ddp_seat_rank(const mahcu::LaneRolloutMeta& m, int target) noexcept {
    const int st = m.scores[target];
    const int wt = static_cast<int>(m.init_wind[target]);
    int rk = 0;
    for (int p = 0; p < 4; ++p) {
        if (p != target &&
            (m.scores[p] > st || (m.scores[p] == st && static_cast<int>(m.init_wind[p]) < wt))) {
            ++rk;
        }
    }
    return rk;
}

__global__ void __launch_bounds__(256, 4) v72_ddp_reward_delta4_kernel(DdpReward4Args a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.games) {
        return;
    }
    const mahcu::LaneRolloutMeta& mp = a.pre[g];
    const mahcu::LaneRolloutMeta& mn = a.post[g];
    const int actor = static_cast<int>(mp.current_player) & 3;
    const bool valid = (mp.done == 0U);
    a.actor_seat_out[g] = static_cast<std::uint8_t>(actor);
    a.valid_out[g] = valid ? 1U : 0U;
    if (a.round_id_out != nullptr) {
        a.round_id_out[g] = static_cast<std::uint8_t>(mp.round >= 0 ? mp.round : 0);
    }

    const Sz base4 = static_cast<Sz>(g) * 4U;
    if (!valid) {
        a.term_done_out[g] = 0U;
        a.kyoku_done_out[g] = 0U;
        for (int p = 0; p < 4; ++p) {
            a.rewards4_out[base4 + static_cast<Sz>(p)] = 0.0F;
            a.ds4_pts_out[base4 + static_cast<Sz>(p)] = 0.0F;
            a.term_rank4_abs_out[base4 + static_cast<Sz>(p)] = 0U;
        }
        return;
    }

    const bool term = (mn.done != 0U);
    const bool kyoku_end =
        term || (mn.round != mp.round) || (mn.honba != mp.honba) || (mn.live_wall > mp.live_wall);
    a.term_done_out[g] = term ? 1U : 0U;
    a.kyoku_done_out[g] = kyoku_end ? 1U : 0U;
    const float lam = (a.lane_lambda != nullptr) ? a.lane_lambda[g] : a.uma_lambda;
    const V72PayoffVec pv = v72_payoff_vec(a.utility_mode, lam);
    int n_pos = 0;
    int n_neg = 0;
    float max_gain = 0.0F;
    for (int p = 0; p < 4; ++p) {
        const float ds_pts = static_cast<float>(mn.scores[p] - mp.scores[p]) * kV72ScoreUnitPts;
        a.ds4_pts_out[base4 + static_cast<Sz>(p)] = ds_pts;
        if (ds_pts > 0.0F) {
            ++n_pos;
            max_gain = fmaxf(max_gain, ds_pts);
        } else if (ds_pts < 0.0F) {
            ++n_neg;
        }
        const int rk = ddp_seat_rank(mn, p);
        a.term_rank4_abs_out[base4 + static_cast<Sz>(p)] = static_cast<std::uint8_t>(rk);
        if (term) {
            a.rewards4_out[base4 + static_cast<Sz>(p)] = pv.u[rk];
        } else {
            a.rewards4_out[base4 + static_cast<Sz>(p)] = (a.score_shaping_weight != 0.0F)
                ? (ds_pts * (1.0F / 25000.0F) * a.score_shaping_weight)
                : 0.0F;
        }
    }
    if (a.game_stats4_out != nullptr && kyoku_end) {
        atomicAdd(&a.game_stats4_out[1], 1U);
        if (term) {
            atomicAdd(&a.game_stats4_out[0], 1U);
        }
        if (n_neg == 1 && n_pos >= 1 && max_gain >= 1000.0F &&
            !(n_pos == 3 && max_gain == 1000.0F)) {
            atomicAdd(&a.game_stats4_out[2], 1U);
        } else if (n_pos == 1 && n_neg == 3 && max_gain != 3000.0F) {
            atomicAdd(&a.game_stats4_out[3], 1U);
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_ddp_extract_cur_player_kernel(
    const mahcu::LaneRolloutMeta* meta,
    std::uint8_t* cur_player_out,
    int games
) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= games) {
        return;
    }
    cur_player_out[g] = static_cast<std::uint8_t>(meta[g].current_player & 3);
}

__device__ __forceinline__ double ddp_warp_sum_f64(double v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

struct DdpStageCriticEvArgs {
    const float* pred_v = nullptr;
    const float* target_ret = nullptr;
    const std::uint8_t* valid_opt = nullptr;
    const std::uint8_t* round_id = nullptr;
    double* stats15_out = nullptr;
    int n = 0;
    const std::uint8_t* hero_mask_opt = nullptr;
};

__global__ void __launch_bounds__(256, 4) v72_ddp_stage_critic_ev_kernel(DdpStageCriticEvArgs a) {
    const int phase = static_cast<int>(blockIdx.y);
    if (phase < 0 || phase >= 3) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * 256;
    double sy = 0.0;
    double sy2 = 0.0;
    double se = 0.0;
    double se2 = 0.0;
    double cnt = 0.0;
    for (int i = static_cast<int>(blockIdx.x) * 256 + tid; i < a.n; i += stride) {
        if ((a.valid_opt != nullptr && a.valid_opt[i] == 0U) ||
            (a.hero_mask_opt != nullptr && a.hero_mask_opt[i] == 0U)) {
            continue;
        }
        const int rid = static_cast<int>(a.round_id[i]);
        const int st = (rid < 4) ? 0 : ((rid < 7) ? 1 : 2);
        if (st != phase) {
            continue;
        }
        const double y = static_cast<double>(a.target_ret[i]);
        const double e = static_cast<double>(a.pred_v[i]) - y;
        sy += y;
        sy2 += y * y;
        se += e;
        se2 += e * e;
        cnt += 1.0;
    }
    sy = ddp_warp_sum_f64(sy);
    sy2 = ddp_warp_sum_f64(sy2);
    se = ddp_warp_sum_f64(se);
    se2 = ddp_warp_sum_f64(se2);
    cnt = ddp_warp_sum_f64(cnt);
    __shared__ double sh[5][8];
    if ((tid & 31) == 0) {
        const int w = tid >> 5;
        sh[0][w] = sy;
        sh[1][w] = sy2;
        sh[2][w] = se;
        sh[3][w] = se2;
        sh[4][w] = cnt;
    }
    __syncthreads();
    if (tid < 5) {
        const double tot = sh[tid][0] + sh[tid][1] + sh[tid][2] + sh[tid][3] + sh[tid][4] +
            sh[tid][5] + sh[tid][6] + sh[tid][7];
        if (tot != 0.0) {
            atomicAdd(a.stats15_out + static_cast<Sz>(phase) * 5U + static_cast<Sz>(tid), tot);
        }
    }
}

struct DdpCatEntArgs {
    const float* old_logp = nullptr;
    const U32* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    const std::uint8_t* cat_win = nullptr;
    const std::uint8_t* valid_step = nullptr;
    const std::uint8_t* hero_mask = nullptr;
    double* out8 = nullptr;
    int horizon = 0;
    int games = 0;
    U32 cap_cands = 0U;
};

__global__ void __launch_bounds__(128, 6) v72_ddp_cat_entropy_kernel(DdpCatEntArgs a) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int idx = static_cast<int>(blockIdx.x) * 4 + warp;
    const int n_tb = a.horizon * a.games;
    if (idx >= n_tb) {
        return;
    }
    if ((a.valid_step != nullptr && a.valid_step[idx] == 0U) ||
        (a.hero_mask != nullptr && a.hero_mask[idx] == 0U)) {
        return;
    }
    const int lc = static_cast<int>(a.lc[idx]);
    if (lc <= 1) {
        return;
    }
    const int t = idx / a.games;
    const Sz lp_base =
        static_cast<Sz>(t) * static_cast<Sz>(a.cap_cands) + static_cast<Sz>(a.offsets[idx]);
    float ent = 0.0F;
    for (int k = lane; k < lc; k += 32) {
        const float lp = a.old_logp[lp_base + static_cast<Sz>(k)];
        const float p = expf(lp);
        if (p > 0.0F) {
            ent -= p * lp;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ent += __shfl_xor_sync(kFullMask, ent, off);
    }
    if (lane == 0) {
        const int cat = static_cast<int>(a.cat_win[idx] & 3U);
        atomicAdd(a.out8 + cat, static_cast<double>(ent));
        atomicAdd(a.out8 + 4 + cat, 1.0);
    }
}

struct DdpEventGruNormArgs {
    const float* dw1_w = nullptr;
    const float* dw2_w = nullptr;
    const float* gru_wx = nullptr;
    const float* gru_wh = nullptr;
    double* out3 = nullptr;
    Sz dw_numel = 0U;
    Sz gru_numel = 0U;
};

__global__ void __launch_bounds__(256, 4) v72_ddp_event_gru_norm_kernel(DdpEventGruNormArgs a) {
    const Sz tid = static_cast<Sz>(threadIdx.x);
    const Sz stride = static_cast<Sz>(gridDim.x) * 256U;
    const Sz start = static_cast<Sz>(blockIdx.x) * 256U + tid;
    double s_dw = 0.0;
    double s_wx = 0.0;
    double s_wh = 0.0;
    for (Sz i = start; i < a.dw_numel; i += stride) {
        const double d1 = static_cast<double>(a.dw1_w[i]);
        const double d2 = static_cast<double>(a.dw2_w[i]);
        s_dw += d1 * d1 + d2 * d2;
    }
    for (Sz i = start; i < a.gru_numel; i += stride) {
        const double wx = static_cast<double>(a.gru_wx[i]);
        const double wh = static_cast<double>(a.gru_wh[i]);
        s_wx += wx * wx;
        s_wh += wh * wh;
    }
    s_dw = ddp_warp_sum_f64(s_dw);
    s_wx = ddp_warp_sum_f64(s_wx);
    s_wh = ddp_warp_sum_f64(s_wh);
    __shared__ double sh[3][8];
    if ((tid & 31U) == 0U) {
        const Sz w = tid >> 5U;
        sh[0][w] = s_dw;
        sh[1][w] = s_wx;
        sh[2][w] = s_wh;
    }
    __syncthreads();
    if (tid < 3U) {
        const double tot = sh[tid][0] + sh[tid][1] + sh[tid][2] + sh[tid][3] + sh[tid][4] +
            sh[tid][5] + sh[tid][6] + sh[tid][7];
        if (tot != 0.0) {
            atomicAdd(a.out3 + tid, tot);
        }
    }
}

float cosine_lr_ddp(
    float base_lr,
    float min_ratio,
    int step,
    int warmup,
    int total,
    float wsd_stable_frac = 0.0F
) noexcept {
    if (step <= warmup && warmup > 0) {
        return base_lr * (static_cast<float>(step) / static_cast<float>(warmup));
    }
    const float mr = std::clamp(min_ratio, 0.0F, 1.0F);
    if (mr >= 0.9999F) {
        return base_lr;
    }
    if (wsd_stable_frac > 0.0F) {
        const int eff_span = std::max(1, total - warmup);
        const float sf = std::clamp(wsd_stable_frac, 0.0F, 1.0F);
        const int decay_start = warmup +
            static_cast<int>(std::llround(static_cast<double>(sf) * static_cast<double>(eff_span)));
        if (step <= decay_start) {
            return base_lr;
        }
        const int decay_len = std::max(1, total - decay_start);
        const float tau_d =
            std::min(1.0F, static_cast<float>(step - decay_start) / static_cast<float>(decay_len));
        return base_lr * (mr + (1.0F - mr) * 0.5F * (1.0F + std::cos(3.1415926535F * tau_d)));
    }
    const int decay = std::max(1, total - warmup);
    const float t =
        std::min(1.0F, static_cast<float>(std::max(0, step - warmup)) / static_cast<float>(decay));
    return base_lr * (mr + (1.0F - mr) * 0.5F * (1.0F + std::cos(3.1415926535F * t)));
}

float ent_scale_ddp(float start_s, float end_s, int step, int total) noexcept {
    const float s0 = std::max(0.0F, start_s);
    if (end_s < 0.0F) {
        return s0;
    }
    const float s1 = std::max(0.0F, end_s);
    const int denom = std::max(1, total - 1);
    const float t =
        std::min(1.0F, static_cast<float>(std::max(0, step - 1)) / static_cast<float>(denom));
    return s1 + (s0 - s1) * 0.5F * (1.0F + std::cos(3.1415926535F * t));
}

float rolling_p95_ddp(std::vector<float>& ring, float sample, std::size_t max_window = 64U) {
    if (ring.size() >= max_window) {
        ring.erase(ring.begin());
    }
    ring.push_back(sample);
    std::vector<float> tmp = ring;
    std::sort(tmp.begin(), tmp.end());
    const std::size_t idx = std::min(
        tmp.size() - 1U,
        static_cast<std::size_t>(std::ceil(0.95 * static_cast<double>(tmp.size())) - 1.0)
    );
    return tmp[idx];
}

V72ModelConfig make_distill_cfg_ddp(const V72DistillConfig& d) {
    V72ModelConfig c = v72_distill_config_from_name(d.arch);
    c.enable_event_gru = c.enable_event_gru && d.enable_event_gru;
    c.enable_graph_bias = c.enable_graph_bias && d.enable_graph_bias;
    c.enable_attn_res = c.enable_attn_res && d.enable_attn_res;
    return c;
}

struct DistillRankCtx {
    DistillRankCtx() = default;
    DistillRankCtx(const DistillRankCtx&) = delete;
    DistillRankCtx& operator=(const DistillRankCtx&) = delete;

    int rank = 0;
    int dev = 0;
    cudaStream_t stream = nullptr;
    std::unique_ptr<mahcu::CudaBatch> batch;
    std::unique_ptr<hydra3::v71::V71PolicyParams> teacher;
    std::unique_ptr<hydra3::v71::V71ForwardWorkspace> teacher_ws;
    std::unique_ptr<hydra3::v71::V71PolicyRunner> teacher_runner;
    V72ModelParams student;
    V72ModelWorkspace ws;
    V72OptState opt;

    std::uint16_t *tok71_bf16 = nullptr, *tok72_pub = nullptr, *tok72_priv = nullptr;
    float *tok71_f32 = nullptr, *b1_counts = nullptr, *b1_rows = nullptr, *b1_cols = nullptr;
    float *b2_wait = nullptr, *b2_danger = nullptr, *t_logits = nullptr, *t_v4c = nullptr;
    float *rank4_soft_tgt = nullptr, *loss7 = nullptr;
    std::int8_t *desc_dense = nullptr, *desc_compact = nullptr;
    U32 *offsets = nullptr, *d_tc = nullptr, *events_u32 = nullptr;
    std::uint8_t* lc = nullptr;
    std::int32_t *ev_lens = nullptr, *actions = nullptr;
    U64 *b2_wait_u64 = nullptr, *b2_danger_u64 = nullptr;
    U32* h_tc_pin = nullptr;
    float* h_loss_pin = nullptr;
    U32 cap_cands = 0U;
    int tick_count = 0;
    U64 rng_tick = 0ULL;
    U64 base_seed = 0ULL;
    U64 reset_epoch = 1ULL;

    U64 next_epoch_seed() noexcept {
        const U64 e = reset_epoch++;
        return mahcu::mix_u64(
            mahcu::mix_u64(base_seed) ^
            mahcu::mix_u64(e * static_cast<U64>(0x9E3779B97F4A7C15ULL) + 0xDD157201ULL)
        );
    }

    void init(
        int r,
        int d,
        const V72DistillConfig& cfg,
        const V72ModelConfig& mcfg,
        const mahcu::Tables& tbl
    ) {
        rank = r;
        dev = d;
        ck(cudaSetDevice(dev), "ddp dist setDev");
        ck(cudaStreamCreate(&stream), "ddp dist stream");
        const int B = cfg.games;
        const Sz b = static_cast<Sz>(B);
        cap_cands = static_cast<U32>(B) * 64U;
        const U64 rseed =
            mahcu::lane_seed(mahcu::mix_u64(cfg.seed ^ static_cast<U64>(0xDD1572A1ULL)), r + 1);
        base_seed = rseed;
        rng_tick = 0ULL;

        mahcu::EngineConfig ecfg{};
        ecfg.fused_riichi = true;
        batch = std::make_unique<mahcu::CudaBatch>(tbl, ecfg, B, rseed, false);
        batch->reset_with_epoch_async(next_epoch_seed(), stream);

        const auto t_prec = cfg.teacher_fp32 ? hydra3::v71::PrecisionMode::Fp32
                                             : hydra3::v71::PrecisionMode::Bf16Sr;
        if (cfg.teacher_ckpt == "__synthetic__") {
            hydra3::v71::V71ModelConfig tcfg{};
            teacher = std::make_unique<hydra3::v71::V71PolicyParams>(tcfg, t_prec);
            teacher->init_seeded(cfg.seed + 17ULL);
            if (t_prec == hydra3::v71::PrecisionMode::Bf16Sr) {
                teacher->sync_bf16_from_f32(false, 0ULL, 0U, stream);
            }
        } else {
            teacher = hydra3::v71::load_v71_checkpoint_new(cfg.teacher_ckpt, t_prec);
        }
        teacher_ws = std::make_unique<hydra3::v71::V71ForwardWorkspace>(
            teacher->config(),
            B,
            static_cast<int>(cap_cands),
            t_prec,
            t_prec == hydra3::v71::PrecisionMode::Bf16Sr
        );
        teacher_runner = std::make_unique<hydra3::v71::V71PolicyRunner>();

        student.allocate_and_init(mcfg, cfg.seed + 101ULL, true);
        if (r == 0 && !cfg.resume_ckpt.empty()) {
            student.load_safetensors(cfg.resume_ckpt, false);
        }
        ws.allocate(mcfg, B, static_cast<int>(cap_cands));
        opt.allocate(student);

        auto mal = [](auto*& p, Sz n) {
            ck(cudaMalloc(&p, n * sizeof(*p)), "ddp dist mal");
            ck(cudaMemset(p, 0, n * sizeof(*p)), "ddp dist memset");
        };
        mal(tok71_bf16, b * 39U * 64U);
        mal(tok71_f32, b * 39U * 64U);
        mal(tok72_pub, b * static_cast<Sz>(kV72PublicWireFloats));
        if (mcfg.is_priv_qcritic) {
            mal(tok72_priv, b * static_cast<Sz>(kV72PrivWireFloats));
        }
        mal(desc_dense, b * static_cast<Sz>(kMaxActV71) * 16U);
        mal(desc_compact, static_cast<Sz>(cap_cands) * 16U);
        mal(offsets, b);
        mal(lc, b);
        mal(d_tc, 2U);
        mal(events_u32, b * static_cast<Sz>(mcfg.effective_max_events()));
        mal(ev_lens, b);
        mal(b1_counts, b * 148U);
        mal(b1_rows, b * 4U);
        mal(b1_cols, b * 37U);
        mal(b2_wait_u64, b * 3U);
        mal(b2_danger_u64, b * 3U);
        mal(b2_wait, b * 102U);
        mal(b2_danger, b * 102U);
        mal(t_logits, static_cast<Sz>(cap_cands));
        mal(t_v4c, b * 4U);
        mal(rank4_soft_tgt, b * 16U);
        mal(actions, b);
        mal(loss7, 7U);
        ck(cudaMallocHost(&h_tc_pin, 2U * sizeof(U32)), "ddp pin tc2");
        ck(cudaMallocHost(&h_loss_pin, 7U * sizeof(float)), "ddp pin loss");
    }

    ~DistillRankCtx() {
        (void)cudaSetDevice(dev);
        if (stream != nullptr) {
            (void)cudaStreamSynchronize(stream);
        }
        ws.free_all();
        auto fr = [](auto*& p) {
            if (p != nullptr) {
                (void)cudaFree(p);
                p = nullptr;
            }
        };
        fr(tok71_bf16);
        fr(tok71_f32);
        fr(tok72_pub);
        fr(tok72_priv);
        fr(desc_dense);
        fr(desc_compact);
        fr(offsets);
        fr(lc);
        fr(d_tc);
        fr(events_u32);
        fr(ev_lens);
        fr(b1_counts);
        fr(b1_rows);
        fr(b1_cols);
        fr(b2_wait_u64);
        fr(b2_danger_u64);
        fr(b2_wait);
        fr(b2_danger);
        fr(t_logits);
        fr(t_v4c);
        fr(rank4_soft_tgt);
        fr(actions);
        fr(loss7);
        if (h_tc_pin != nullptr) {
            (void)cudaFreeHost(h_tc_pin);
        }
        if (h_loss_pin != nullptr) {
            (void)cudaFreeHost(h_loss_pin);
        }
        if (stream != nullptr) {
            (void)cudaStreamDestroy(stream);
        }
    }
};

struct DdpLeagueMergeSliceArgs {
    RlLeagueMergeArgs base{};
    const U32* opp_offsets_opt = nullptr;  // [B - slice_start] when trailing-slice league active
    int slice_start = 0;  // leading [0 .. slice_start - 1] lanes are guaranteed 4x-self (255)
};

__global__ void __launch_bounds__(256, 4) v72_ddp_league_merge_kernel(DdpLeagueMergeSliceArgs ka) {
    const RlLeagueMergeArgs& a = ka.base;
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.games) {
        return;
    }
    const U32 off = a.offsets[g];
    const int lc = static_cast<int>(a.lc[g]);
    if (g < ka.slice_start) {
        if (a.pass_idx == 0) {
            if (a.hero_mask_out != nullptr) {
                a.hero_mask_out[g] = 1U;
            }
            if (a.beh_logp_io != nullptr && a.actor_logp != nullptr &&
                a.beh_logp_io != a.actor_logp) {
                for (int k = 0; k < lc; ++k) {
                    a.beh_logp_io[off + static_cast<U32>(k)] =
                        a.actor_logp[off + static_cast<U32>(k)];
                }
            }
        }
        return;
    }
    const int cur = static_cast<int>(a.meta_pre[g].current_player) & 3;
    const int hero = g & 3;
    const int seat_m = (cur == hero)
        ? 255
        : static_cast<int>(a.opp_seat_model[static_cast<Sz>(g) * 4U + static_cast<Sz>(cur)]);
    if (a.pass_idx == 0) {
        if (a.hero_mask_out != nullptr) {
            a.hero_mask_out[g] = (seat_m == 255) ? 1U : 0U;
        }
        if (seat_m == 255 && a.beh_logp_io != nullptr && a.actor_logp != nullptr &&
            a.beh_logp_io != a.actor_logp) {
            for (int k = 0; k < lc; ++k) {
                a.beh_logp_io[off + static_cast<U32>(k)] = a.actor_logp[off + static_cast<U32>(k)];
            }
        }
    }
    if (seat_m == a.model_idx) {
        const int sg = g - ka.slice_start;
        if (a.actions_io != nullptr && a.opp_actions != nullptr) {
            a.actions_io[g] = a.opp_actions[sg];
        }
        if (a.chosen_idx_io != nullptr && a.opp_chosen_idx != nullptr) {
            a.chosen_idx_io[g] = a.opp_chosen_idx[sg];
        }
        if (a.beh_logp_io != nullptr && a.opp_logp != nullptr) {
            const U32 opp_off = (ka.opp_offsets_opt != nullptr) ? ka.opp_offsets_opt[sg] : off;
            for (int k = 0; k < lc; ++k) {
                a.beh_logp_io[off + static_cast<U32>(k)] =
                    a.opp_logp[opp_off + static_cast<U32>(k)];
            }
        }
    }
}

void launch_v72_ddp_league_merge_slice(
    const RlLeagueMergeArgs& a,
    const U32* opp_offsets_opt,
    int slice_start,
    cudaStream_t stream
) {
    if (a.games <= 0) {
        return;
    }
    v72_ddp_league_merge_kernel<<<
        static_cast<unsigned int>((a.games + 255) / 256),
        256U,
        0U,
        stream>>>({a, opp_offsets_opt, slice_start});
    ck(cudaGetLastError(), "ddp league merge");
}

V72ForwardInput make_ddp_league_slice_fwd_input(
    const V72ForwardInput& fin_a,
    int slice_start,
    int slice_len,
    int tc_opp,
    Sz ev_s,
    const std::int8_t* opp_desc_c,
    const std::uint16_t* opp_cand_feat_c,
    const U32* opp_offsets,
    bool actor_is_v73
) noexcept {
    V72ForwardInput fin_opp = fin_a;
    const Sz s0 = static_cast<Sz>(slice_start);
    fin_opp.batch = slice_len;
    fin_opp.total_cands = tc_opp;
    fin_opp.tokens_bf16 = fin_a.tokens_bf16 + s0 * static_cast<Sz>(kV72PublicWireFloats);
    if (fin_a.tok_ext_bf16 != nullptr) {
        fin_opp.tok_ext_bf16 =
            fin_a.tok_ext_bf16 + s0 * static_cast<Sz>(kV72SeqLen * kV73TokExtCols);
    }
    if (fin_a.events_u32 != nullptr) {
        fin_opp.events_u32 = fin_a.events_u32 + s0 * ev_s;
    }
    if (fin_a.event_lens != nullptr) {
        fin_opp.event_lens = fin_a.event_lens + s0;
    }
    if (fin_a.cd1_row_sums_4 != nullptr) {
        fin_opp.cd1_row_sums_4 = fin_a.cd1_row_sums_4 + s0 * 4U;
    }
    if (fin_a.cd1_col_sums_37 != nullptr) {
        fin_opp.cd1_col_sums_37 = fin_a.cd1_col_sums_37 + s0 * 37U;
    }
    fin_opp.desc_i8 = opp_desc_c;
    fin_opp.cand_feat_bf16 = (actor_is_v73 && opp_cand_feat_c != nullptr)
        ? reinterpret_cast<const Bf16*>(opp_cand_feat_c)
        : nullptr;
    fin_opp.offsets = opp_offsets;
    fin_opp.legal_count = fin_a.legal_count + s0;
    fin_opp.skip_value_head = true;
    fin_opp.skip_belief_heads = true;
    fin_opp.skip_q_pub_head = true;
    return fin_opp;
}

struct DdpMaskNonHeroArgs {
    const U32* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    const std::uint8_t* hero_mask = nullptr;
    float* d_logits_io = nullptr;
    int games = 0;
};

__global__ void __launch_bounds__(256, 4) v72_ddp_mask_nonhero_dlogits_kernel(
    DdpMaskNonHeroArgs a
) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.games || a.hero_mask[g] != 0U) {
        return;
    }
    const U32 off = a.offsets[g];
    const int lc = static_cast<int>(a.lc[g]);
    for (int k = 0; k < lc; ++k) {
        a.d_logits_io[off + static_cast<U32>(k)] = 0.0F;
    }
}

}  // namespace

V72DistillSummary run_v72_stage1_distill_ddp(const V72DistillConfig& cfg, bool test_same_gpu) {
    const int W = std::max(1, cfg.gpus);
    if (W == 1 && !test_same_gpu) {
        return run_v72_stage1_distill(cfg);
    }
    if (cfg.teacher_type == "v72") {
        throw std::invalid_argument(
            "run_v72_stage1_distill_ddp: teacher_type=v72 is only supported on gpus=1"
        );
    }
    std::filesystem::create_directories(cfg.out_dir);

    mahcu::TableSet tables_owner{};
    std::string tbl_err;
    if (!mahcu::load_tables(cfg.assets_dir, tables_owner, tbl_err)) {
        throw std::runtime_error("run_v72_stage1_distill_ddp: load_tables failed: " + tbl_err);
    }
    const V72ModelConfig mcfg = make_distill_cfg_ddp(cfg);

    std::vector<int> devs(static_cast<Sz>(W), 0);
    if (!test_same_gpu) {
        for (int r = 0; r < W; ++r) {
            devs[static_cast<Sz>(r)] = r;
        }
    }

    hydra3::v71::V71DdpCollective ddp;
    if (test_same_gpu) {
        ddp.init_test_host_only(devs);
    } else {
        ddp.init(devs, {}, 0);  // auto-max NV6 bandwidth (override via HYDRA3_NCCL_CTAS)
    }

    std::vector<std::unique_ptr<DistillRankCtx>> ctxs(static_cast<Sz>(W));
    for (int r = 0; r < W; ++r) {
        ctxs[static_cast<Sz>(r)] = std::make_unique<DistillRankCtx>();
    }
    run_ranks(devs, test_same_gpu, [&](int r) {
        ctxs[static_cast<Sz>(r)]->init(r, devs[static_cast<Sz>(r)], cfg, mcfg, tables_owner.view);
    });

    std::vector<void*> weight_bufs(static_cast<Sz>(W));
    std::vector<float*> grad_bufs(static_cast<Sz>(W));
    std::vector<cudaStream_t> streams(static_cast<Sz>(W));
    const Sz total_numel = ctxs[0]->student.total_numel;
    for (int r = 0; r < W; ++r) {
        weight_bufs[static_cast<Sz>(r)] = ctxs[static_cast<Sz>(r)]->student.master_f32;
        grad_bufs[static_cast<Sz>(r)] = ctxs[static_cast<Sz>(r)]->student.grad_f32;
        streams[static_cast<Sz>(r)] = ctxs[static_cast<Sz>(r)]->stream;
    }

    // Broadcast rank 0 initial weights -> all ranks so every rank starts bit-identical
    ddp.broadcast_bytes(weight_bufs, total_numel * sizeof(float), 0, streams);
    run_ranks(devs, test_same_gpu, [&](int r) {
        auto& c = *ctxs[static_cast<Sz>(r)];
        c.student.refresh_hyperball_radii(c.stream);
        c.student.sync_bf16_from_f32(c.stream);
        ck(cudaMemcpyAsync(
               c.student.ema_f32,
               c.student.master_f32,
               total_numel * sizeof(float),
               cudaMemcpyDeviceToDevice,
               c.stream
           ),
           "ddp sync init ema");
        ck(cudaStreamSynchronize(c.stream), "ddp init sync");
    });

    const int B = cfg.games;
    const float inv_ga_w = 1.0F / (static_cast<float>(cfg.grad_accum) * static_cast<float>(W));
    const float inv_tau = (cfg.rollout_temp > 1.0e-4F) ? (1.0F / cfg.rollout_temp) : 0.0F;

    const int dist_ev_stride = mcfg.effective_max_events();
    auto encode_and_teacher = [&](DistillRankCtx& c, int& out_tc, int& out_evlen, bool full_v72) {
        if (full_v72) {
            mahcu::PacketV72DenseViews pv{};
            pv.tok_v71_bf16 = c.tok71_bf16;
            pv.desc_i8 = c.desc_dense;
            pv.tok_v72_pub_bf16 = c.tok72_pub;
            pv.events_u32 = mcfg.enable_event_gru ? c.events_u32 : nullptr;
            pv.event_lens = mcfg.enable_event_gru ? c.ev_lens : nullptr;
            pv.tok_v72_priv_bf16 = mcfg.is_priv_qcritic ? c.tok72_priv : nullptr;
            pv.b1_cd1_4x37 = c.b1_counts;
            pv.b1_row_sums_4 = c.b1_rows;
            pv.b1_col_sums_37 = c.b1_cols;
            pv.b2_wait_u64 = c.b2_wait_u64;
            pv.b2_danger_u64 = c.b2_danger_u64;
            pv.max_events = dist_ev_stride;
            pv.enable_s3_equiv = mcfg.enable_s3_equiv;
            c.batch->encode_packet_v72_dense_async(pv, c.stream);
        } else {
            mahcu::PacketV71DenseViews v71v{};
            v71v.tokens_bf16 = c.tok71_bf16;
            v71v.desc_i8 = c.desc_dense;
            c.batch->encode_packet_v71_dense_async(v71v, c.stream);
        }
        ck(cudaMemsetAsync(c.d_tc, 0, 2U * sizeof(U32), c.stream), "ddp zero tc");
        v72_ddp_compact_desc_kernel<<<static_cast<unsigned int>((B + 3) / 4), 128U, 0U, c.stream>>>(
            {c.desc_dense,
             (full_v72 && mcfg.enable_event_gru) ? c.ev_lens : nullptr,
             c.desc_compact,
             c.offsets,
             c.lc,
             c.d_tc,
             B,
             c.cap_cands}
        );
        ck(cudaGetLastError(), "ddp dist compact desc");
        const Sz n71 = static_cast<Sz>(B) * 39U * 64U;
        v72_ddp_bf16_to_f32_kernel<<<
            static_cast<unsigned int>(((n71 + 7U) / 8U + 255U) / 256U),
            256U,
            0U,
            c.stream>>>(c.tok71_bf16, c.tok71_f32, n71);
        ck(cudaGetLastError(), "ddp dist bf16_to_f32");
        if (full_v72) {
            v72_ddp_unpack_b2_wait_danger_kernel<<<
                static_cast<unsigned int>((B * 102 + 255) / 256),
                256U,
                0U,
                c.stream>>>(c.b2_wait_u64, c.b2_danger_u64, c.b2_wait, c.b2_danger, B);
            ck(cudaGetLastError(), "ddp dist unpack b2");
        }
        ck(cudaMemcpyAsync(c.h_tc_pin, c.d_tc, 2U * sizeof(U32), cudaMemcpyDeviceToHost, c.stream),
           "ddp d2h tc2");
        ck(cudaStreamSynchronize(c.stream), "ddp sync tc2");
        out_tc = static_cast<int>(std::min<U32>(c.h_tc_pin[0], c.cap_cands));
        out_evlen = std::min<int>(dist_ev_stride, static_cast<int>(c.h_tc_pin[1]));
        if (out_tc <= 0) {
            return;
        }
        hydra3::v71::V71ForwardInputs tin{};
        tin.tokens_f32 = c.tok71_f32;
        tin.desc_i8 = c.desc_compact;
        tin.offsets = c.offsets;
        tin.legal_count = c.lc;
        tin.batch = B;
        tin.total_cands = out_tc;
        tin.cand_cap = out_tc;
        tin.run_value_hl = false;  // v7.1 public actors never train critic.out_hl
        tin.run_belief_b12 = false;
        tin.run_belief_b3 = false;
        tin.expect_backward = false;
        tin.run_critic = full_v72;
        hydra3::v71::V71ForwardOutputs tout{};
        tout.logits_out = c.t_logits;
        tout.value_4c_out = full_v72 ? c.t_v4c : nullptr;
        tout.value_hl_out = nullptr;
        c.teacher_runner->forward(*c.teacher, *c.teacher_ws, tin, tout, c.stream);
        if (full_v72) {
            v72_ddp_teacher_soft_rank4_kernel<<<
                static_cast<unsigned int>((B + 255) / 256),
                256U,
                0U,
                c.stream>>>(c.t_v4c, c.rank4_soft_tgt, B);
            ck(cudaGetLastError(), "ddp dist teacher soft rank4");
        }
    };

    // Warmup all ranks in parallel
    run_ranks(devs, test_same_gpu, [&](int r) {
        auto& c = *ctxs[static_cast<Sz>(r)];
        for (int w = 0; w < cfg.warmup_ticks; ++w) {
            int tc = 0;
            int dummy_ev = 0;
            encode_and_teacher(c, tc, dummy_ev, false);
            if (tc <= 0) {
                c.batch->reset_with_epoch_async(c.next_epoch_seed(), c.stream);
                continue;
            }
            ++c.rng_tick;
            launch_v72_logsoftmax_sample(
                {B,
                 inv_tau,
                 c.rng_tick,
                 cfg.seed,
                 make_v72_rng_stream(V72RngDomain::DistillTeacher, r, 0)},
                {c.t_logits, c.desc_compact, c.offsets, c.lc, nullptr, nullptr, c.actions, nullptr},
                c.stream
            );
            c.batch->step_cohort_async(c.actions, c.stream, true);
            c.batch->reset_done_lanes_async(c.next_epoch_seed(), c.stream);
            ++c.tick_count;
        }
    });

    std::ofstream logf(cfg.out_dir + "/metrics.jsonl", std::ios::app);
    std::printf(
        "[distill-v72-ddp] backend=%s gpus=%d arch=%s params=%zu games/gpu=%d grad_accum=%d "
        "steps=%d\n",
        ddp.backend_name(),
        W,
        cfg.arch.c_str(),
        total_numel,
        B,
        cfg.grad_accum,
        cfg.steps
    );

    V72DistillSummary summary{};
    const auto t_start = std::chrono::steady_clock::now();

    for (int step = 1; step <= cfg.steps; ++step) {
        // 1. Parallel forward + backward across all W ranks (each scales loss by 1/(grad_accum*W))
        run_ranks(devs, test_same_gpu, [&](int r) {
            auto& c = *ctxs[static_cast<Sz>(r)];
            c.student.zero_grad(c.stream);
            ck(cudaMemsetAsync(c.loss7, 0, 7U * sizeof(float), c.stream), "ddp zero l7");
            for (int mb = 0; mb < cfg.grad_accum; ++mb) {
                if (cfg.reset_every_ticks > 0 && c.tick_count >= cfg.reset_every_ticks) {
                    c.batch->reset_with_epoch_async(c.next_epoch_seed(), c.stream);
                    c.tick_count = 0;
                }
                int tc = 0;
                int active_evlen = 0;
                encode_and_teacher(c, tc, active_evlen, true);
                if (tc <= 0) {
                    c.batch->reset_with_epoch_async(c.next_epoch_seed(), c.stream);
                    c.tick_count = 0;
                    encode_and_teacher(c, tc, active_evlen, true);
                }
                V72ForwardInput fin{};
                fin.batch = B;
                fin.total_cands = tc;
                fin.tokens_bf16 = reinterpret_cast<const Bf16*>(
                    mcfg.is_priv_qcritic ? c.tok72_priv : c.tok72_pub
                );
                fin.desc_i8 = c.desc_compact;
                fin.offsets = c.offsets;
                fin.legal_count = c.lc;
                fin.events_u32 =
                    (mcfg.enable_event_gru && active_evlen > 0) ? c.events_u32 : nullptr;
                fin.event_lens = (mcfg.enable_event_gru && active_evlen > 0) ? c.ev_lens : nullptr;
                fin.event_seq_len = mcfg.enable_event_gru ? active_evlen : 0;
                fin.event_stride = mcfg.enable_event_gru ? dist_ev_stride : 0;
                fin.cd1_row_sums_4 = c.b1_rows;
                fin.cd1_col_sums_37 = c.b1_cols;

                V72ForwardOutput fout{};
                v72_model_forward(c.student, c.ws, fin, fout, true, c.stream);

                V72LossTargets tgt{};
                if (!mcfg.is_priv_qcritic) {
                    tgt.teacher_logits = c.t_logits;
                    tgt.distill_temp = cfg.distill_temp;
                    tgt.distill_weight = inv_ga_w;
                    tgt.b1_target_counts = c.b1_counts;
                    tgt.b1_weight = cfg.b1_weight * inv_ga_w;
                    tgt.b2_wait_targets = c.b2_wait;
                    tgt.b2_wait_weight = cfg.b2_weight * inv_ga_w;
                    tgt.b2_danger_targets = c.b2_danger;
                    tgt.b2_danger_weight = cfg.b2_weight * inv_ga_w;
                } else {
                    tgt.q_targets = c.t_logits;
                    tgt.q_weight = inv_ga_w;
                }
                tgt.rank4_soft_targets = c.rank4_soft_tgt;
                tgt.rank4_weight = cfg.rank4_weight * inv_ga_w;
                tgt.hlgauss_targets = nullptr;
                tgt.hlgauss_weight = 0.0F;
                v72_model_backward_and_loss(c.student, c.ws, fin, tgt, c.loss7, c.stream);

                for (int rs = 0; rs < cfg.rollout_stride; ++rs) {
                    if (rs > 0) {
                        int tc2 = 0;
                        int dummy_ev = 0;
                        encode_and_teacher(c, tc2, dummy_ev, false);
                        if (tc2 <= 0) {
                            c.batch->reset_with_epoch_async(c.next_epoch_seed(), c.stream);
                            c.tick_count = 0;
                            break;
                        }
                    }
                    ++c.rng_tick;
                    launch_v72_logsoftmax_sample(
                        {B,
                         inv_tau,
                         c.rng_tick,
                         cfg.seed,
                         make_v72_rng_stream(V72RngDomain::DistillTeacher, r, 0)},
                        {c.t_logits,
                         c.desc_compact,
                         c.offsets,
                         c.lc,
                         nullptr,
                         nullptr,
                         c.actions,
                         nullptr},
                        c.stream
                    );
                    c.batch->step_cohort_async(c.actions, c.stream, true);
                    c.batch->reset_done_lanes_async(c.next_epoch_seed(), c.stream);
                    ++c.tick_count;
                }
            }
        });

        // 2. Async NCCL AllReduceSum of averaged FP32 gradients across all W GPUs
        ddp.allreduce_sum_f32(grad_bufs, total_numel, streams);

        // 3. Synchronized deterministic optimizer + EMA step on every rank
        V72OptConfig ocfg{};
        ocfg.lr_muon =
            cosine_lr_ddp(cfg.lr_muon, cfg.min_lr_ratio, step, cfg.warmup_steps, cfg.steps);
        ocfg.lr_adamw =
            cosine_lr_ddp(cfg.lr_adamw, cfg.min_lr_ratio, step, cfg.warmup_steps, cfg.steps);
        ocfg.max_grad_norm = cfg.max_grad_norm;
        ocfg.bf16_ns = cfg.bf16_ns;
        ocfg.step_idx = step;
        run_ranks(devs, test_same_gpu, [&](int r) {
            auto& c = *ctxs[static_cast<Sz>(r)];
            v72_model_optimizer_step(c.student, c.opt, c.ws, ocfg, c.stream);
            c.student.update_ema(cfg.ema_beta, c.stream);
        });

        summary.total_states +=
            static_cast<U64>(B) * static_cast<U64>(cfg.grad_accum) * static_cast<U64>(W);
        summary.steps_done = step;

        const bool want_log =
            (step == 1 || step == cfg.steps || (cfg.log_every > 0 && (step % cfg.log_every) == 0));
        if (want_log) {
            for (int r = 0; r < W; ++r) {
                auto& cr = *ctxs[static_cast<Sz>(r)];
                ck(cudaSetDevice(cr.dev), "ddp log dev");
                ck(cudaMemcpyAsync(
                       cr.h_loss_pin,
                       cr.loss7,
                       7U * sizeof(float),
                       cudaMemcpyDeviceToHost,
                       cr.stream
                   ),
                   "ddp d2h loss");
            }
            double loss7_sum[7] = {};
            for (int r = 0; r < W; ++r) {
                auto& cr = *ctxs[static_cast<Sz>(r)];
                ck(cudaSetDevice(cr.dev), "ddp log sync dev");
                ck(cudaStreamSynchronize(cr.stream), "ddp sync log");
                for (int k = 0; k < 7; ++k) {
                    loss7_sum[k] += static_cast<double>(cr.h_loss_pin[k]);
                }
            }
            ck(cudaSetDevice(ctxs[0]->dev), "ddp log restore dev");
            // Each rank scales per-microbatch distill/Q losses by inv_ga_w = 1 / (grad_accum * W),
            // so summing loss7[0] across all W ranks yields the exact global mean KL.
            // Slot 1 stores raw agreement count for actor distill (divided by W * B * grad_accum)
            // and inv_ga_w-weighted MSE for PrivQCritic distill (summed across W ranks).
            const float kl = static_cast<float>(loss7_sum[0]);
            const float agree = mcfg.is_priv_qcritic
                ? static_cast<float>(loss7_sum[1])
                : static_cast<float>(
                      loss7_sum[1] /
                      static_cast<double>(
                          static_cast<Sz>(W) * static_cast<Sz>(B) * static_cast<Sz>(cfg.grad_accum)
                      )
                  );
            if (step == 1) {
                summary.first_kl = kl;
                summary.first_agree = agree;
            }
            summary.last_kl = kl;
            summary.last_agree = agree;
            const double sec =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            summary.states_per_sec =
                (sec > 1.0e-6) ? (static_cast<double>(summary.total_states) / sec) : 0.0;
            std::printf(
                "[ddp step %4d/%d] kl=%.4f agree=%.3f lr_m=%.2e %.0f st/s (%dxGPU)\n",
                step,
                cfg.steps,
                kl,
                agree,
                ocfg.lr_muon,
                summary.states_per_sec,
                W
            );
            std::fflush(stdout);
            if (logf) {
                logf << "{\"step\":" << step << ",\"gpus\":" << W
                     << ",\"states\":" << summary.total_states << ",\"kl\":" << kl
                     << ",\"agree\":" << agree << ",\"lr_muon\":" << ocfg.lr_muon
                     << ",\"states_per_sec\":" << summary.states_per_sec << "}\n";
                logf.flush();
            }
        }
        if (cfg.save_every > 0 && (step % cfg.save_every) == 0) {
            ck(cudaSetDevice(ctxs[0]->dev), "ddp save dev");
            ck(cudaStreamSynchronize(ctxs[0]->stream), "ddp sync save");
            V72CkptMetaInfo minfo{};
            minfo.arch = cfg.arch;
            minfo.utility_mode = "distill";
            minfo.gen = step;
            minfo.total_decisions = summary.total_states;
            minfo.wire_cols = mcfg.wire_width;
            minfo.privq_factorization_a = false;
            minfo.is_ema = false;
            minfo.ema_kind = "latest";
            const auto meta_lat = build_v72_ckpt_metadata(minfo);
            ctxs[0]
                ->student.save_safetensors(cfg.out_dir + "/latest.safetensors", false, &meta_lat);
            minfo.is_ema = true;
            minfo.ema_kind = "ema";
            const auto meta_ema = build_v72_ckpt_metadata(minfo);
            ctxs[0]->student.save_safetensors(
                cfg.out_dir + "/latest.ema.safetensors",
                true,
                &meta_ema
            );
        }
    }

    run_ranks(devs, test_same_gpu, [&](int r) {
        ck(cudaStreamSynchronize(ctxs[static_cast<Sz>(r)]->stream), "ddp end sync");
    });
    ck(cudaSetDevice(ctxs[0]->dev), "ddp end dev");
    {
        V72CkptMetaInfo minfo{};
        minfo.arch = cfg.arch;
        minfo.utility_mode = "distill";
        minfo.gen = summary.steps_done;
        minfo.total_decisions = summary.total_states;
        minfo.wire_cols = mcfg.wire_width;
        minfo.privq_factorization_a = false;
        minfo.is_ema = false;
        minfo.ema_kind = "latest";
        const auto meta_lat = build_v72_ckpt_metadata(minfo);
        ctxs[0]->student.save_safetensors(cfg.out_dir + "/latest.safetensors", false, &meta_lat);
        minfo.is_ema = true;
        minfo.ema_kind = "ema";
        const auto meta_ema = build_v72_ckpt_metadata(minfo);
        ctxs[0]->student.save_safetensors(cfg.out_dir + "/latest.ema.safetensors", true, &meta_ema);
    }
    return summary;
}

V72RlSummary run_v72_stage2a_ppo_ddp(const V72RlConfig& cfg, bool test_same_gpu) {
    const int W = std::max(1, cfg.gpus);
    if (W == 1 && !test_same_gpu) {
        return run_v72_stage2a_ppo(cfg);
    }
    if (cfg.search_distill_every > 0) {
        throw std::invalid_argument(
            "run_v72_stage2a_ppo_ddp: Stage-2B search-distill is not yet supported in "
            "multi-GPU DDP; use gpus=1"
        );
    }
    if (cfg.multi_lambda && cfg.utility_mode != V72UtilityMode::TenhouUma) {
        throw std::invalid_argument(
            "run_v72_stage2a_ppo_ddp: multi_lambda requires utility_mode == TenhouUma "
            "(per-lane lambda payoffs are only defined on Tenhou Uma)"
        );
    }
    const int r_accum = std::max(1, cfg.rollout_accum);
    if (r_accum > 1 && cfg.ppo_epochs > 1) {
        throw std::invalid_argument(
            "run_v72_stage2a_ppo_ddp: rollout_accum > 1 requires ppo_epochs == 1"
        );
    }
    const int start_gen = std::max(1, cfg.start_gen);
    if (cfg.start_gen < 1 || start_gen > cfg.gens) {
        throw std::invalid_argument("run_v72_stage2a_ppo_ddp: start_gen must be in [1, gens]");
    }
    std::filesystem::create_directories(cfg.out_dir);
    ScopedDdpSigusr1Guard sigusr1_guard;

    mahcu::TableSet tables_owner{};
    std::string tbl_err;
    if (!mahcu::load_tables(cfg.assets_dir, tables_owner, tbl_err)) {
        throw std::runtime_error("run_v72_stage2a_ppo_ddp: load_tables failed: " + tbl_err);
    }
    const V72ModelConfig acfg = make_ddp_rl_actor_cfg(cfg);
    const V72ModelConfig qcfg = make_ddp_rl_privq_cfg(cfg, acfg);
    if (cfg.enable_hyperball && acfg.is_v73_wire()) {
        throw std::invalid_argument(
            "run_v72_stage2a_ppo_ddp: enable_hyperball is incompatible with wire_version >= 7 "
            "(zero-init scorer.w_hero_seat would freeze at R=1e-6)"
        );
    }
    const bool use_actor_gpa = (cfg.actor_gpa_mu_x > 0.0F || cfg.actor_gpa_mu_y > 0.0F);
    if (use_actor_gpa) {
        if (cfg.enable_hyperball) {
            throw std::invalid_argument(
                "run_v72_stage2a_ppo_ddp: Smooth GPA is incompatible with Soft-Hyperball "
                "(--enable-hyperball)"
            );
        }
        if (!(cfg.actor_gpa_mu_x > 0.0F && cfg.actor_gpa_mu_x < 1.0F) ||
            !(cfg.actor_gpa_mu_y > 0.0F && cfg.actor_gpa_mu_y <= 1.0F)) {
            throw std::invalid_argument(
                "run_v72_stage2a_ppo_ddp: Smooth GPA requires actor_gpa_mu_x in (0,1) and "
                "actor_gpa_mu_y in (0,1]"
            );
        }
    }
    const bool is_v73 = acfg.is_v73_wire() || qcfg.is_v73_wire();
    const int ev_stride = acfg.effective_max_events();
    const Sz ev_s = static_cast<Sz>(ev_stride);
    const bool use_cand_target = acfg.enable_cand_target;
    const bool use_actor_qpub =
        acfg.enable_actor_q_pub_rank4 && (cfg.actor_qpub_rank4_weight > 0.0F);
    const bool use_reading_target = acfg.enable_reading_heads;
    const float eff_actor_rk4_w =
        (cfg.actor_rank4_weight >= 0.0F) ? cfg.actor_rank4_weight : cfg.rank4_weight;
    const float eff_actor_hlg_w =
        (cfg.actor_hlgauss_weight >= 0.0F) ? cfg.actor_hlgauss_weight : cfg.hlgauss_weight;
    const bool has_explicit_actor_vh =
        (cfg.actor_rank4_weight >= 0.0F) || (cfg.actor_hlgauss_weight >= 0.0F);
    const bool eff_skip_actor_vh = has_explicit_actor_vh
        ? (eff_actor_rk4_w <= 0.0F && eff_actor_hlg_w <= 0.0F)
        : (cfg.skip_actor_value_head || (eff_actor_rk4_w <= 0.0F && eff_actor_hlg_w <= 0.0F));
    const bool use_actor_vh_priv = (!eff_skip_actor_vh && cfg.actor_vh_priv_blend > 0.0F);
    double edm2_gamma0 = 0.0;
    double edm2_gamma1 = 0.0;
    std::string edm2_key0;
    std::string edm2_key1;
    if (cfg.enable_edm2_ema) {
        edm2_key0 = edm2_key_for_sigma_ddp(cfg.edm2_sigma0);
        edm2_key1 = edm2_key_for_sigma_ddp(cfg.edm2_sigma1);
        if (edm2_key0 == edm2_key1) {
            throw std::invalid_argument(
                "run_v72_stage2a_ppo_ddp: edm2_sigma0 and edm2_sigma1 must produce distinct keys"
            );
        }
        edm2_gamma0 = edm2_sigma_rel_to_gamma_ddp(static_cast<double>(cfg.edm2_sigma0));
        edm2_gamma1 = edm2_sigma_rel_to_gamma_ddp(static_cast<double>(cfg.edm2_sigma1));
    }
    const bool qboost4_active = cfg.qboost_4seat && cfg.dist_q_rank4;
    const V72PayoffVec payoff_vec = v72_payoff_vec(cfg.utility_mode, cfg.uma_lambda);
    const bool has_actor_ckpt = !cfg.init_actor_ckpt.empty() &&
        cfg.init_actor_ckpt != "__scratch__" && cfg.init_actor_ckpt != "__synthetic__";
    const bool is_scratch =
        cfg.from_scratch || cfg.init_actor_ckpt.empty() || cfg.init_actor_ckpt == "__scratch__";
    const bool need_bc_kl = (cfg.kl_bc_beta > 0.0F);
    const bool need_bc_anchor_wd = !is_scratch && (cfg.actor_anchor_wd > 0.0F);
    const bool need_actor_bc = need_bc_kl || need_bc_anchor_wd;

    if (start_gen > 1 && !cfg.resume_opt_state_path.empty()) {
        const auto expected_ckpt_gen = static_cast<std::int64_t>(start_gen - 1);
        auto verify_resume_ckpt_gen = [&](const char* role, const std::string& path) {
            std::int64_t ckpt_gen = -1;
            if (read_v72_safetensors_metadata_gen(path, ckpt_gen) &&
                ckpt_gen != expected_ckpt_gen) {
                throw std::runtime_error(
                    std::string("run_v72_stage2a_ppo_ddp: ") + role +
                    " checkpoint __metadata__[\"gen\"] mismatch in " + path + " (file gen=" +
                    std::to_string(ckpt_gen) + ", expected " + std::to_string(expected_ckpt_gen) +
                    " for start_gen=" + std::to_string(start_gen) +
                    "; possible mid-save SIGKILL tear)"
                );
            }
        };
        if (has_actor_ckpt) {
            verify_resume_ckpt_gen("actor", cfg.init_actor_ckpt);
        }
        if (!cfg.init_privq_ckpt.empty() && cfg.init_privq_ckpt != "__synthetic__") {
            verify_resume_ckpt_gen("privq", cfg.init_privq_ckpt);
        }
    }

    std::vector<int> devs(static_cast<Sz>(W), 0);
    if (!test_same_gpu) {
        for (int r = 0; r < W; ++r) {
            devs[static_cast<Sz>(r)] = r;
        }
    }
    hydra3::v71::V71DdpCollective ddp;
    if (test_same_gpu) {
        ddp.init_test_host_only(devs);
    } else {
        ddp.init(devs, {}, 0);  // auto-max NV6 bandwidth (override via HYDRA3_NCCL_CTAS)
    }

    struct RlRank {
        RlRank() = default;
        RlRank(const RlRank&) = delete;
        RlRank& operator=(const RlRank&) = delete;

        int dev = 0;
        cudaStream_t stream = nullptr;
        std::unique_ptr<mahcu::CudaBatch> batch;
        std::unique_ptr<mahcu::CudaBatch> fork_batch;
        V72ModelParams actor, actor_bc, actor_ema, privq, privq_ema;
        V72ModelWorkspace ws_a, ws_q;
        std::vector<std::unique_ptr<V72ModelParams>> league_models;
        std::unique_ptr<V72ModelWorkspace> ws_league;
        detail::V72CriticReplayRing replay_ring;
        detail::V72TerminalCriticRing tv_ring;
        V72OptState opt_a_muon, opt_q_muon;
        std::uint8_t *opp_seat_model = nullptr, *hero_mask = nullptr, *opp_ch_tmp = nullptr;
        U32 *hero_cnt_t_dev = nullptr, *h_hero_cnt_t = nullptr;
        cudaEvent_t hero_cnt_ev = nullptr;
        std::int32_t* opp_actions_tmp = nullptr;
        float *opp_lp_tmp = nullptr, *beh_lp = nullptr;
        int league_slice_start = 0;
        int league_slice_len = 0;
        bool use_league_slice = false;
        U32 opp_cap_cands = 0U;
        std::int8_t* opp_desc_c = nullptr;
        std::uint16_t* opp_cand_feat_c = nullptr;
        U32 *opp_offsets = nullptr, *d_tc_opp = nullptr, *h_tc_opp_pin = nullptr;
        cudaEvent_t league_tc_ev = nullptr;
        // Optional per-rank counterfactual fork buffers (allocated iff num_forks > 0)
        float* fork_keys_b = nullptr;
        int *fork_src_lane = nullptr, *fork_src_t = nullptr;
        std::uint8_t *fork_is_unif = nullptr, *fork_valid = nullptr, *fork_alt_idx = nullptr,
                     *fork_root_seat = nullptr;
        std::uint8_t *fork_done_2f = nullptr, *fork_steps_2f = nullptr, *fork_lc = nullptr,
                     *fork_cur_p = nullptr;
        float *fork_alt_qprob = nullptr, *fork_c_a = nullptr, *fork_c_b = nullptr;
        float *fork_acc_r_2f = nullptr, *fork_term_rk4_2f = nullptr, *fork_boot_rk4 = nullptr;
        float *fork_g_a = nullptr, *fork_g_b = nullptr, *fork_rk4_a = nullptr,
              *fork_rk4_b = nullptr;
        float* q_pair_grad_mb = nullptr;
        float *regret_priv = nullptr, *regret_grad_mb = nullptr, *dr_blend_buf = nullptr;
        float *fork_d_a = nullptr, *fork_d_b = nullptr;
        std::int32_t* fork_actions_2f = nullptr;
        std::int8_t* fork_desc_c = nullptr;
        U32* fork_offs = nullptr;
        mahcu::LaneRolloutMeta *fork_meta_pre = nullptr, *fork_meta_post = nullptr;
        double fork_s_xy = 0.0, fork_s_xx = 0.0;
        int fork_u_valid = 0, fork_u_sign_ok = 0;
        int fork_s_valid = 0, fork_s_sign_ok = 0;
        double regret_s_xy = 0.0, regret_s_xx = 0.0, regret_mse_sum = 0.0;
        int regret_u_sign_ok = 0, regret_s_sign_ok = 0;
        std::vector<double> regret_u_dd;
        std::vector<double> regret_u_dg;
        bool fork_ran = false;
        float *am = nullptr, *av = nullptr, *agn = nullptr;
        float *qm = nullptr, *qv = nullptr, *qgn = nullptr;
        U32 *anf = nullptr, *qnf = nullptr;
        std::uint8_t *a_wd_mask = nullptr, *q_wd_mask = nullptr;
        // Single-tick rollout buffers ([T, ...])
        std::uint16_t *tok71 = nullptr, *tok_pub = nullptr, *tok_priv = nullptr;
        std::uint16_t *tok_ext = nullptr, *boot_tok_ext = nullptr;
        std::uint16_t *cand_feat_d = nullptr, *cand_feat_c = nullptr;
        std::uint16_t *boot_cand_feat_c = nullptr, *fork_cand_feat_c = nullptr;
        std::uint16_t* pack_cand_feat = nullptr;
        std::uint16_t *boot_pub = nullptr, *boot_priv = nullptr;
        std::int8_t *desc_d = nullptr, *desc_c = nullptr;
        U32 *offs = nullptr, *d_tc = nullptr, *ev_u32 = nullptr, *boot_ev = nullptr;
        std::uint8_t *lc = nullptr, *ch = nullptr, *cw = nullptr;
        std::uint8_t *actor_seat = nullptr, *valid_step = nullptr, *round_id = nullptr;
        std::uint8_t* term_done = nullptr;
        std::uint8_t *kyoku_done = nullptr, *term_rk4_abs = nullptr, *boot_cur_p = nullptr;
        std::int32_t *evl = nullptr, *boot_evl = nullptr, *acts = nullptr;
        U64 *b2_wait_u64 = nullptr, *b2_danger_u64 = nullptr;
        mahcu::LaneRolloutMeta *m_pre = nullptr, *m_post = nullptr;
        float *old_lp = nullptr, *ema_lp = nullptr, *bc_lp = nullptr, *qp = nullptr;
        float *ve = nullptr, *q_ch = nullptr, *v_rk4_act = nullptr, *rew4 = nullptr,
              *ds4_pts = nullptr;
        float *adv = nullptr, *ret = nullptr;
        float *boot_rk4_abs = nullptr, *rk4_soft = nullptr, *hlg = nullptr, *hlg_mask = nullptr;
        float *b1c = nullptr, *b1r = nullptr, *b1k = nullptr, *b2w = nullptr, *b2d = nullptr;
        float *reading_opp = nullptr, *reading_tile = nullptr;
        float *cand_target_mb = nullptr, *cand_target_mask_mb = nullptr;
        float *dl_ext = nullptr, *qt_mb = nullptr, *qm_mb = nullptr;
        float *qrk4_t_mb = nullptr, *qrk4_m_mb = nullptr;
        // ADR-V72-038 Tier-1 VR optional buffers (allocated iff corresponding flag enabled)
        float *v_exp4_rel = nullptr, *q_ch4_rel = nullptr;
        float *adv_raw = nullptr, *opp_cv_unit = nullptr;
        double *cstar_opp_stats5 = nullptr, *h_cstar_opp5 = nullptr;
        cudaEvent_t cstar_opp_ev = nullptr;
        float *qrk4_opp_t_mb = nullptr, *qrk4_opp_m_mb = nullptr, *tv_qrk4_opp_mb = nullptr;
        std::int8_t* boot_desc_c = nullptr;
        U32* boot_offs = nullptr;
        std::uint8_t* boot_lc = nullptr;
        float *boot_beh_lp = nullptr, *boot_v_exp_abs = nullptr;
        float *cstar_stats8 = nullptr, *h_cstar8 = nullptr;
        // ADR-V72-038 Tier-2 VR optional buffers (allocated iff aivat_in_rl or imag_deal_m > 0)
        float* chance_cv4 = nullptr;
        float* score_wt = nullptr;
        mahcu::AivatLaneState* aivat_states = nullptr;
        float* aivat_delta_ch = nullptr;
        float* aivat_w_lag = nullptr;
        double* aivat_gram463 = nullptr;
        double* h_aivat_gram_pin = nullptr;
        float* h_aivat_w_pin = nullptr;
        cudaEvent_t aivat_gram_ev = nullptr;
        float* eval_ema_f32 = nullptr;
        float* actor_edm2_0_f32 = nullptr;
        float* actor_edm2_1_f32 = nullptr;
        float* actor_gpa_z_f32 = nullptr;
        float* actor_gpa_tmp_f32 = nullptr;
        Bf16* priv_q_rk4_bf16 = nullptr;
        Bf16* pack_priv_q_rk4_bf16 = nullptr;
        float* d_q_pub_mb = nullptr;
        Bf16* priv_v_rk4_bf16 = nullptr;
        Bf16* priv_v_hlg_bf16 = nullptr;
        float* actor_rk4_blend_mb = nullptr;
        std::uint8_t* lane_lid = nullptr;
        float* lane_lambda = nullptr;
        std::unique_ptr<mahcu::CudaBatch> imag_batch;
        int imag_cap = 0;
        int gen_imag_deal_n = 0;
        int *kd_t = nullptr, *kd_g = nullptr;
        std::uint8_t* kd_dealer = nullptr;
        U32 *kd_cnt = nullptr, *h_kd_cnt_pin = nullptr;
        std::uint16_t *imag_tok71 = nullptr, *imag_tok_pub = nullptr, *imag_tok_priv = nullptr;
        std::uint16_t* imag_tok_ext = nullptr;
        std::int8_t* imag_desc_dense = nullptr;
        float *imag_v_real = nullptr, *imag_v_sum = nullptr;
        mahcu::EngineConfig ecfg{};
        bool pack2_enabled = false;
        U32* pack_offsets = nullptr;
        std::int8_t* pack_desc = nullptr;
        float *pack_old_lp = nullptr, *pack_ema_lp = nullptr, *pack_bc_lp = nullptr;
        float *pack_qp = nullptr, *pack_tmp_lp = nullptr;
        float *rll2 = nullptr, *ppod6 = nullptr, *reg6 = nullptr, *cl7 = nullptr;
        float *al7 = nullptr, *replay_cl7 = nullptr;
        double *critic_ev6 = nullptr, *ema_rd2 = nullptr;
        double *stage_critic_ev15 = nullptr, *cat_ent_stats8 = nullptr, *eg_norm_stats3 = nullptr;
        U32 *style7 = nullptr, *game4 = nullptr;
        U32* h_tc = nullptr;
        float* h_m16 = nullptr;
        U32* h_u16 = nullptr;
        double* h_diag_f64 = nullptr;
        bool use_gh200 = false;
        bool gh_fork_pending = false;
        bool gh_fork_has_regret = false;
        cudaEvent_t gh_tc_ev = nullptr;
        cudaEvent_t gh_fork_ev = nullptr;
        cudaEvent_t gh_tv_ev = nullptr;
        cudaEvent_t gh_ep0_ev = nullptr;
        cudaEvent_t gh_kd_cnt_ev = nullptr;
        float* gh_ep0_pin = nullptr;
        U32* gh_tv_pin = nullptr;
        float* gh_tv_loss_pin = nullptr;
        std::uint8_t* gh_fork_u8_pin = nullptr;
        float* gh_fork_f32_pin = nullptr;
        U32 cap_cands = 0U;
        U64 rng = 0ULL;
        U64 base_seed = 0ULL;
        U64 reset_epoch = 1ULL;
        std::vector<int> tc_t;
        std::vector<int> ev_t;

        U64 next_epoch_seed() noexcept {
            const U64 e = reset_epoch++;
            return mahcu::mix_u64(
                mahcu::mix_u64(base_seed) ^
                mahcu::mix_u64(e * static_cast<U64>(0x9E3779B97F4A7C15ULL) + 0xDD72C001ULL)
            );
        }

        ~RlRank() {
            (void)cudaSetDevice(dev);
            if (stream != nullptr) {
                (void)cudaStreamSynchronize(stream);
            }
            ws_a.free_all();
            ws_q.free_all();
            if (ws_league != nullptr) {
                ws_league->free_all();
            }
            tv_ring.release();
            replay_ring.release();
            auto fr = [](auto*& p) {
                if (p != nullptr) {
                    (void)cudaFree(p);
                    p = nullptr;
                }
            };
            fr(am);
            fr(av);
            fr(agn);
            fr(anf);
            fr(qm);
            fr(qv);
            fr(qgn);
            fr(qnf);
            fr(a_wd_mask);
            fr(q_wd_mask);
            fr(tok71);
            fr(tok_pub);
            fr(tok_priv);
            fr(tok_ext);
            fr(boot_tok_ext);
            fr(cand_feat_d);
            fr(cand_feat_c);
            fr(boot_cand_feat_c);
            fr(fork_cand_feat_c);
            fr(pack_cand_feat);
            fr(boot_pub);
            fr(boot_priv);
            fr(desc_d);
            fr(desc_c);
            fr(offs);
            fr(d_tc);
            fr(ev_u32);
            fr(boot_ev);
            fr(lc);
            fr(ch);
            fr(cw);
            fr(actor_seat);
            fr(valid_step);
            fr(round_id);
            fr(term_done);
            fr(kyoku_done);
            fr(term_rk4_abs);
            fr(boot_cur_p);
            fr(evl);
            fr(boot_evl);
            fr(acts);
            fr(b2_wait_u64);
            fr(b2_danger_u64);
            fr(m_pre);
            fr(m_post);
            fr(old_lp);
            fr(ema_lp);
            fr(bc_lp);
            fr(qp);
            fr(ve);
            fr(q_ch);
            fr(v_rk4_act);
            fr(rew4);
            fr(ds4_pts);
            fr(adv);
            fr(ret);
            fr(boot_rk4_abs);
            fr(rk4_soft);
            fr(hlg);
            fr(hlg_mask);
            fr(b1c);
            fr(b1r);
            fr(b1k);
            fr(b2w);
            fr(b2d);
            fr(reading_opp);
            fr(reading_tile);
            fr(cand_target_mb);
            fr(cand_target_mask_mb);
            fr(dl_ext);
            fr(qt_mb);
            fr(qm_mb);
            fr(qrk4_t_mb);
            fr(qrk4_m_mb);
            fr(v_exp4_rel);
            fr(q_ch4_rel);
            fr(adv_raw);
            fr(opp_cv_unit);
            fr(cstar_opp_stats5);
            if (h_cstar_opp5 != nullptr) {
                (void)cudaFreeHost(h_cstar_opp5);
                h_cstar_opp5 = nullptr;
            }
            if (cstar_opp_ev != nullptr) {
                (void)cudaEventDestroy(cstar_opp_ev);
                cstar_opp_ev = nullptr;
            }
            fr(qrk4_opp_t_mb);
            fr(qrk4_opp_m_mb);
            fr(tv_qrk4_opp_mb);
            fr(boot_desc_c);
            fr(boot_offs);
            fr(boot_lc);
            fr(boot_beh_lp);
            fr(boot_v_exp_abs);
            fr(cstar_stats8);
            if (h_cstar8 != nullptr) {
                (void)cudaFreeHost(h_cstar8);
                h_cstar8 = nullptr;
            }
            fr(chance_cv4);
            fr(score_wt);
            fr(aivat_states);
            fr(aivat_delta_ch);
            fr(aivat_w_lag);
            fr(aivat_gram463);
            fr(eval_ema_f32);
            fr(actor_edm2_0_f32);
            fr(actor_edm2_1_f32);
            fr(actor_gpa_z_f32);
            fr(actor_gpa_tmp_f32);
            fr(priv_q_rk4_bf16);
            fr(pack_priv_q_rk4_bf16);
            fr(d_q_pub_mb);
            fr(priv_v_rk4_bf16);
            fr(priv_v_hlg_bf16);
            fr(actor_rk4_blend_mb);
            fr(lane_lid);
            fr(lane_lambda);
            if (h_aivat_gram_pin != nullptr) {
                (void)cudaFreeHost(h_aivat_gram_pin);
                h_aivat_gram_pin = nullptr;
            }
            if (h_aivat_w_pin != nullptr) {
                (void)cudaFreeHost(h_aivat_w_pin);
                h_aivat_w_pin = nullptr;
            }
            if (aivat_gram_ev != nullptr) {
                (void)cudaEventDestroy(aivat_gram_ev);
                aivat_gram_ev = nullptr;
            }
            imag_batch.reset();
            fr(kd_t);
            fr(kd_g);
            fr(kd_dealer);
            fr(kd_cnt);
            if (h_kd_cnt_pin != nullptr) {
                (void)cudaFreeHost(h_kd_cnt_pin);
                h_kd_cnt_pin = nullptr;
            }
            fr(imag_tok71);
            fr(imag_desc_dense);
            fr(imag_tok_pub);
            fr(imag_tok_priv);
            fr(imag_tok_ext);
            fr(imag_v_real);
            fr(imag_v_sum);
            fr(pack_offsets);
            fr(pack_desc);
            fr(pack_old_lp);
            fr(pack_ema_lp);
            fr(pack_bc_lp);
            fr(pack_qp);
            fr(pack_tmp_lp);
            fr(rll2);
            fr(ppod6);
            fr(reg6);
            fr(cl7);
            fr(al7);
            fr(replay_cl7);
            fr(critic_ev6);
            fr(ema_rd2);
            fr(stage_critic_ev15);
            fr(cat_ent_stats8);
            fr(eg_norm_stats3);
            fr(style7);
            fr(game4);
            fr(opp_seat_model);
            fr(hero_mask);
            fr(hero_cnt_t_dev);
            fr(opp_actions_tmp);
            fr(opp_ch_tmp);
            fr(opp_lp_tmp);
            fr(beh_lp);
            fr(opp_desc_c);
            fr(opp_cand_feat_c);
            fr(opp_offsets);
            fr(d_tc_opp);
            fr(fork_keys_b);
            fr(fork_src_lane);
            fr(fork_src_t);
            fr(fork_is_unif);
            fr(fork_valid);
            fr(fork_alt_idx);
            fr(fork_root_seat);
            fr(fork_done_2f);
            fr(fork_steps_2f);
            fr(fork_lc);
            fr(fork_cur_p);
            fr(fork_alt_qprob);
            fr(fork_c_a);
            fr(fork_c_b);
            fr(fork_acc_r_2f);
            fr(fork_term_rk4_2f);
            fr(fork_boot_rk4);
            fr(fork_g_a);
            fr(fork_g_b);
            fr(fork_rk4_a);
            fr(fork_rk4_b);
            fr(q_pair_grad_mb);
            fr(regret_priv);
            fr(regret_grad_mb);
            fr(dr_blend_buf);
            fr(fork_d_a);
            fr(fork_d_b);
            fr(fork_actions_2f);
            fr(fork_desc_c);
            fr(fork_offs);
            fr(fork_meta_pre);
            fr(fork_meta_post);
            if (h_tc != nullptr) {
                (void)cudaFreeHost(h_tc);
            }
            if (h_m16 != nullptr) {
                (void)cudaFreeHost(h_m16);
            }
            if (h_u16 != nullptr) {
                (void)cudaFreeHost(h_u16);
            }
            if (h_diag_f64 != nullptr) {
                (void)cudaFreeHost(h_diag_f64);
            }
            auto de = [](cudaEvent_t& e) {
                if (e != nullptr) {
                    (void)cudaEventDestroy(e);
                    e = nullptr;
                }
            };
            auto fh = [](auto*& p) {
                if (p != nullptr) {
                    (void)cudaFreeHost(p);
                    p = nullptr;
                }
            };
            de(gh_tc_ev);
            de(gh_fork_ev);
            de(gh_tv_ev);
            de(gh_ep0_ev);
            de(gh_kd_cnt_ev);
            de(hero_cnt_ev);
            de(league_tc_ev);
            fh(gh_ep0_pin);
            fh(h_hero_cnt_t);
            fh(h_tc_opp_pin);
            fh(gh_tv_pin);
            fh(gh_tv_loss_pin);
            fh(gh_fork_u8_pin);
            fh(gh_fork_f32_pin);
            if (stream != nullptr) {
                (void)cudaStreamDestroy(stream);
            }
        }
    };

    const int B = cfg.games;
    const int T = cfg.horizon;
    const Sz b = static_cast<Sz>(B);
    const Sz t_sz = static_cast<Sz>(T);
    const U32 cap_cands = static_cast<U32>(B) * 64U;
    const Sz cc = static_cast<Sz>(cap_cands);
    const int max_forks = (cfg.fork_max_count > 0) ? std::min(B / 2, cfg.fork_max_count) : 0;
    const int num_forks =
        (cfg.fork_audit_prob > 0.0F && cfg.fork_max_count > 0 && B >= 2 && cfg.fork_horizon >= 1)
        ? std::min(
              max_forks,
              std::max(
                  1,
                  static_cast<int>(std::lround(
                      static_cast<double>(cfg.fork_audit_prob) * static_cast<double>(B * T)
                  ))
              )
          )
        : 0;

    std::vector<std::unique_ptr<RlRank>> ranks(static_cast<Sz>(W));
    for (int r = 0; r < W; ++r) {
        ranks[static_cast<Sz>(r)] = std::make_unique<RlRank>();
    }
    run_ranks(devs, test_same_gpu, [&](int r) {
        auto& rk = *ranks[static_cast<Sz>(r)];
        rk.dev = devs[static_cast<Sz>(r)];
        rk.cap_cands = cap_cands;
        rk.tc_t.assign(t_sz, 0);
        rk.ev_t.assign(t_sz, 0);
        rk.base_seed =
            mahcu::lane_seed(mahcu::mix_u64(cfg.seed ^ static_cast<U64>(0xC0FFEE72ULL)), r + 1);
        const U64 start_off = static_cast<U64>(std::max(0, start_gen - 1));
        rk.rng = start_off * 1000ULL;
        rk.reset_epoch = 1ULL + start_off * static_cast<U64>(cfg.horizon + 1);
        ck(cudaStreamCreate(&rk.stream), "ddp rl stream");
        mahcu::EngineConfig ecfg{};
        ecfg.fused_riichi = true;
        rk.ecfg = ecfg;
        rk.batch =
            std::make_unique<mahcu::CudaBatch>(tables_owner.view, ecfg, B, rk.base_seed, false);
        rk.batch->reset_with_epoch_async(rk.next_epoch_seed(), rk.stream);

        rk.actor.allocate_and_init(acfg, cfg.seed + 11ULL, true);
        if (r == 0) {
            if (has_actor_ckpt) {
                rk.actor.load_safetensors(cfg.init_actor_ckpt, false);
            }
            if (!cfg.init_actor_ema_ckpt.empty()) {
                rk.actor.load_safetensors(cfg.init_actor_ema_ckpt, true);
            }
        }
        if (need_actor_bc) {
            rk.actor_bc.allocate_and_init(acfg, cfg.seed + 11ULL, false);
        }
        rk.actor_ema.allocate_and_init(acfg, cfg.seed + 11ULL, false);
        rk.privq.allocate_and_init(qcfg, cfg.seed + 29ULL, true, qboost4_active);
        if (r == 0) {
            if (!cfg.init_privq_ckpt.empty()) {
                rk.privq.load_safetensors(cfg.init_privq_ckpt, false);
            } else if (has_actor_ckpt) {
                rk.privq.init_privq_from_actor(rk.actor, rk.stream);
                ck(cudaStreamSynchronize(rk.stream), "ddp init_privq_from_actor");
            }
            if (!cfg.init_privq_ema_ckpt.empty()) {
                rk.privq.load_safetensors(cfg.init_privq_ema_ckpt, true);
            }
        }
        rk.privq_ema.allocate_and_init(qcfg, cfg.seed + 29ULL, false, qboost4_active);
        rk.use_gh200 = gh200::v72_use_gh200_opt();
        if (rk.use_gh200 && B <= 1024 && T >= 2) {
            std::size_t free_b = 0U;
            std::size_t total_b = 0U;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                rk.pack2_enabled = (free_b >= (std::size_t{16384U} << 20U));
            }
        }
        const int pack_mult = rk.pack2_enabled ? 2 : 1;
        const Sz pack_m = static_cast<Sz>(pack_mult);
        rk.ws_a.allocate(acfg, B * pack_mult, static_cast<int>(cap_cands) * pack_mult);

        auto mal = [](auto*& p, Sz n) {
            ck(cudaMalloc(&p, n * sizeof(*p)), "ddp rl mal");
            ck(cudaMemset(p, 0, n * sizeof(*p)), "ddp rl memset");
        };
        if (cfg.use_muon) {
            rk.opt_a_muon.allocate(rk.actor);
            rk.opt_q_muon.allocate(rk.privq);
        } else {
            mal(rk.am, rk.actor.total_numel);
            mal(rk.av, rk.actor.total_numel);
            mal(rk.agn, 8U);
            mal(rk.anf, 2U);
            mal(rk.qm, rk.privq.total_numel);
            mal(rk.qv, rk.privq.total_numel);
            mal(rk.qgn, 8U);
            mal(rk.qnf, 2U);
            mal(rk.a_wd_mask, rk.actor.total_numel);
            mal(rk.q_wd_mask, rk.privq.total_numel);
            const std::vector<std::uint8_t> h_amask = v72_build_adam_wd_mask(rk.actor);
            const std::vector<std::uint8_t> h_qmask = v72_build_adam_wd_mask(rk.privq);
            ck(cudaMemcpy(rk.a_wd_mask, h_amask.data(), h_amask.size(), cudaMemcpyHostToDevice),
               "ddp h2d awm");
            ck(cudaMemcpy(rk.q_wd_mask, h_qmask.data(), h_qmask.size(), cudaMemcpyHostToDevice),
               "ddp h2d qwm");
        }
        mal(rk.tok71, b * 39U * 64U);
        mal(rk.desc_d, b * static_cast<Sz>(kMaxActV71) * 16U);
        mal(rk.b2_wait_u64, b * 3U);
        mal(rk.b2_danger_u64, b * 3U);
        mal(rk.boot_pub, b * static_cast<Sz>(kV72PublicWireFloats));
        mal(rk.boot_priv, b * static_cast<Sz>(kV72PrivWireFloats));
        mal(rk.boot_ev, b * ev_s);
        mal(rk.boot_evl, b);
        mal(rk.boot_cur_p, b);
        mal(rk.boot_rk4_abs, b * 16U);
        mal(rk.d_tc, 2U);
        mal(rk.acts, b);
        mal(rk.m_pre, b);
        mal(rk.m_post, b);
        mal(rk.tok_pub, t_sz * b * static_cast<Sz>(kV72PublicWireFloats));
        mal(rk.tok_priv, t_sz * b * static_cast<Sz>(kV72PrivWireFloats));
        mal(rk.ev_u32, t_sz * b * ev_s);
        mal(rk.evl, t_sz * b);
        mal(rk.desc_c, t_sz * cc * 16U);
        if (is_v73) {
            constexpr Sz kExtFloats = static_cast<Sz>(kV72SeqLen * kV73TokExtCols);
            constexpr Sz kCfCols = static_cast<Sz>(kV73CandFeatCols);
            mal(rk.tok_ext, t_sz * b * kExtFloats);
            mal(rk.boot_tok_ext, b * kExtFloats);
            mal(rk.cand_feat_d, b * static_cast<Sz>(kMaxActV71) * kCfCols);
            mal(rk.cand_feat_c, t_sz * cc * kCfCols);
            if (rk.pack2_enabled) {
                mal(rk.pack_cand_feat, cc * 2U * kCfCols);
            }
            if (cfg.unify_trunc_head) {
                mal(rk.boot_cand_feat_c, cc * kCfCols);
            }
        }
        if (use_reading_target) {
            mal(rk.reading_opp, t_sz * b * 3U * static_cast<Sz>(kV73ReadingOppDim));
            mal(rk.reading_tile, t_sz * b * 34U * static_cast<Sz>(kV73ReadingTileDim));
        }
        if (use_cand_target) {
            mal(rk.cand_target_mb, cc * pack_m * static_cast<Sz>(kV73CandTargetDim));
            mal(rk.cand_target_mask_mb, cc * pack_m);
        }
        if (use_actor_qpub) {
            mal(rk.priv_q_rk4_bf16, t_sz * cc * 4U);
            if (rk.pack2_enabled) {
                mal(rk.pack_priv_q_rk4_bf16, cc * 2U * 4U);
            }
            mal(rk.d_q_pub_mb, cc * pack_m * 4U);
        }
        if (use_actor_vh_priv) {
            mal(rk.priv_v_rk4_bf16, t_sz * b * 16U);
            mal(rk.priv_v_hlg_bf16, t_sz * b * static_cast<Sz>(acfg.hl_gauss_bins));
            mal(rk.actor_rk4_blend_mb, b * pack_m * 16U);
        }
        if (use_actor_gpa) {
            mal(rk.actor_gpa_z_f32, rk.actor.total_numel);
            mal(rk.actor_gpa_tmp_f32, rk.actor.total_numel);
        }
        mal(rk.offs, t_sz * b);
        mal(rk.lc, t_sz * b);
        mal(rk.old_lp, t_sz * cc);
        mal(rk.ema_lp, t_sz * cc);
        if (need_bc_kl) {
            mal(rk.bc_lp, t_sz * cc);
        }
        mal(rk.qp, t_sz * cc);
        mal(rk.ch, t_sz * b);
        mal(rk.cw, t_sz * b);
        mal(rk.ve, t_sz * b);
        mal(rk.q_ch, t_sz * b);
        mal(rk.v_rk4_act, t_sz * b * 4U);
        mal(rk.actor_seat, t_sz * b);
        mal(rk.valid_step, t_sz * b);
        mal(rk.round_id, t_sz * b);
        mal(rk.rew4, t_sz * b * 4U);
        mal(rk.ds4_pts, t_sz * b * 4U);
        mal(rk.term_done, t_sz * b);
        mal(rk.kyoku_done, t_sz * b);
        mal(rk.term_rk4_abs, t_sz * b * 4U);
        mal(rk.adv, t_sz * b);
        mal(rk.ret, t_sz * b);
        mal(rk.b1c, t_sz * b * 148U);
        mal(rk.b1r, t_sz * b * 4U);
        mal(rk.b1k, t_sz * b * 37U);
        mal(rk.b2w, t_sz * b * 102U);
        mal(rk.b2d, t_sz * b * 102U);
        mal(rk.rk4_soft, t_sz * b * 16U);
        mal(rk.hlg, t_sz * b);
        mal(rk.hlg_mask, t_sz * b);
        mal(rk.dl_ext, cc * pack_m);
        mal(rk.qt_mb, cc * pack_m);
        mal(rk.qm_mb, cc * pack_m);
        mal(rk.qrk4_t_mb, cc * 4U * pack_m);
        mal(rk.qrk4_m_mb, cc * pack_m);
        if (rk.pack2_enabled) {
            mal(rk.pack_offsets, b * 2U);
            mal(rk.pack_desc, cc * 2U * 16U);
            mal(rk.pack_old_lp, cc * 2U);
            mal(rk.pack_ema_lp, cc * 2U);
            if (need_bc_kl) {
                mal(rk.pack_bc_lp, cc * 2U);
            }
            mal(rk.pack_qp, cc * 2U);
            mal(rk.pack_tmp_lp, cc * 2U);
        }
        mal(rk.rll2, 2U);
        mal(rk.ppod6, 6U);
        mal(rk.reg6, 6U);
        mal(rk.cl7, 7U);
        mal(rk.al7, 7U);
        mal(rk.replay_cl7, 7U);
        mal(rk.critic_ev6, 6U);
        mal(rk.ema_rd2, 2U);
        mal(rk.stage_critic_ev15, 15U);
        mal(rk.cat_ent_stats8, 8U);
        mal(rk.eg_norm_stats3, 3U);
        mal(rk.style7, 7U);
        mal(rk.game4, 4U);
        if (cfg.multi_lambda) {
            mal(rk.lane_lid, b);
            mal(rk.lane_lambda, b * pack_m);
            static constexpr float kLamGrid[5] = {2.5F, 7.4F, 8.5F, 10.0F, 12.0F};
            std::vector<std::uint8_t> h_lid(b);
            std::vector<float> h_lam(b);
            for (int g = 0; g < B; ++g) {
                const int rem = g & 7;
                const std::uint8_t lid = (rem < 4) ? 2U
                    : (rem == 4)                   ? 0U
                    : (rem == 5)                   ? 1U
                    : (rem == 6)                   ? 3U
                                                   : 4U;
                h_lid[static_cast<Sz>(g)] = lid;
                h_lam[static_cast<Sz>(g)] = kLamGrid[lid];
            }
            ck(cudaMemcpyAsync(rk.lane_lid, h_lid.data(), b, cudaMemcpyHostToDevice, rk.stream),
               "ddp h2d lid");
            ck(cudaMemcpyAsync(
                   rk.lane_lambda,
                   h_lam.data(),
                   b * sizeof(float),
                   cudaMemcpyHostToDevice,
                   rk.stream
               ),
               "ddp h2d lam");
            if (pack_mult > 1) {
                ck(cudaMemcpyAsync(
                       rk.lane_lambda + b,
                       h_lam.data(),
                       b * sizeof(float),
                       cudaMemcpyHostToDevice,
                       rk.stream
                   ),
                   "ddp h2d lam2");
            }
        }
        if (cfg.critic_replay_gens > 0 && cfg.critic_replay_passes > 0) {
            rk.replay_ring.allocate(
                cfg.critic_replay_gens,
                T,
                B,
                cap_cands,
                qcfg.enable_event_gru,
                qcfg.wire_version,
                ev_stride
            );
        }
        if (cfg.tv_critic_slots > 0 && cfg.tv_critic_cap > 0) {
            rk.tv_ring.allocate(
                B,
                T,
                cfg.tv_critic_slots,
                cfg.tv_critic_cap,
                qcfg.enable_event_gru,
                cfg.dist_q_rank4,
                rk.stream,
                qcfg.wire_version,
                ev_stride,
                cfg.tv_batch_size
            );
        }
        const int tv_ws_b = rk.tv_ring.enabled() ? rk.tv_ring.batch_tv : 0;
        const int privq_ws_batch = std::max(B * pack_mult, tv_ws_b);
        const int privq_ws_cands = std::max(static_cast<int>(cap_cands) * pack_mult, tv_ws_b);
        rk.ws_q.allocate(qcfg, privq_ws_batch, privq_ws_cands, false, qboost4_active);
        if (qboost4_active) {
            mal(rk.v_exp4_rel, t_sz * b * 4U);
            mal(rk.q_ch4_rel, t_sz * b * 4U);
            mal(rk.adv_raw, t_sz * b);
            mal(rk.opp_cv_unit, t_sz * b);
            mal(rk.cstar_opp_stats5, 5U);
            ck(cudaMallocHost(&rk.h_cstar_opp5, 5U * sizeof(double)), "ddp pin cstar_opp5");
            ck(cudaEventCreateWithFlags(&rk.cstar_opp_ev, cudaEventDisableTiming),
               "ddp cstar_opp_ev");
            mal(rk.qrk4_opp_t_mb, cc * 12U * pack_m);
            mal(rk.qrk4_opp_m_mb, cc * pack_m);
            if (rk.tv_ring.enabled()) {
                mal(rk.tv_qrk4_opp_mb, static_cast<Sz>(rk.tv_ring.batch_tv) * 12U);
            }
        }
        if (cfg.unify_trunc_head) {
            mal(rk.boot_desc_c, cc * 16U);
            mal(rk.boot_offs, b);
            mal(rk.boot_lc, b);
            mal(rk.boot_beh_lp, cc);
            mal(rk.boot_v_exp_abs, b * 4U);
        }
        if (cfg.adaptive_dr_cstar) {
            mal(rk.cstar_stats8, 8U);
            ck(cudaMallocHost(&rk.h_cstar8, 8U * sizeof(float)), "ddp pin cstar8");
        }
        if (cfg.aivat_in_rl || cfg.imag_deal_m > 0) {
            mal(rk.chance_cv4, t_sz * b * 4U);
            mal(rk.score_wt, t_sz * b);
            mal(rk.aivat_delta_ch, t_sz * b * 4U * static_cast<Sz>(kV72Vr2RidgeDim));
            mal(rk.aivat_w_lag, static_cast<Sz>(kV72Vr2RidgeDim));
            mal(rk.aivat_gram463, static_cast<Sz>(kV72Vr2GramDoubles));
            ck(cudaMallocHost(
                   &rk.h_aivat_gram_pin,
                   static_cast<Sz>(kV72Vr2GramDoubles) * sizeof(double)
               ),
               "ddp pin vr2 gram");
            ck(cudaMallocHost(&rk.h_aivat_w_pin, static_cast<Sz>(kV72Vr2RidgeDim) * sizeof(float)),
               "ddp pin vr2 w");
            ck(cudaEventCreateWithFlags(&rk.aivat_gram_ev, cudaEventDisableTiming), "ddp vr2 ev");
        }
        if (cfg.aivat_in_rl) {
            mal(rk.aivat_states, 4U * b);
            mahcu::aivat_rl_sync_reset_lanes_async(*rk.batch, rk.aivat_states, nullptr, rk.stream);
        }
        if (cfg.imag_deal_m > 0) {
            rk.imag_cap = compute_imag_cap_ddp(B, T);
            const Sz ic = static_cast<Sz>(rk.imag_cap);
            rk.imag_batch = std::make_unique<mahcu::CudaBatch>(
                tables_owner.view,
                ecfg,
                rk.imag_cap,
                mahcu::mix_u64(rk.base_seed ^ 0x1A6DEA1ULL),
                false
            );
            rk.imag_batch->reset_with_epoch_async(
                mahcu::mix_u64(rk.base_seed ^ 0x1A6DEA1ULL),
                rk.stream
            );
            mal(rk.kd_t, ic);
            mal(rk.kd_g, ic);
            mal(rk.kd_dealer, ic);
            mal(rk.kd_cnt, 1U);
            ck(cudaMallocHost(&rk.h_kd_cnt_pin, sizeof(U32)), "ddp pin kd_cnt");
            mal(rk.imag_tok71, ic * 39U * 64U);
            mal(rk.imag_desc_dense, ic * static_cast<Sz>(kMaxActV71) * 16U);
            mal(rk.imag_tok_pub, ic * static_cast<Sz>(kV72PublicWireFloats));
            mal(rk.imag_tok_priv, ic * static_cast<Sz>(kV72PrivWireFloats));
            if (is_v73) {
                mal(rk.imag_tok_ext, ic * static_cast<Sz>(kV72SeqLen * kV73TokExtCols));
            }
            mal(rk.imag_v_real, ic * 4U);
            mal(rk.imag_v_sum, ic * 4U);
        }
        const bool ddp_regret_on = cfg.regret_head && cfg.dist_q_rank4;
        if (ddp_regret_on) {
            const Sz tu_cap = static_cast<Sz>(T);
            mal(rk.regret_priv, tu_cap * cc);
            mal(rk.regret_grad_mb, rk.pack2_enabled ? (2U * cc) : cc);
            const float eb =
                cfg.regret_use_for_dr ? std::clamp(cfg.regret_dr_blend, 0.0F, 1.0F) : 0.0F;
            if (eb > 0.0F && eb < 0.999F) {
                mal(rk.dr_blend_buf, tu_cap * cc);
            }
            if (num_forks > 0) {
                mal(rk.fork_d_a, static_cast<Sz>(num_forks));
                mal(rk.fork_d_b, static_cast<Sz>(num_forks));
            }
        }
        if (num_forks > 0) {
            const Sz f = static_cast<Sz>(num_forks);
            const Sz f2 = 2U * f;
            mahcu::EngineConfig fork_ecfg = ecfg;
            fork_ecfg.crn_round_wall_key = true;
            fork_ecfg.per_seat_draw_queues = true;
            rk.fork_batch = std::make_unique<mahcu::CudaBatch>(
                tables_owner.view,
                fork_ecfg,
                static_cast<int>(f2),
                mahcu::mix_u64(rk.base_seed ^ 0xF02C72ULL),
                false
            );
            mal(rk.fork_keys_b, b);
            mal(rk.fork_src_lane, f);
            mal(rk.fork_src_t, f);
            mal(rk.fork_is_unif, f);
            mal(rk.fork_valid, f);
            mal(rk.fork_alt_idx, f);
            mal(rk.fork_root_seat, f);
            mal(rk.fork_done_2f, f2);
            mal(rk.fork_steps_2f, f2);
            mal(rk.fork_lc, f2);
            mal(rk.fork_cur_p, f2);
            mal(rk.fork_alt_qprob, f);
            mal(rk.fork_c_a, f);
            mal(rk.fork_c_b, f);
            mal(rk.fork_acc_r_2f, f2);
            mal(rk.fork_term_rk4_2f, f2 * 4U);
            mal(rk.fork_boot_rk4, f2 * 16U);
            mal(rk.fork_g_a, f);
            mal(rk.fork_g_b, f);
            mal(rk.fork_rk4_a, f * 4U);
            mal(rk.fork_rk4_b, f * 4U);
            mal(rk.q_pair_grad_mb, rk.pack2_enabled ? (2U * cc) : cc);
            mal(rk.fork_actions_2f, f2);
            mal(rk.fork_desc_c, f2 * 64U * 16U);
            if (is_v73) {
                mal(rk.fork_cand_feat_c, f2 * 64U * static_cast<Sz>(kV73CandFeatCols));
            }
            mal(rk.fork_offs, f2);
            mal(rk.fork_meta_pre, f2);
            mal(rk.fork_meta_post, f2);
        }
        if (!cfg.league_ckpts.empty()) {
            std::vector<std::uint8_t> slot_model;
            if (cfg.league_ckpts.size() == 1U && cfg.league_ckpts[0] == "__synthetic_league__") {
                for (int m = 0; m < 3; ++m) {
                    auto pm = std::make_unique<V72ModelParams>();
                    pm->allocate_and_init(acfg, cfg.seed + static_cast<U64>(500 + m * 17), false);
                    rk.league_models.push_back(std::move(pm));
                    slot_model.push_back(static_cast<std::uint8_t>(m));
                }
            } else {
                for (const auto& ckpt : cfg.league_ckpts) {
                    if (ckpt == "__self__") {
                        slot_model.push_back(255U);
                        continue;
                    }
                    if (rk.league_models.size() >= 4U) {
                        continue;
                    }
                    const int m = static_cast<int>(rk.league_models.size());
                    auto pm = std::make_unique<V72ModelParams>();
                    pm->allocate_and_init(acfg, cfg.seed + static_cast<U64>(500 + m * 17), false);
                    if (ckpt != "__synthetic__") {
                        pm->load_safetensors(ckpt, false);
                    }
                    rk.league_models.push_back(std::move(pm));
                    slot_model.push_back(static_cast<std::uint8_t>(m));
                }
            }
            if (!rk.league_models.empty()) {
                const std::vector<std::uint8_t> h_osm = v72_build_league_seat_table(
                    B,
                    static_cast<int>(rk.league_models.size()),
                    slot_model,
                    cfg.league_balanced_tables,
                    cfg.league_1v3_frac,
                    cfg.seed ^ (static_cast<U64>(r + 1) * static_cast<U64>(0x9E3779B97F4A7C15ULL)),
                    cfg.league_self_frac
                );
                rk.league_slice_start = std::clamp(v72_league_active_slice_start(h_osm, B), 0, B);
                rk.league_slice_len = B - rk.league_slice_start;
                rk.use_league_slice = (rk.league_slice_start > 0 && rk.league_slice_len >= 256);
                rk.opp_cap_cands = rk.use_league_slice
                    ? static_cast<U32>(std::min<std::uint64_t>(
                          static_cast<std::uint64_t>(cap_cands),
                          static_cast<std::uint64_t>(rk.league_slice_len) *
                              static_cast<std::uint64_t>(125U)
                      ))
                    : cap_cands;
                rk.ws_league = std::make_unique<V72ModelWorkspace>();
                rk.ws_league->allocate(
                    acfg,
                    rk.use_league_slice ? rk.league_slice_len : B,
                    static_cast<int>(rk.opp_cap_cands),
                    true
                );
                mal(rk.opp_seat_model, b * 4U);
                mal(rk.opp_actions_tmp, b);
                mal(rk.opp_ch_tmp, b);
                mal(rk.opp_lp_tmp, cc);
                mal(rk.beh_lp, t_sz * cc);
                mal(rk.hero_mask, t_sz * b);
                mal(rk.hero_cnt_t_dev, t_sz);
                ck(cudaMallocHost(&rk.h_hero_cnt_t, t_sz * sizeof(U32)), "ddp rl pin hero_cnt");
                ck(cudaEventCreateWithFlags(&rk.hero_cnt_ev, cudaEventDisableTiming),
                   "ddp hero_cnt_ev");
                if (rk.use_league_slice) {
                    const Sz occ = static_cast<Sz>(rk.opp_cap_cands);
                    const Sz sl = static_cast<Sz>(rk.league_slice_len);
                    mal(rk.opp_desc_c, occ * 16U);
                    if (is_v73) {
                        mal(rk.opp_cand_feat_c, occ * static_cast<Sz>(kV73CandFeatCols));
                    }
                    mal(rk.opp_offsets, sl);
                    mal(rk.d_tc_opp, 1U);
                    ck(cudaMallocHost(&rk.h_tc_opp_pin, sizeof(U32)), "ddp rl pin tc_opp");
                    ck(cudaEventCreateWithFlags(&rk.league_tc_ev, cudaEventDisableTiming),
                       "ddp league_tc_ev");
                }
                ck(cudaMemcpyAsync(
                       rk.opp_seat_model,
                       h_osm.data(),
                       h_osm.size(),
                       cudaMemcpyHostToDevice,
                       rk.stream
                   ),
                   "ddp h2d osm");
            }
        }
        ck(cudaMallocHost(&rk.h_tc, 2U * sizeof(U32)), "ddp rl pin tc2");
        ck(cudaMallocHost(&rk.h_m16, 56U * sizeof(float)), "ddp rl pin m56");
        ck(cudaMallocHost(&rk.h_u16, 20U * sizeof(U32)), "ddp rl pin u20");
        ck(cudaMallocHost(&rk.h_diag_f64, 34U * sizeof(double)), "ddp rl pin f64");
        if (rk.use_gh200) {
            ck(cudaEventCreateWithFlags(&rk.gh_tc_ev, cudaEventDisableTiming), "ddp gh tc_ev");
            ck(cudaEventCreateWithFlags(&rk.gh_fork_ev, cudaEventDisableTiming), "ddp gh fk_ev");
            ck(cudaEventCreateWithFlags(&rk.gh_tv_ev, cudaEventDisableTiming), "ddp gh tv_ev");
            ck(cudaEventCreateWithFlags(&rk.gh_ep0_ev, cudaEventDisableTiming), "ddp gh ep0_ev");
            ck(cudaEventCreateWithFlags(&rk.gh_kd_cnt_ev, cudaEventDisableTiming),
               "ddp gh kd_cnt_ev");
            ck(cudaMallocHost(&rk.gh_ep0_pin, 6U * sizeof(float)), "ddp gh ep0_pin");
            ck(cudaMallocHost(&rk.gh_tv_pin, 4U * sizeof(U32)), "ddp gh tv_pin");
            ck(cudaMallocHost(&rk.gh_tv_loss_pin, 7U * sizeof(float)), "ddp gh tvl_pin");
            if (num_forks > 0) {
                ck(cudaMallocHost(&rk.gh_fork_u8_pin, static_cast<Sz>(num_forks) * 2U),
                   "ddp gh fku8");
                ck(cudaMallocHost(
                       &rk.gh_fork_f32_pin,
                       static_cast<Sz>(num_forks) * 6U * sizeof(float)
                   ),
                   "ddp gh fkf32");
            }
        }
    });

    // Reduce hardware/packing capabilities across ALL ranks so every rank executes identical
    // packed-batch and replay microbatch counts (fixes V72-13 ranks[0]-only pack2 check).
    bool all_gh200 = true;
    bool all_pack2 = true;
    for (int r = 0; r < W; ++r) {
        all_gh200 = all_gh200 && ranks[static_cast<Sz>(r)]->use_gh200;
        all_pack2 = all_pack2 && ranks[static_cast<Sz>(r)]->pack2_enabled;
    }
    for (int r = 0; r < W; ++r) {
        ranks[static_cast<Sz>(r)]->pack2_enabled = all_pack2;
    }
    // V72-DEF-7 masked-slot NaN safety contract: skipping cudaMemsetAsync on qt_mb,
    // qrk4_t_mb, and qrk4_opp_t_mb is ONLY valid for dist_q_rank4 (w_q_rank4 != nullptr),
    // where v72_dist_q_rank4_loss_bwd_kernel and v72_dist_q_rank4_opp_ce_bwd_kernel branch on
    // mask > 0.0F BEFORE reading target memory so stale/NaN/Inf values in masked slots never
    // taint losses or gradients. Never enable for non-distributional v72_cand_mse_loss_bwd_kernel.
    const bool gh200_skip_q_tgt_memset =
        (all_gh200 && cfg.dist_q_rank4 && qcfg.enable_dist_q_rank4 &&
         ranks[0]->privq.bf16.w_q_rank4 != nullptr);

    const Sz a_numel = ranks[0]->actor.total_numel;
    const Sz q_numel = ranks[0]->privq.total_numel;
    std::vector<void*> a_wbufs(static_cast<Sz>(W)), q_wbufs(static_cast<Sz>(W));
    std::vector<void*> a_emabufs(static_cast<Sz>(W)), q_emabufs(static_cast<Sz>(W));
    std::vector<float*> a_gbufs(static_cast<Sz>(W)), q_gbufs(static_cast<Sz>(W));
    std::vector<cudaStream_t> streams(static_cast<Sz>(W));
    for (int r = 0; r < W; ++r) {
        a_wbufs[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->actor.master_f32;
        q_wbufs[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->privq.master_f32;
        a_emabufs[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->actor.ema_f32;
        q_emabufs[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->privq.ema_f32;
        a_gbufs[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->actor.grad_f32;
        q_gbufs[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->privq.grad_f32;
        streams[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->stream;
    }

    ddp.broadcast_bytes(a_wbufs, a_numel * sizeof(float), 0, streams);
    ddp.broadcast_bytes(q_wbufs, q_numel * sizeof(float), 0, streams);
    const bool has_actor_ema_ckpt = !cfg.init_actor_ema_ckpt.empty();
    const bool has_privq_ema_ckpt = !cfg.init_privq_ema_ckpt.empty();
    if (has_actor_ema_ckpt) {
        ddp.broadcast_bytes(a_emabufs, a_numel * sizeof(float), 0, streams);
    }
    if (has_privq_ema_ckpt) {
        ddp.broadcast_bytes(q_emabufs, q_numel * sizeof(float), 0, streams);
    }
    run_ranks(devs, test_same_gpu, [&](int r) {
        auto& rk = *ranks[static_cast<Sz>(r)];
        if (acfg.enable_s3_equiv) {
            v72_project_s3_equiv(rk.actor, rk.stream);
        }
        if (qcfg.enable_s3_equiv) {
            v72_project_s3_equiv(rk.privq, rk.stream);
        }
        if constexpr (requires { rk.actor.refresh_hyperball_radii(rk.stream); }) {
            rk.actor.refresh_hyperball_radii(rk.stream);
            rk.privq.refresh_hyperball_radii(rk.stream);
        }
        rk.actor.sync_bf16_from_f32(rk.stream);
        rk.privq.sync_bf16_from_f32(rk.stream);
        if (cfg.actor_l2_init_wd > 0.0F) {
            rk.actor.snapshot_init_f32(rk.stream);
        }
        if (cfg.critic_l2_init_wd > 0.0F) {
            rk.privq.snapshot_init_f32(rk.stream);
        }
        if (use_actor_gpa && rk.actor_gpa_z_f32 != nullptr) {
            ck(cudaMemcpyAsync(
                   rk.actor_gpa_z_f32,
                   rk.actor.master_f32,
                   a_numel * sizeof(float),
                   cudaMemcpyDeviceToDevice,
                   rk.stream
               ),
               "ddp init a_gpa_z");
        }
        if (!has_actor_ema_ckpt) {
            ck(cudaMemcpyAsync(
                   rk.actor.ema_f32,
                   rk.actor.master_f32,
                   a_numel * 4U,
                   cudaMemcpyDeviceToDevice,
                   rk.stream
               ),
               "a ema");
        }
        if (r == 0 && cfg.eval_ema_beta > 0.0F) {
            ck(cudaMalloc(&rk.eval_ema_f32, a_numel * sizeof(float)), "ddp eval_ema malloc");
            ck(cudaMemcpyAsync(
                   rk.eval_ema_f32,
                   has_actor_ema_ckpt ? rk.actor.ema_f32 : rk.actor.master_f32,
                   a_numel * sizeof(float),
                   cudaMemcpyDeviceToDevice,
                   rk.stream
               ),
               "ddp eval_ema init");
            if (!cfg.init_actor_eval_ema_ckpt.empty()) {
                ck(cudaStreamSynchronize(rk.stream), "ddp sync before init actor eval ema");
                EvalEmaSaveGuardDdp eval_ema_load_guard(rk.actor, rk.eval_ema_f32);
                rk.actor.load_safetensors(cfg.init_actor_eval_ema_ckpt, true);
            }
        }
        if (r == 0 && cfg.enable_edm2_ema) {
            ck(cudaMalloc(&rk.actor_edm2_0_f32, a_numel * sizeof(float)), "ddp edm2_0 malloc");
            ck(cudaMalloc(&rk.actor_edm2_1_f32, a_numel * sizeof(float)), "ddp edm2_1 malloc");
            const float* edm2_src = has_actor_ema_ckpt ? rk.actor.ema_f32 : rk.actor.master_f32;
            ck(cudaMemcpyAsync(
                   rk.actor_edm2_0_f32,
                   edm2_src,
                   a_numel * sizeof(float),
                   cudaMemcpyDeviceToDevice,
                   rk.stream
               ),
               "ddp edm2_0 init");
            ck(cudaMemcpyAsync(
                   rk.actor_edm2_1_f32,
                   edm2_src,
                   a_numel * sizeof(float),
                   cudaMemcpyDeviceToDevice,
                   rk.stream
               ),
               "ddp edm2_1 init");
            if (!cfg.init_actor_edm2_0_ckpt.empty()) {
                ck(cudaStreamSynchronize(rk.stream), "ddp sync before init edm2_0");
                EvalEmaSaveGuardDdp guard0(rk.actor, rk.actor_edm2_0_f32);
                rk.actor.load_safetensors(cfg.init_actor_edm2_0_ckpt, true);
            }
            if (!cfg.init_actor_edm2_1_ckpt.empty()) {
                ck(cudaStreamSynchronize(rk.stream), "ddp sync before init edm2_1");
                EvalEmaSaveGuardDdp guard1(rk.actor, rk.actor_edm2_1_f32);
                rk.actor.load_safetensors(cfg.init_actor_edm2_1_ckpt, true);
            }
        }
        if (need_actor_bc) {
            ck(cudaMemcpyAsync(
                   rk.actor_bc.master_f32,
                   rk.actor.master_f32,
                   a_numel * 4U,
                   cudaMemcpyDeviceToDevice,
                   rk.stream
               ),
               "a bc");
            rk.actor_bc.sync_bf16_from_f32(rk.stream);
        }
        ck(cudaMemcpyAsync(
               rk.actor_ema.master_f32,
               rk.actor.ema_f32,
               a_numel * 4U,
               cudaMemcpyDeviceToDevice,
               rk.stream
           ),
           "a ec");
        rk.actor_ema.sync_bf16_from_f32(rk.stream);
        if (!has_privq_ema_ckpt) {
            ck(cudaMemcpyAsync(
                   rk.privq.ema_f32,
                   rk.privq.master_f32,
                   q_numel * 4U,
                   cudaMemcpyDeviceToDevice,
                   rk.stream
               ),
               "q ema");
        }
        ck(cudaMemcpyAsync(
               rk.privq_ema.master_f32,
               rk.privq.ema_f32,
               q_numel * 4U,
               cudaMemcpyDeviceToDevice,
               rk.stream
           ),
           "q ec");
        rk.privq_ema.sync_bf16_from_f32(rk.stream);
        ck(cudaStreamSynchronize(rk.stream), "ddp rl init sync");
    });
    if (cfg.critic_l2_init_wd > 0.0F) {
        if (!cfg.init_privq_init_ckpt.empty()) {
            ck(cudaSetDevice(ranks[0]->dev), "ddp privq init load dev");
            ranks[0]->privq.load_init_safetensors(cfg.init_privq_init_ckpt);
            std::vector<void*> q_init_bufs(static_cast<Sz>(W), nullptr);
            for (int r = 0; r < W; ++r) {
                q_init_bufs[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->privq.init_f32;
            }
            ddp.broadcast_bytes(q_init_bufs, q_numel * sizeof(float), 0, streams);
            run_ranks(devs, test_same_gpu, [&](int r) {
                ck(cudaStreamSynchronize(ranks[static_cast<Sz>(r)]->stream),
                   "ddp privq init bcast sync");
            });
        } else if (start_gen == 1) {
            ck(cudaSetDevice(ranks[0]->dev), "ddp privq init save dev");
            V72CkptMetaInfo minfo{};
            minfo.arch = resolve_ddp_critic_arch_name(cfg);
            minfo.utility_mode = v72_utility_mode_name(cfg.utility_mode);
            minfo.gen = 0;
            minfo.total_decisions = 0ULL;
            minfo.wire_cols = qcfg.wire_width;
            minfo.wire_version = qcfg.wire_version;
            minfo.max_events = qcfg.effective_max_events();
            minfo.is_ema = false;
            minfo.privq_factorization_a = cfg.privq_factorization_a;
            minfo.enable_event_gru = qcfg.enable_event_gru;
            minfo.enable_s3_equiv = qcfg.enable_s3_equiv;
            minfo.directed_graph_bias = qcfg.directed_graph_bias;
            minfo.enable_cand_direct = qcfg.enable_cand_direct;
            minfo.ema_kind = "privq_init";
            const auto meta_qi = build_v72_ckpt_metadata(minfo);
            ranks[0]->privq.save_init_safetensors(
                cfg.out_dir + "/privq.init.safetensors",
                &meta_qi
            );
        }
    }
    if (cfg.actor_l2_init_wd > 0.0F) {
        if (!cfg.init_actor_init_ckpt.empty()) {
            ck(cudaSetDevice(ranks[0]->dev), "ddp actor init load dev");
            ranks[0]->actor.load_init_safetensors(cfg.init_actor_init_ckpt);
            std::vector<void*> a_init_bufs(static_cast<Sz>(W), nullptr);
            for (int r = 0; r < W; ++r) {
                a_init_bufs[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->actor.init_f32;
            }
            ddp.broadcast_bytes(a_init_bufs, a_numel * sizeof(float), 0, streams);
            run_ranks(devs, test_same_gpu, [&](int r) {
                ck(cudaStreamSynchronize(ranks[static_cast<Sz>(r)]->stream),
                   "ddp actor init bcast sync");
            });
        } else if (start_gen == 1) {
            ck(cudaSetDevice(ranks[0]->dev), "ddp actor init save dev");
            V72CkptMetaInfo minfo{};
            minfo.arch = cfg.arch;
            minfo.utility_mode = v72_utility_mode_name(cfg.utility_mode);
            minfo.gen = 0;
            minfo.total_decisions = 0ULL;
            minfo.wire_cols = acfg.wire_width;
            minfo.wire_version = acfg.wire_version;
            minfo.max_events = acfg.effective_max_events();
            minfo.is_ema = false;
            minfo.privq_factorization_a = cfg.privq_factorization_a;
            minfo.enable_event_gru = acfg.enable_event_gru;
            minfo.enable_s3_equiv = acfg.enable_s3_equiv;
            minfo.directed_graph_bias = acfg.directed_graph_bias;
            minfo.enable_cand_direct = acfg.enable_cand_direct;
            minfo.ema_kind = "actor_init";
            const auto meta_ai = build_v72_ckpt_metadata(minfo);
            ranks[0]->actor.save_init_safetensors(
                cfg.out_dir + "/actor.init.safetensors",
                &meta_ai
            );
        }
    }

    auto step_adam = [&cfg](
                         V72ModelParams& mdl,
                         float* m,
                         float* v,
                         float* gn,
                         U32* nf,
                         const std::uint8_t* wd_mask,
                         const float* anc,
                         float lr,
                         float wd,
                         float clip,
                         int st,
                         cudaStream_t s,
                         bool skip_simbav2_proj = false
                     ) {
        hydra3::kernels::v8::launch_v8_component_gradnorm3(
            mdl.grad_f32,
            0U,
            mdl.muon_numel,
            mdl.total_numel,
            mdl.total_numel,
            gn,
            nf,
            s
        );
        v72_accum_opt_gen_stats(gn, nf, s);
        RlAdamWAnchorConfig ac{};
        ac.numel = mdl.total_numel;
        ac.lr = lr;
        ac.beta2 = cfg.adam_beta2;
        ac.anchor_wd = wd;
        ac.max_grad_norm = clip;
        ac.bc1_inv = 1.0F / (1.0F - std::pow(0.9F, static_cast<float>(std::max(1, st))));
        ac.bc2_inv = 1.0F / (1.0F - std::pow(ac.beta2, static_cast<float>(std::max(1, st))));
        ac.cautious_mask = cfg.cautious_adamw;
        ac.cautious_wd = cfg.cautious_wd;
        launch_v72_rl_cautious_adamw_anchor(
            ac,
            {mdl.master_f32, mdl.weight_bf16, anc, m, v, mdl.grad_f32, gn, nf, wd_mask},
            s
        );
        if (!skip_simbav2_proj) {
            const int width = mdl.cfg.width;
            hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
                width,
                width,
                mdl.f32.w_sb1,
                mdl.bf16.w_sb1,
                1.0e-6F,
                s,
                nf
            );
            hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
                width,
                width,
                mdl.f32.w_sb2,
                mdl.bf16.w_sb2,
                1.0e-6F,
                s,
                nf
            );
        }
    };

    const float eff_gamma = (cfg.gamma > 0.0F) ? cfg.gamma : (cfg.dist_q_rank4 ? 1.0F : 0.995F);
    std::ofstream logf(cfg.out_dir + "/metrics.jsonl", std::ios::app);
    std::printf(
        "[ppo-v72-ddp] backend=%s gpus=%d arch=%s actor_params=%zu privq_params=%zu games/gpu=%d "
        "horizon=%d gens=%d scratch=%d bc_alloc=%d util=%s distq=%d gamma=%.4f lam=%.3f "
        "drcv=%d kl_old=%.3f kl_unif=%.4f clip=[%.2f,%.2f] muon=%d accum=%d replay=%d/%d "
        "shape=%.2f forks=%d league=%zu aivat_rl=%d imag_m=%d\n",
        ddp.backend_name(),
        W,
        cfg.arch.c_str(),
        a_numel,
        q_numel,
        B,
        T,
        cfg.gens,
        is_scratch ? 1 : 0,
        need_actor_bc ? 1 : 0,
        v72_utility_mode_name(cfg.utility_mode),
        cfg.dist_q_rank4 ? 1 : 0,
        eff_gamma,
        cfg.gae_lambda,
        cfg.dr_control_variate ? 1 : 0,
        cfg.kl_old_beta,
        cfg.kl_unif_beta,
        cfg.clip_lo,
        cfg.clip_hi,
        cfg.use_muon ? 1 : 0,
        r_accum,
        cfg.critic_replay_gens,
        cfg.critic_replay_passes,
        cfg.score_shaping_weight,
        num_forks,
        ranks[0]->league_models.size(),
        cfg.aivat_in_rl ? 1 : 0,
        cfg.imag_deal_m
    );

    const bool has_league = !ranks[0]->league_models.empty();
    V72RlSummary summary{};
    summary.league_models_loaded = static_cast<int>(ranks[0]->league_models.size());
    summary.multi_lambda_active = cfg.multi_lambda;
    summary.bc_anchor_allocated = need_actor_bc;
    summary.last_eff_kl_bc = cfg.kl_bc_beta;
    auto t_start = std::chrono::steady_clock::now();
    const int base_mb_t = std::max(1, std::min(T, cfg.minibatch_steps));
    const int total_rl_gens = std::max(1, cfg.gens - cfg.critic_warmup_gens);
    const float inv_w = 1.0F / static_cast<float>(W);
    int a_step = 0, q_step = 0;
    U64 base_decisions = 0ULL;
    U64 session_decisions = 0ULL;
    auto make_rank0_opt_ptrs = [&]() -> DdpOptPtrs {
        auto& r0 = *ranks[0];
        return {
            r0.am,
            r0.av,
            r0.qm,
            r0.qv,
            &r0.opt_a_muon,
            &r0.opt_q_muon,
            use_actor_gpa ? r0.actor_gpa_z_f32 : nullptr
        };
    };
    if (!cfg.resume_opt_state_path.empty()) {
        ck(cudaSetDevice(ranks[0]->dev), "ddp opt load dev");
        const DdpOptStateHeader loaded_opt = load_v72_ddp_opt_state(
            cfg.resume_opt_state_path,
            cfg.use_muon,
            start_gen,
            ranks[0]->actor,
            ranks[0]->privq,
            make_rank0_opt_ptrs()
        );
        auto bcast_opt_field = [&](auto getter, Sz numel) {
            if (numel == 0U) {
                return;
            }
            std::vector<void*> bufs(static_cast<Sz>(W), nullptr);
            for (int r = 0; r < W; ++r) {
                bufs[static_cast<Sz>(r)] = getter(*ranks[static_cast<Sz>(r)]);
            }
            ddp.broadcast_bytes(bufs, numel * sizeof(float), 0, streams);
        };
        if (cfg.use_muon) {
            bcast_opt_field(
                [](RlRank& rk) {
                    return rk.opt_a_muon.muon_m_f32;
                },
                ranks[0]->actor.muon_numel
            );
            bcast_opt_field(
                [](RlRank& rk) {
                    return rk.opt_a_muon.adam_m_f32;
                },
                ranks[0]->actor.adamw_numel
            );
            bcast_opt_field(
                [](RlRank& rk) {
                    return rk.opt_a_muon.adam_v_f32;
                },
                ranks[0]->actor.adamw_numel
            );
            bcast_opt_field(
                [](RlRank& rk) {
                    return rk.opt_q_muon.muon_m_f32;
                },
                ranks[0]->privq.muon_numel
            );
            bcast_opt_field(
                [](RlRank& rk) {
                    return rk.opt_q_muon.adam_m_f32;
                },
                ranks[0]->privq.adamw_numel
            );
            bcast_opt_field(
                [](RlRank& rk) {
                    return rk.opt_q_muon.adam_v_f32;
                },
                ranks[0]->privq.adamw_numel
            );
        } else {
            bcast_opt_field(
                [](RlRank& rk) {
                    return rk.am;
                },
                a_numel
            );
            bcast_opt_field(
                [](RlRank& rk) {
                    return rk.av;
                },
                a_numel
            );
            bcast_opt_field(
                [](RlRank& rk) {
                    return rk.qm;
                },
                q_numel
            );
            bcast_opt_field(
                [](RlRank& rk) {
                    return rk.qv;
                },
                q_numel
            );
        }
        if (use_actor_gpa) {
            bcast_opt_field(
                [](RlRank& rk) {
                    return rk.actor_gpa_z_f32;
                },
                a_numel
            );
        }
        run_ranks(devs, test_same_gpu, [&](int r) {
            ck(cudaStreamSynchronize(ranks[static_cast<Sz>(r)]->stream), "ddp opt bcast sync");
        });
        a_step = static_cast<int>(loaded_opt.actor_opt_step);
        q_step = static_cast<int>(loaded_opt.privq_opt_step);
        base_decisions = loaded_opt.total_decisions;
        summary.total_decisions = base_decisions;
        std::printf(
            "[ppo-v72-ddp resume] loaded opt_state=%s gen=%lld total_decisions=%llu "
            "actor_step=%d privq_step=%d muon=%u\n",
            cfg.resume_opt_state_path.c_str(),
            static_cast<long long>(loaded_opt.gen),
            static_cast<unsigned long long>(loaded_opt.total_decisions),
            a_step,
            q_step,
            loaded_opt.use_muon
        );
        std::fflush(stdout);
    }
    const std::string resolved_critic_arch = resolve_ddp_critic_arch_name(cfg);
    int edm2_step = std::max(0, cfg.edm2_start_step);
    auto make_ddp_ckpt_meta = [&](bool is_privq,
                                  bool is_ema_ckpt,
                                  const std::string& ema_kind,
                                  float edm2_sigma_rel,
                                  int save_gen) {
        const V72ModelConfig& mcfg = is_privq ? ranks[0]->privq.cfg : ranks[0]->actor.cfg;
        V72CkptMetaInfo minfo{};
        minfo.arch = is_privq ? resolved_critic_arch : cfg.arch;
        minfo.utility_mode = v72_utility_mode_name(cfg.utility_mode);
        minfo.gen = save_gen;
        minfo.total_decisions = summary.total_decisions;
        minfo.wire_cols = mcfg.wire_width;
        minfo.wire_version = mcfg.wire_version;
        minfo.max_events = mcfg.effective_max_events();
        minfo.is_ema = is_ema_ckpt;
        minfo.privq_factorization_a = cfg.privq_factorization_a;
        minfo.enable_event_gru = mcfg.enable_event_gru;
        minfo.enable_s3_equiv = mcfg.enable_s3_equiv;
        minfo.directed_graph_bias = mcfg.directed_graph_bias;
        minfo.enable_cand_direct = mcfg.enable_cand_direct;
        minfo.ema_kind = ema_kind;
        minfo.edm2_sigma_rel = edm2_sigma_rel;
        minfo.edm2_step = (edm2_sigma_rel > 0.0F) ? edm2_step : 0;
        return build_v72_ckpt_metadata(minfo);
    };
    int last_saved_gen = -1;
    int last_edm2_snap_gen = -1;
    auto save_ddp_edm2_step_snaps = [&](int save_gen) {
        if (!cfg.enable_edm2_ema || cfg.edm2_snap_every <= 0 || save_gen <= 0 ||
            save_gen == last_edm2_snap_gen || ranks[0]->actor_edm2_0_f32 == nullptr ||
            ranks[0]->actor_edm2_1_f32 == nullptr) {
            return;
        }
        ck(cudaSetDevice(ranks[0]->dev), "ddp edm2 snap dev");
        ck(cudaStreamSynchronize(ranks[0]->stream), "ddp edm2 snap sync");
        char gen_tag[32];
        std::snprintf(gen_tag, sizeof(gen_tag), "gen%05d", save_gen);
        const auto meta_edm0 =
            make_ddp_ckpt_meta(false, true, edm2_key0, cfg.edm2_sigma0, save_gen);
        const auto meta_edm1 =
            make_ddp_ckpt_meta(false, true, edm2_key1, cfg.edm2_sigma1, save_gen);
        {
            EvalEmaSaveGuardDdp ema_guard(ranks[0]->actor, ranks[0]->actor_edm2_0_f32);
            ranks[0]->actor.save_safetensors(
                cfg.out_dir + "/actor." + edm2_key0 + "." + gen_tag + ".safetensors",
                true,
                &meta_edm0
            );
        }
        {
            EvalEmaSaveGuardDdp ema_guard(ranks[0]->actor, ranks[0]->actor_edm2_1_f32);
            ranks[0]->actor.save_safetensors(
                cfg.out_dir + "/actor." + edm2_key1 + "." + gen_tag + ".safetensors",
                true,
                &meta_edm1
            );
        }
        prune_ddp_edm2_step_snaps(cfg.out_dir, edm2_key0, cfg.edm2_max_snaps);
        prune_ddp_edm2_step_snaps(cfg.out_dir, edm2_key1, cfg.edm2_max_snaps);
        last_edm2_snap_gen = save_gen;
    };
    auto save_ddp_rl_checkpoints = [&](int save_gen) {
        ck(cudaSetDevice(ranks[0]->dev), "ddp rl save dev");
        ck(cudaStreamSynchronize(ranks[0]->stream), "ddp rl save sync");
        const auto meta_act_lat = make_ddp_ckpt_meta(false, false, "latest", 0.0F, save_gen);
        const auto meta_act_ema = make_ddp_ckpt_meta(false, true, "ema", 0.0F, save_gen);
        const auto meta_act_eval_ema = make_ddp_ckpt_meta(false, true, "eval_ema", 0.0F, save_gen);
        const auto meta_prq_lat = make_ddp_ckpt_meta(true, false, "privq_latest", 0.0F, save_gen);
        const auto meta_prq_ema = make_ddp_ckpt_meta(true, true, "privq_ema", 0.0F, save_gen);
        ranks[0]->actor.save_safetensors(
            cfg.out_dir + "/actor.latest.safetensors",
            false,
            &meta_act_lat
        );
        ranks[0]
            ->actor.save_safetensors(cfg.out_dir + "/actor.ema.safetensors", true, &meta_act_ema);
        if (ranks[0]->eval_ema_f32 != nullptr) {
            EvalEmaSaveGuardDdp ema_guard(ranks[0]->actor, ranks[0]->eval_ema_f32);
            ranks[0]->actor.save_safetensors(
                cfg.out_dir + "/actor.eval_ema.safetensors",
                true,
                &meta_act_eval_ema
            );
        }
        if (cfg.enable_edm2_ema && ranks[0]->actor_edm2_0_f32 != nullptr &&
            ranks[0]->actor_edm2_1_f32 != nullptr) {
            const auto meta_edm0 =
                make_ddp_ckpt_meta(false, true, edm2_key0, cfg.edm2_sigma0, save_gen);
            const auto meta_edm1 =
                make_ddp_ckpt_meta(false, true, edm2_key1, cfg.edm2_sigma1, save_gen);
            {
                EvalEmaSaveGuardDdp ema_guard(ranks[0]->actor, ranks[0]->actor_edm2_0_f32);
                ranks[0]->actor.save_safetensors(
                    cfg.out_dir + "/actor." + edm2_key0 + ".safetensors",
                    true,
                    &meta_edm0
                );
            }
            {
                EvalEmaSaveGuardDdp ema_guard(ranks[0]->actor, ranks[0]->actor_edm2_1_f32);
                ranks[0]->actor.save_safetensors(
                    cfg.out_dir + "/actor." + edm2_key1 + ".safetensors",
                    true,
                    &meta_edm1
                );
            }
            if (cfg.edm2_snap_every > 0 &&
                ((save_gen % cfg.edm2_snap_every) == 0 || save_gen == cfg.gens)) {
                save_ddp_edm2_step_snaps(save_gen);
            }
        }
        if (use_actor_gpa && ranks[0]->actor_gpa_z_f32 != nullptr &&
            ranks[0]->actor_gpa_tmp_f32 != nullptr) {
            v72_recover_gpa_primal_x(
                ranks[0]->actor,
                ranks[0]->actor.master_f32,
                ranks[0]->actor_gpa_z_f32,
                ranks[0]->actor_gpa_tmp_f32,
                cfg.actor_gpa_mu_y,
                0.0F,
                ranks[0]->stream
            );
            ck(cudaStreamSynchronize(ranks[0]->stream), "ddp gpa_x save sync");
            const auto meta_gpa_x = make_ddp_ckpt_meta(false, true, "gpa_x", 0.0F, save_gen);
            EvalEmaSaveGuardDdp gpa_guard(ranks[0]->actor, ranks[0]->actor_gpa_tmp_f32);
            ranks[0]->actor.save_safetensors(
                cfg.out_dir + "/actor.gpa_x.safetensors",
                true,
                &meta_gpa_x
            );
        }
        ranks[0]->privq.save_safetensors(
            cfg.out_dir + "/privq.latest.safetensors",
            false,
            &meta_prq_lat
        );
        ranks[0]
            ->privq.save_safetensors(cfg.out_dir + "/privq.ema.safetensors", true, &meta_prq_ema);
        save_v72_ddp_opt_state(
            cfg.out_dir + "/opt_state.bin",
            cfg.use_muon,
            save_gen,
            summary.total_decisions,
            a_step,
            q_step,
            ranks[0]->actor,
            ranks[0]->privq,
            make_rank0_opt_ptrs()
        );
        write_v72_ddp_checkpoint_meta_atomic(
            cfg.out_dir + "/checkpoint_meta.json",
            save_gen,
            summary.total_decisions,
            a_step,
            q_step,
            cfg.use_muon,
            is_scratch,
            edm2_step
        );
        last_saved_gen = save_gen;
    };
    U64 hc_total = 0ULL, ky_total = 0ULL;
    float bc_transfer_frac = (start_gen > 1 && cfg.kl_bc_decay_gens > 0 && !cfg.bc_transfer_to_ema)
        ? (std::clamp(cfg.bc_transfer_max, 0.0F, 1.0F) *
           std::min(
               1.0F,
               static_cast<float>(std::max(0, start_gen - 1 - cfg.critic_warmup_gens)) /
                   static_cast<float>(cfg.kl_bc_decay_gens)
           ))
        : 0.0F;
    float live_alpha_q = 0.0F;
    const bool regret_active = cfg.regret_head && cfg.dist_q_rank4;
    const float eff_regret_dr_blend = (regret_active && cfg.regret_use_for_dr)
        ? std::clamp(cfg.regret_dr_blend, 0.0F, 1.0F)
        : 0.0F;
    float ema_fork_slope = 0.0F;
    float ema_fork_sign = 0.5F;
    float ema_strat_fork_sign = 0.5F;
    bool has_fork_stats = false;
    bool has_fork_slope = false;
    bool has_strat_fork_stats = false;
    float ema_regret_slope = 0.0F;
    float ema_regret_sign = 0.5F;
    float ema_regret_strat_sign = 0.5F;
    bool has_regret_stats = false;
    bool has_regret_slope = false;
    bool has_regret_strat_stats = false;
    float gen_regret_pair_mse = 0.0F;
    detail::V72PooledRegretCalib regret_pool;
    detail::V72PooledCalibStats gen_regret_pool{};
    U32 gen_tv_verified = 0U;
    int gen_tv_ring_fill = 0;
    int gen_tv_calib_fill = 0;
    U32 gen_tv_overflow = 0U;
    float gen_tv_q_loss_total = 0.0F;
    float gen_tv_q_mse = 0.0F;
    float gen_tv_q_act_rk4_ce = 0.0F;
    float gen_tv_rk4_ce = 0.0F;
    std::int64_t tv_opt_steps_total = 0;
    detail::V72TvUniformEval gen_tv_unif{};
    std::vector<float> win_gen_ms, win_agn, win_cgn, win_clip;
    float cstar_cat[4] = {1.0F, 1.0F, 1.0F, 1.0F};
    double ema_cstar_num[4] = {0.0, 0.0, 0.0, 0.0};
    double ema_cstar_den[4] = {0.0, 0.0, 0.0, 0.0};
    bool has_cstar_ema[4] = {false, false, false, false};
    float cstar_opp = 0.0F;
    double ema_cstar_opp_num = 0.0;
    double ema_cstar_opp_den = 0.0;
    bool has_cstar_opp_ema = false;
    const bool vr2_active = cfg.aivat_in_rl || (cfg.imag_deal_m > 0);
    const float init_w_ch20 = (cfg.imag_deal_m > 0)
        ? (static_cast<float>(cfg.imag_deal_m) / static_cast<float>(cfg.imag_deal_m + 1))
        : 0.0F;
    if (vr2_active) {
        run_ranks(devs, test_same_gpu, [&](int r) {
            auto& rk = *ranks[static_cast<Sz>(r)];
            for (int c = 0; c < kV72Vr2RidgeDim; ++c) {
                rk.h_aivat_w_pin[c] = (c == kV72AivatChannels) ? init_w_ch20 : 0.0F;
            }
            ck(cudaMemcpyAsync(
                   rk.aivat_w_lag,
                   rk.h_aivat_w_pin,
                   static_cast<Sz>(kV72Vr2RidgeDim) * sizeof(float),
                   cudaMemcpyHostToDevice,
                   rk.stream
               ),
               "ddp init vr2 w");
        });
    }
    double ema_aivat_gram[kV72Vr2GramDoubles]{};
    bool has_aivat_gram = false;
    float last_aivat_w_l2 = 0.0F;
    int gen_imag_deal_n = 0;

    const int critic_lr_warmup = (cfg.critic_warmup_gens > 0)
        ? std::min(cfg.critic_warmup_gens, std::max(1, cfg.lr_warmup_gens))
        : cfg.lr_warmup_gens;
    bool gpa_warmup_synced = false;

    for (int gen = start_gen; gen <= cfg.gens; ++gen) {
        const auto t_gen0 = std::chrono::steady_clock::now();
        // Reset per-gen max grad norm every gen; keep nonfinite accumulators running until
        // want_log reads and resets them (fixes V72-10 undercounting when log_every > 1).
        run_ranks(devs, test_same_gpu, [&](int r) {
            auto& rk = *ranks[static_cast<Sz>(r)];
            float* agn_p = cfg.use_muon ? rk.opt_a_muon.grad_norm_sq_dev : rk.agn;
            float* qgn_p = cfg.use_muon ? rk.opt_q_muon.grad_norm_sq_dev : rk.qgn;
            if (agn_p != nullptr) {
                ck(cudaMemsetAsync(agn_p + 4, 0, 4U * sizeof(float), rk.stream), "ddp rst agn");
            }
            if (qgn_p != nullptr) {
                ck(cudaMemsetAsync(qgn_p + 4, 0, 4U * sizeof(float), rk.stream), "ddp rst qgn");
            }
            if (gen == start_gen) {
                U32* anf_p = cfg.use_muon ? rk.opt_a_muon.nonfinite_dev : rk.anf;
                U32* qnf_p = cfg.use_muon ? rk.opt_q_muon.nonfinite_dev : rk.qnf;
                if (anf_p != nullptr) {
                    ck(cudaMemsetAsync(anf_p + 1, 0, sizeof(U32), rk.stream), "ddp rst anf");
                }
                if (qnf_p != nullptr) {
                    ck(cudaMemsetAsync(qnf_p + 1, 0, sizeof(U32), rk.stream), "ddp rst qnf");
                }
            }
        });
        const bool critic_only = (gen <= cfg.critic_warmup_gens);
        const int rl_gen = std::max(1, gen - cfg.critic_warmup_gens);
        const float cur_actor_lr = cosine_lr_ddp(
            cfg.actor_lr,
            cfg.lr_min_ratio,
            rl_gen,
            cfg.lr_warmup_gens,
            total_rl_gens,
            cfg.wsd_stable_frac
        );
        const float actor_lr_ratio = (cfg.actor_lr > 0.0F) ? (cur_actor_lr / cfg.actor_lr) : 1.0F;
        const float cur_critic_lr = [&]() {
            if (critic_only && cfg.critic_warmup_lr > 0.0F) {
                return cfg.critic_warmup_lr;
            }
            const float base_sched = cosine_lr_ddp(
                cfg.critic_lr,
                cfg.lr_min_ratio,
                gen,
                critic_lr_warmup,
                cfg.gens,
                cfg.wsd_stable_frac
            );
            if (cfg.critic_lr_exp > 0.0F && std::fabs(cfg.critic_lr_exp - 1.0F) > 1.0e-4F &&
                gen > critic_lr_warmup && cfg.critic_lr > 0.0F) {
                const float ratio = std::clamp(base_sched / cfg.critic_lr, 1.0e-6F, 1.0F);
                return cfg.critic_lr * std::pow(ratio, cfg.critic_lr_exp);
            }
            return base_sched;
        }();
        const int w_ref = std::max(1, cfg.lr_warmup_gens);
        const float clip_min = cfg.clip_min;
        float cur_clip_lo = cfg.clip_lo;
        float cur_clip_hi = cfg.clip_hi;
        if (cfg.clip_power > 0.0F) {
            const float clip_ratio = (!critic_only && rl_gen > w_ref)
                ? std::clamp(
                      std::pow(
                          static_cast<float>(w_ref) / static_cast<float>(rl_gen),
                          cfg.clip_power
                      ),
                      0.0F,
                      1.0F
                  )
                : 1.0F;
            cur_clip_lo = std::max(clip_min, cfg.clip_lo * clip_ratio);
            cur_clip_hi = std::max(clip_min, cfg.clip_hi * clip_ratio);
        } else if (cfg.decay_clip && !critic_only && (rl_gen > cfg.lr_warmup_gens)) {
            cur_clip_lo = std::max(clip_min, cfg.clip_lo * actor_lr_ratio);
            cur_clip_hi = std::max(clip_min, cfg.clip_hi * actor_lr_ratio);
        }
        const float tau_e = std::min(
            1.0F,
            static_cast<float>(std::max(0, rl_gen - 1)) /
                static_cast<float>(std::max(1, total_rl_gens - 1))
        );
        const float cos_e = 0.5F * (1.0F + std::cos(3.1415926535F * tau_e));
        const float cur_ent_scale =
            ent_scale_ddp(cfg.ent_scale, cfg.ent_scale_end, rl_gen, total_rl_gens);
        const float cur_kl_unif =
            ent_scale_ddp(cfg.kl_unif_beta, cfg.kl_unif_end, rl_gen, total_rl_gens);
        float cur_kl_unif_fwd_scale = 1.0F;
        if (std::fabs(cfg.kl_unif_fwd_scale_end - 1.0F) > 1.0e-7F) {
            if (cfg.kl_unif_power > 0.0F && cfg.kl_unif_fwd_scale_end < 1.0F) {
                const float r_fwd = (!critic_only && rl_gen > w_ref)
                    ? std::pow(
                          static_cast<float>(w_ref) / static_cast<float>(rl_gen),
                          cfg.kl_unif_power
                      )
                    : 1.0F;
                cur_kl_unif_fwd_scale = std::max(cfg.kl_unif_fwd_scale_end, r_fwd);
            } else {
                cur_kl_unif_fwd_scale = std::max(
                    0.0F,
                    cfg.kl_unif_fwd_scale_end + (1.0F - cfg.kl_unif_fwd_scale_end) * cos_e
                );
            }
        }
        float cur_kl_ema_base = std::max(0.0F, cfg.kl_ema_beta);
        if (cfg.kl_ema_power > 0.0F) {
            if (cur_kl_ema_base > 0.0F) {
                const float r_ema = (!critic_only && rl_gen > w_ref)
                    ? std::pow(
                          static_cast<float>(w_ref) / static_cast<float>(rl_gen),
                          cfg.kl_ema_power
                      )
                    : 1.0F;
                cur_kl_ema_base = std::max(std::max(0.0F, cfg.kl_ema_end), cur_kl_ema_base * r_ema);
            }
        } else if (cfg.kl_ema_end >= 0.0F) {
            cur_kl_ema_base =
                std::max(0.0F, cfg.kl_ema_end + (cur_kl_ema_base - cfg.kl_ema_end) * cos_e);
        }
        const float reading_w_start = std::max(0.0F, cfg.reading_target_weight);
        const float cur_reading_target_w = (cfg.reading_target_end >= 0.0F)
            ? std::max(
                  0.0F,
                  cfg.reading_target_end + (reading_w_start - cfg.reading_target_end) * cos_e
              )
            : reading_w_start;
        const float cur_v73_lr_mult =
            v73_new_layer_lr_mult_for_gen_ddp(gen, cfg.v73_new_layer_lr_mult);
        const int qpub_start_gen = std::max(cfg.critic_warmup_gens, 40);
        const float eff_qpub_w = (use_actor_qpub && !critic_only && gen > qpub_start_gen)
            ? (cfg.actor_qpub_rank4_weight *
               std::min(1.0F, static_cast<float>(gen - qpub_start_gen) / 50.0F))
            : 0.0F;
        const float eff_vh_priv_beta = (use_actor_vh_priv && !critic_only)
            ? (std::clamp(cfg.actor_vh_priv_blend, 0.0F, 1.0F) *
               std::min(1.0F, static_cast<float>(rl_gen) / 50.0F))
            : 0.0F;
        const float eff_vh_hlg_beta = (cfg.hlgauss_weight > 0.0F) ? eff_vh_priv_beta : 0.0F;
        float cur_ema_beta = cfg.ema_beta;
        if (cfg.ema_beta_start >= 0.0F && cfg.ema_beta_ramp_gens > 0) {
            const float e_frac = std::clamp(
                static_cast<float>(std::max(0, rl_gen - 1)) /
                    static_cast<float>(cfg.ema_beta_ramp_gens),
                0.0F,
                1.0F
            );
            cur_ema_beta = cfg.ema_beta_start + e_frac * (cfg.ema_beta - cfg.ema_beta_start);
        }
        if (use_actor_gpa && !critic_only && !gpa_warmup_synced) {
            if (a_step == 0) {
                run_ranks(devs, test_same_gpu, [&](int r) {
                    auto& rk = *ranks[static_cast<Sz>(r)];
                    ck(cudaMemcpyAsync(
                           rk.actor_gpa_z_f32,
                           rk.actor.master_f32,
                           a_numel * sizeof(float),
                           cudaMemcpyDeviceToDevice,
                           rk.stream
                       ),
                       "ddp gpa warmup sync");
                });
            }
            gpa_warmup_synced = true;
        }
        const float frac = (cfg.alpha_q_warmup_gens > 0)
            ? std::min(
                  1.0F,
                  static_cast<float>(rl_gen - 1) / static_cast<float>(cfg.alpha_q_warmup_gens)
              )
            : 1.0F;
        const float target_alpha_q =
            critic_only ? 0.0F : (cfg.alpha_q_start + frac * (cfg.alpha_q_end - cfg.alpha_q_start));
        const float gae_alpha_q = critic_only
            ? 0.0F
            : ((cfg.gate_alpha_q_on_calib && num_forks > 0) ? live_alpha_q : target_alpha_q);
        const float cur_opp_cv_scale =
            (qboost4_active && !critic_only) ? std::min(gae_alpha_q, cstar_opp) : 0.0F;
        // Rollout-wide randomized multi-wave counterfactual fork schedule shared across ranks
        // (matching wave timesteps keep NCCL ranks balanced; per-rank Philox picks distinct lanes).
        std::vector<int> fork_wave_at_t(static_cast<Sz>(T), -1);
        std::vector<int> wave_base;
        std::vector<int> wave_unif;
        std::vector<int> wave_strat;
        std::vector<bool> step_has_fork(static_cast<Sz>(T), false);
        if (num_forks > 0) {
            const int k_waves = std::min(T, std::min(num_forks, 8));
            const int total_unif = (num_forks >= 4) ? std::max(1, num_forks / 4) : num_forks;
            std::vector<int> t_perm(static_cast<Sz>(T));
            std::iota(t_perm.begin(), t_perm.end(), 0);
            const U32 w_stream = make_v72_rng_stream(V72RngDomain::ForkAlt, 0, 2);
            for (int w = 0; w < k_waves; ++w) {
                const U32 r_val = philox4x32_10(
                                      static_cast<U32>(w),
                                      static_cast<U32>(gen),
                                      w_stream,
                                      0U,
                                      static_cast<U32>(cfg.seed),
                                      static_cast<U32>(cfg.seed >> 32U)
                )
                                      .v0;
                const int j = w + static_cast<int>(r_val % static_cast<U32>(T - w));
                std::swap(t_perm[static_cast<Sz>(w)], t_perm[static_cast<Sz>(j)]);
            }
            std::sort(t_perm.begin(), t_perm.begin() + k_waves);
            wave_base.resize(static_cast<Sz>(k_waves), 0);
            wave_unif.resize(static_cast<Sz>(k_waves), 0);
            wave_strat.resize(static_cast<Sz>(k_waves), 0);
            int cur_slot = 0;
            int rem_unif = total_unif;
            for (int w = 0; w < k_waves; ++w) {
                const int wc = (num_forks / k_waves) + ((w < (num_forks % k_waves)) ? 1 : 0);
                const int uw_want = (total_unif / k_waves) + ((w < (total_unif % k_waves)) ? 1 : 0);
                const int uw = std::min(rem_unif, std::min(wc, uw_want));
                rem_unif -= uw;
                const int sw = wc - uw;
                wave_base[static_cast<Sz>(w)] = cur_slot;
                wave_unif[static_cast<Sz>(w)] = uw;
                wave_strat[static_cast<Sz>(w)] = sw;
                cur_slot += wc;
                const int wt = t_perm[static_cast<Sz>(w)];
                fork_wave_at_t[static_cast<Sz>(wt)] = w;
                step_has_fork[static_cast<Sz>(wt)] = true;
            }
        }
        double fork_ms = 0.0;
        int gen_fork_unif_valid = 0;
        int gen_fork_strat_valid = 0;
        float gen_valid_forks_per_mdec = 0.0F;
        const bool want_bc_fwd =
            need_bc_kl && !critic_only && (cfg.kl_bc_beta * (1.0F - bc_transfer_frac) > 1.0e-7F);
        float gen_ep0_kl = 0.0F;
        bool gh200_ep0_pending = false;

        // 1. Parallel rollout + GAE on all W GPUs
        run_ranks(devs, test_same_gpu, [&](int r) {
            const mahcu::cuda_detail::ScopedPacketV72PrivFactorizationA fact_a_guard(
                cfg.privq_factorization_a
            );
            auto& rk = *ranks[static_cast<Sz>(r)];
            rk.fork_s_xy = 0.0;
            rk.fork_s_xx = 0.0;
            rk.fork_u_valid = 0;
            rk.fork_u_sign_ok = 0;
            rk.fork_s_valid = 0;
            rk.fork_s_sign_ok = 0;
            rk.regret_s_xy = 0.0;
            rk.regret_s_xx = 0.0;
            rk.regret_mse_sum = 0.0;
            rk.regret_u_sign_ok = 0;
            rk.regret_s_sign_ok = 0;
            rk.regret_u_dd.clear();
            rk.regret_u_dg.clear();
            rk.fork_ran = false;
            rk.gh_fork_pending = false;
            rk.gh_fork_has_regret = false;
            ck(cudaMemsetAsync(rk.style7, 0, 7U * sizeof(U32), rk.stream), "ddp zero st7");
            if (gen == start_gen) {
                ck(cudaMemsetAsync(rk.game4, 0, 4U * sizeof(U32), rk.stream), "ddp zero gm4");
            }
            rk.gen_imag_deal_n = 0;
            if (vr2_active) {
                ck(cudaMemsetAsync(rk.chance_cv4, 0, t_sz * b * 4U * sizeof(float), rk.stream),
                   "ddp zero cv4");
                ck(cudaMemsetAsync(
                       rk.aivat_delta_ch,
                       0,
                       t_sz * b * 4U * static_cast<Sz>(kV72Vr2RidgeDim) * sizeof(float),
                       rk.stream
                   ),
                   "ddp zero delta21");
            }
            if (cfg.imag_deal_m > 0) {
                ck(cudaMemsetAsync(rk.kd_cnt, 0, sizeof(U32), rk.stream), "ddp zero kd_cnt");
            }
            const float inv_tau = (cfg.rollout_temp > 1.0e-4F) ? (1.0F / cfg.rollout_temp) : 0.0F;
            const bool any_eg = acfg.enable_event_gru || qcfg.enable_event_gru;
            for (int t = 0; t < T; ++t) {
                const Sz tu = static_cast<Sz>(t);
                rk.batch->extract_lane_rollout_meta_async(rk.m_pre, B, rk.stream);
                mahcu::PacketV72DenseViews pv{};
                pv.tok_v71_bf16 = rk.tok71;
                pv.desc_i8 = rk.desc_d;
                pv.tok_v72_pub_bf16 = rk.tok_pub + tu * b * static_cast<Sz>(kV72PublicWireFloats);
                pv.events_u32 = any_eg ? (rk.ev_u32 + tu * b * ev_s) : nullptr;
                pv.event_lens = any_eg ? (rk.evl + tu * b) : nullptr;
                pv.tok_v72_priv_bf16 = rk.tok_priv + tu * b * static_cast<Sz>(kV72PrivWireFloats);
                pv.b1_cd1_4x37 = rk.b1c + tu * b * 148U;
                pv.b1_row_sums_4 = rk.b1r + tu * b * 4U;
                pv.b1_col_sums_37 = rk.b1k + tu * b * 37U;
                pv.b2_wait_u64 = rk.b2_wait_u64;
                pv.b2_danger_u64 = rk.b2_danger_u64;
                if (is_v73) {
                    pv.tok_ext_bf16 =
                        rk.tok_ext + tu * b * static_cast<Sz>(kV72SeqLen * kV73TokExtCols);
                    pv.cand_feat_bf16 = rk.use_gh200
                        ? (rk.cand_feat_c + tu * cc * static_cast<Sz>(kV73CandFeatCols))
                        : rk.cand_feat_d;
                }
                if (use_reading_target) {
                    pv.reading_opp_f32 =
                        rk.reading_opp + tu * b * 3U * static_cast<Sz>(kV73ReadingOppDim);
                    pv.reading_tile_f32 =
                        rk.reading_tile + tu * b * 34U * static_cast<Sz>(kV73ReadingTileDim);
                }
                pv.max_events = ev_stride;
                pv.enable_s3_equiv = acfg.enable_s3_equiv;
                if (rk.use_gh200) {
                    pv.compact_desc_i8 = rk.desc_c + tu * cc * 16U;
                    pv.compact_offsets = rk.offs + tu * b;
                    pv.compact_lc = rk.lc + tu * b;
                    pv.d_tc2_out = rk.d_tc;
                    pv.h_tc2_pinned = rk.h_tc;
                    pv.tc2_ready_event = rk.gh_tc_ev;
                    pv.compact_cap_cands = cap_cands;
                }
                rk.batch->encode_packet_v72_dense_async(pv, rk.stream);
                if (cfg.multi_lambda && rk.lane_lid != nullptr && rk.lane_lambda != nullptr) {
                    v72_ddp_stamp_lambda_kernel<<<
                        static_cast<unsigned int>((B + 255) / 256),
                        256U,
                        0U,
                        rk.stream>>>(
                        {pv.tok_v72_pub_bf16, pv.tok_v72_priv_bf16, rk.lane_lid, rk.lane_lambda, B}
                    );
                    ck(cudaGetLastError(), "ddp stamp lambda");
                }

                if (rk.use_gh200) {
                    v72_ddp_unpack_b2_wait_danger_kernel<<<
                        static_cast<unsigned int>((B * 102 + 255) / 256),
                        256U,
                        0U,
                        rk.stream>>>(
                        rk.b2_wait_u64,
                        rk.b2_danger_u64,
                        rk.b2w + tu * b * 102U,
                        rk.b2d + tu * b * 102U,
                        B
                    );
                    ck(cudaGetLastError(), "ddp rl unpack b2");
                    ck(cudaEventSynchronize(rk.gh_tc_ev), "ddp gh sync tc2");
                } else {
                    ck(cudaMemsetAsync(rk.d_tc, 0, 2U * sizeof(U32), rk.stream), "ddp rl tc0");
                    v72_ddp_compact_desc_kernel<<<
                        static_cast<unsigned int>((B + 3) / 4),
                        128U,
                        0U,
                        rk.stream>>>(
                        {rk.desc_d,
                         any_eg ? (rk.evl + tu * b) : nullptr,
                         rk.desc_c + tu * cc * 16U,
                         rk.offs + tu * b,
                         rk.lc + tu * b,
                         rk.d_tc,
                         B,
                         cap_cands,
                         is_v73 ? rk.cand_feat_d : nullptr,
                         is_v73 ? (rk.cand_feat_c + tu * cc * static_cast<Sz>(kV73CandFeatCols))
                                : nullptr}
                    );
                    ck(cudaGetLastError(), "ddp rl compact desc");
                    v72_ddp_unpack_b2_wait_danger_kernel<<<
                        static_cast<unsigned int>((B * 102 + 255) / 256),
                        256U,
                        0U,
                        rk.stream>>>(
                        rk.b2_wait_u64,
                        rk.b2_danger_u64,
                        rk.b2w + tu * b * 102U,
                        rk.b2d + tu * b * 102U,
                        B
                    );
                    ck(cudaGetLastError(), "ddp rl unpack b2");
                    ck(cudaMemcpyAsync(
                           rk.h_tc,
                           rk.d_tc,
                           2U * sizeof(U32),
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "tc2");
                    ck(cudaStreamSynchronize(rk.stream), "sync tc2");
                }
                const int tc = static_cast<int>(std::min<U32>(rk.h_tc[0], cap_cands));
                const int max_ev = std::min<int>(ev_stride, static_cast<int>(rk.h_tc[1]));
                rk.tc_t[tu] = tc;
                rk.ev_t[tu] = max_ev;
                if (tc <= 0) {
                    ck(cudaMemsetAsync(rk.valid_step + tu * b, 0, b, rk.stream),
                       "ddp zero valid tc0");
                    if (has_league) {
                        ck(cudaMemsetAsync(rk.hero_mask + tu * b, 0, b, rk.stream),
                           "ddp zero hmask tc0");
                    }
                    rk.batch->reset_with_epoch_async(rk.next_epoch_seed(), rk.stream);
                    if (cfg.aivat_in_rl) {
                        mahcu::aivat_rl_sync_reset_lanes_async(
                            *rk.batch,
                            rk.aivat_states,
                            nullptr,
                            rk.stream
                        );
                    }
                    continue;
                }

                V72ForwardInput fin_a{};
                fin_a.batch = B;
                fin_a.total_cands = tc;
                fin_a.tokens_bf16 = reinterpret_cast<const Bf16*>(
                    rk.tok_pub + tu * b * static_cast<Sz>(kV72PublicWireFloats)
                );
                if (acfg.is_v73_wire()) {
                    fin_a.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                        rk.tok_ext + tu * b * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                    );
                    fin_a.cand_feat_bf16 = reinterpret_cast<const Bf16*>(
                        rk.cand_feat_c + tu * cc * static_cast<Sz>(kV73CandFeatCols)
                    );
                }
                fin_a.desc_i8 = rk.desc_c + tu * cc * 16U;
                fin_a.offsets = rk.offs + tu * b;
                fin_a.legal_count = rk.lc + tu * b;
                fin_a.events_u32 =
                    (acfg.enable_event_gru && max_ev > 0) ? (rk.ev_u32 + tu * b * ev_s) : nullptr;
                fin_a.event_lens =
                    (acfg.enable_event_gru && max_ev > 0) ? (rk.evl + tu * b) : nullptr;
                fin_a.event_seq_len = acfg.enable_event_gru ? max_ev : 0;
                fin_a.event_stride = acfg.enable_event_gru ? ev_stride : 0;
                fin_a.cd1_row_sums_4 = rk.b1r + tu * b * 4U;
                fin_a.cd1_col_sums_37 = rk.b1k + tu * b * 37U;
                fin_a.skip_value_head = true;
                fin_a.skip_belief_heads = true;
                fin_a.skip_q_pub_head = true;
                if (has_league && rk.use_league_slice) {
                    RlLeagueSlicePackArgs lpa{};
                    lpa.desc_compact_in = fin_a.desc_i8;
                    lpa.cand_feat_in = acfg.is_v73_wire()
                        ? (rk.cand_feat_c + tu * cc * static_cast<Sz>(kV73CandFeatCols))
                        : nullptr;
                    lpa.offsets_in = fin_a.offsets;
                    lpa.lc_in = fin_a.legal_count;
                    lpa.opp_desc_out = rk.opp_desc_c;
                    lpa.opp_cand_feat_out = acfg.is_v73_wire() ? rk.opp_cand_feat_c : nullptr;
                    lpa.opp_offsets_out = rk.opp_offsets;
                    lpa.d_tc_opp_out = rk.d_tc_opp;
                    lpa.slice_start = rk.league_slice_start;
                    lpa.slice_len = rk.league_slice_len;
                    lpa.opp_cap_cands = rk.opp_cap_cands;
                    launch_v72_league_slice_pack_cands(lpa, rk.stream);
                    ck(cudaMemcpyAsync(
                           rk.h_tc_opp_pin,
                           rk.d_tc_opp,
                           sizeof(U32),
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "ddp d2h tc_opp");
                    ck(cudaEventRecord(rk.league_tc_ev, rk.stream), "ddp rec league_tc_ev");
                }

                V72ForwardOutput fout_a{};
                v72_model_forward(rk.actor, rk.ws_a, fin_a, fout_a, false, rk.stream);
                ++rk.rng;
                launch_v72_logsoftmax_sample(
                    {B,
                     inv_tau,
                     rk.rng,
                     cfg.seed,
                     make_v72_rng_stream(V72RngDomain::ActorRollout, r, 0)},
                    {fout_a.action_logits,
                     fin_a.desc_i8,
                     fin_a.offsets,
                     fin_a.legal_count,
                     rk.old_lp + tu * cc,
                     rk.ch + tu * b,
                     rk.acts,
                     rk.cw + tu * b,
                     nullptr,
                     (rk.score_wt != nullptr) ? (rk.score_wt + tu * b) : nullptr,
                     nullptr,
                     nullptr,
                     fin_a.tokens_bf16},
                    rk.stream
                );
                if (has_league) {
                    const int n_lm = static_cast<int>(rk.league_models.size());
                    if (rk.use_league_slice) {
                        ck(cudaEventSynchronize(rk.league_tc_ev), "ddp sync league_tc_ev");
                        const int tc_opp =
                            static_cast<int>(std::min<U32>(*rk.h_tc_opp_pin, rk.opp_cap_cands));
                        if (tc_opp <= 0) {
                            launch_v72_ddp_league_merge_slice(
                                {rk.m_pre,
                                 rk.opp_seat_model,
                                 fin_a.offsets,
                                 fin_a.legal_count,
                                 rk.old_lp + tu * cc,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 rk.acts,
                                 rk.ch + tu * b,
                                 rk.beh_lp + tu * cc,
                                 rk.hero_mask + tu * b,
                                 B,
                                 0,
                                 0},
                                rk.opp_offsets,
                                rk.league_slice_start,
                                rk.stream
                            );
                        } else {
                            const V72ForwardInput fin_opp = make_ddp_league_slice_fwd_input(
                                fin_a,
                                rk.league_slice_start,
                                rk.league_slice_len,
                                tc_opp,
                                ev_s,
                                rk.opp_desc_c,
                                rk.opp_cand_feat_c,
                                rk.opp_offsets,
                                acfg.is_v73_wire()
                            );
                            for (int m = 0; m < n_lm; ++m) {
                                V72ForwardOutput fout_o{};
                                v72_model_forward(
                                    *rk.league_models[static_cast<Sz>(m)],
                                    *rk.ws_league,
                                    fin_opp,
                                    fout_o,
                                    false,
                                    rk.stream
                                );
                                ++rk.rng;
                                launch_v72_logsoftmax_sample(
                                    {rk.league_slice_len,
                                     inv_tau,
                                     rk.rng,
                                     cfg.seed,
                                     make_v72_rng_stream(V72RngDomain::LeagueOpponent, r, m + 1)},
                                    {fout_o.action_logits,
                                     rk.opp_desc_c,
                                     rk.opp_offsets,
                                     fin_a.legal_count + static_cast<Sz>(rk.league_slice_start),
                                     rk.opp_lp_tmp,
                                     rk.opp_ch_tmp,
                                     rk.opp_actions_tmp,
                                     nullptr,
                                     nullptr},
                                    rk.stream
                                );
                                launch_v72_ddp_league_merge_slice(
                                    {rk.m_pre,
                                     rk.opp_seat_model,
                                     fin_a.offsets,
                                     fin_a.legal_count,
                                     rk.old_lp + tu * cc,
                                     rk.opp_lp_tmp,
                                     rk.opp_ch_tmp,
                                     rk.opp_actions_tmp,
                                     rk.acts,
                                     rk.ch + tu * b,
                                     rk.beh_lp + tu * cc,
                                     rk.hero_mask + tu * b,
                                     B,
                                     m,
                                     m},
                                    rk.opp_offsets,
                                    rk.league_slice_start,
                                    rk.stream
                                );
                            }
                        }
                    } else {
                        for (int m = 0; m < n_lm; ++m) {
                            V72ForwardOutput fout_o{};
                            v72_model_forward(
                                *rk.league_models[static_cast<Sz>(m)],
                                *rk.ws_league,
                                fin_a,
                                fout_o,
                                false,
                                rk.stream
                            );
                            ++rk.rng;
                            launch_v72_logsoftmax_sample(
                                {B,
                                 inv_tau,
                                 rk.rng,
                                 cfg.seed,
                                 make_v72_rng_stream(V72RngDomain::LeagueOpponent, r, m + 1)},
                                {fout_o.action_logits,
                                 fin_a.desc_i8,
                                 fin_a.offsets,
                                 fin_a.legal_count,
                                 rk.opp_lp_tmp,
                                 rk.opp_ch_tmp,
                                 rk.opp_actions_tmp,
                                 nullptr,
                                 nullptr},
                                rk.stream
                            );
                            launch_v72_ddp_league_merge_slice(
                                {rk.m_pre,
                                 rk.opp_seat_model,
                                 fin_a.offsets,
                                 fin_a.legal_count,
                                 rk.old_lp + tu * cc,
                                 rk.opp_lp_tmp,
                                 rk.opp_ch_tmp,
                                 rk.opp_actions_tmp,
                                 rk.acts,
                                 rk.ch + tu * b,
                                 rk.beh_lp + tu * cc,
                                 rk.hero_mask + tu * b,
                                 B,
                                 m,
                                 m},
                                nullptr,
                                0,
                                rk.stream
                            );
                        }
                    }
                }
                // Zero-sync wave snapshot across rollout (batched 2*F fork rollout runs after
                // Sweep 1 so PrivQCritic EMA stays 100% L2-resident across all T steps!)
                if (num_forks > 0 && fork_wave_at_t[tu] >= 0) {
                    const auto t_fk0 = std::chrono::steady_clock::now();
                    const int w = fork_wave_at_t[tu];
                    const int w_cnt =
                        wave_unif[static_cast<Sz>(w)] + wave_strat[static_cast<Sz>(w)];
                    ++rk.rng;
                    RlForkSelectWaveArgs fwa{};
                    fwa.meta_pre = rk.m_pre;
                    fwa.lc = fin_a.legal_count;
                    fwa.cat_win = rk.cw + tu * b;
                    fwa.scratch_keys_b = rk.fork_keys_b;
                    fwa.fork_src_lane = rk.fork_src_lane;
                    fwa.fork_src_t = rk.fork_src_t;
                    fwa.fork_is_unif = rk.fork_is_unif;
                    fwa.games = B;
                    fwa.cur_t = t;
                    fwa.slot_base = wave_base[static_cast<Sz>(w)];
                    fwa.n_unif = wave_unif[static_cast<Sz>(w)];
                    fwa.n_strat = wave_strat[static_cast<Sz>(w)];
                    fwa.rng_seed = cfg.seed;
                    fwa.rng_step = rk.rng;
                    fwa.rng_stream_id = make_v72_rng_stream(V72RngDomain::ForkAlt, r, 1);
                    fwa.hero_mask = has_league ? (rk.hero_mask + tu * b) : nullptr;
                    fwa.mask_tv_heldout = rk.tv_ring.enabled();
                    launch_v72_fork_select_wave(fwa, rk.stream);
                    const U64 fork_pair_seed_base = mahcu::mix_u64(
                        rk.base_seed ^
                        (static_cast<U64>(gen) * static_cast<U64>(0x9E3779B97F4A7C15ULL)) ^
                        (static_cast<U64>(r) << 48U) ^ static_cast<U64>(0xF02C5EED0000ULL)
                    );
                    rk.fork_batch->copy_indexed_pairs_from_async(
                        *rk.batch,
                        rk.fork_src_lane + wave_base[static_cast<Sz>(w)],
                        w_cnt,
                        wave_base[static_cast<Sz>(w)],
                        num_forks,
                        rk.stream,
                        fork_pair_seed_base
                    );
                    rk.fork_ran = true;
                    if (r == 0) {
                        fork_ms += std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - t_fk0
                        )
                                       .count();
                    }
                }
                if (rk.tv_ring.enabled()) {
                    ck(cudaMemcpyAsync(
                           rk.tv_ring.meta_pre_tb + tu * b,
                           rk.m_pre,
                           b * sizeof(mahcu::LaneRolloutMeta),
                           cudaMemcpyDeviceToDevice,
                           rk.stream
                       ),
                       "ddp tv meta_pre");
                }
                if (cfg.aivat_in_rl) {
                    for (int s = 0; s < 4; ++s) {
                        rk.batch->aivat_pre_action_ura_async(
                            rk.acts,
                            rk.aivat_states + static_cast<Sz>(s) * b,
                            rk.stream
                        );
                    }
                }
                rk.batch->step_cohort_async(rk.acts, rk.stream, true);
                rk.batch->extract_lane_rollout_meta_async(rk.m_post, B, rk.stream);
                v72_ddp_reward_delta4_kernel<<<
                    static_cast<unsigned int>((B + 255) / 256),
                    256U,
                    0U,
                    rk.stream>>>(
                    {rk.m_pre,
                     rk.m_post,
                     rk.actor_seat + tu * b,
                     rk.valid_step + tu * b,
                     rk.rew4 + tu * b * 4U,
                     rk.ds4_pts + tu * b * 4U,
                     rk.term_done + tu * b,
                     rk.kyoku_done + tu * b,
                     rk.term_rk4_abs + tu * b * 4U,
                     rk.game4,
                     B,
                     cfg.uma_lambda,
                     cfg.utility_mode,
                     cfg.score_shaping_weight,
                     rk.round_id + tu * b,
                     cfg.multi_lambda ? rk.lane_lambda : nullptr}
                );
                ck(cudaGetLastError(), "ddp rl reward delta4");
                if (cfg.aivat_in_rl) {
                    rk.batch->aivat_observe_post_step_4seat_async({rk.aivat_states, B}, rk.stream);
                    mahcu::aivat_rl_extract_step_delta_async(
                        {rk.aivat_states,
                         rk.aivat_w_lag,
                         rk.aivat_delta_ch + tu * b * 4U * static_cast<Sz>(kV72Vr2RidgeDim),
                         rk.chance_cv4 + tu * b * 4U,
                         rk.valid_step + tu * b,
                         B,
                         kV72Vr2RidgeDim},
                        rk.stream
                    );
                }
                if (cfg.imag_deal_m > 0) {
                    mahcu::imag_deal_capture_step_async(
                        *rk.batch,
                        *rk.imag_batch,
                        {rk.valid_step + tu * b,
                         rk.kyoku_done + tu * b,
                         rk.term_done + tu * b,
                         rk.kd_t,
                         rk.kd_g,
                         rk.kd_dealer,
                         rk.kd_cnt,
                         t,
                         rk.imag_cap},
                        rk.stream
                    );
                }
                rk.batch->reset_done_lanes_async(rk.next_epoch_seed(), rk.stream);
                if (cfg.aivat_in_rl) {
                    mahcu::aivat_rl_sync_reset_lanes_async(
                        *rk.batch,
                        rk.aivat_states,
                        rk.term_done + tu * b,
                        rk.stream
                    );
                }
            }
            if (rk.use_gh200 && cfg.imag_deal_m > 0 && rk.imag_batch != nullptr &&
                rk.imag_cap > 0) {
                ck(cudaMemcpyAsync(
                       rk.h_kd_cnt_pin,
                       rk.kd_cnt,
                       sizeof(U32),
                       cudaMemcpyDeviceToHost,
                       rk.stream
                   ),
                   "ddp gh imag d2h kd_cnt");
                ck(cudaEventRecord(rk.gh_kd_cnt_ev, rk.stream), "ddp gh rec kd_cnt");
            }
            launch_v72_accum_hero_style_stats(
                {rk.desc_c,
                 rk.offs,
                 rk.lc,
                 rk.ch,
                 rk.cw,
                 rk.valid_step,
                 has_league ? rk.hero_mask : nullptr,
                 rk.style7,
                 T,
                 B,
                 cap_cands},
                rk.stream
            );
            if (has_league) {
                launch_v72_count_hero_per_tick(rk.hero_mask, T, B, rk.hero_cnt_t_dev, rk.stream);
                ck(cudaMemcpyAsync(
                       rk.h_hero_cnt_t,
                       rk.hero_cnt_t_dev,
                       t_sz * sizeof(U32),
                       cudaMemcpyDeviceToHost,
                       rk.stream
                   ),
                   "ddp d2h hero_cnt");
                ck(cudaEventRecord(rk.hero_cnt_ev, rk.stream), "ddp rec hero_cnt_ev");
            }

            // Model-grouped post-rollout L2 sweeps (privq_ema -> actor_ema -> optional actor_bc)
            // Keeps each 27 MB model's BF16 weights hot inside GH200's 50 MB L2 across all T steps!
            const bool pure_v_priv_sweep =
                (!cfg.use_q_boost && cfg.alpha_q_start <= 0.0F && cfg.alpha_q_end <= 0.0F &&
                 !cfg.dr_control_variate && !cfg.kuba_baseline && eff_qpub_w <= 0.0F &&
                 !regret_active && cfg.q_rk4_weight <= 0.0F && cfg.q_mse_weight <= 0.0F &&
                 !cfg.qboost_4seat && num_forks <= 0);
            const float* beh_base = has_league ? rk.beh_lp : rk.old_lp;
            for (int t = 0; t < T;) {
                const Sz tu = static_cast<Sz>(t);
                const int tc0 = rk.tc_t[tu];
                if (tc0 <= 0) {
                    ++t;
                    continue;
                }
                const bool can_pair = rk.pack2_enabled && (t + 1 < T) && (rk.tc_t[tu + 1U] > 0) &&
                    (tc0 + rk.tc_t[tu + 1U] <= static_cast<int>(2U * cap_cands));
                if (can_pair) {
                    const int tc1 = rk.tc_t[tu + 1U];
                    const int tc_eff = tc0 + tc1;
                    const int b_eff = 2 * B;
                    const int max_ev = std::max(rk.ev_t[tu], rk.ev_t[tu + 1U]);
                    if (!pure_v_priv_sweep) {
                        gh200::launch_v72_gh200_pack_pair_offsets(
                            {B, static_cast<U32>(tc0)},
                            {rk.offs + tu * b, rk.offs + (tu + 1U) * b, rk.pack_offsets},
                            rk.stream
                        );
                        gh200::launch_v72_gh200_pack_pair_cands(
                            {static_cast<U32>(tc0), static_cast<U32>(tc1)},
                            {rk.desc_c + tu * cc * 16U,
                             rk.desc_c + (tu + 1U) * cc * 16U,
                             rk.pack_desc,
                             beh_base + tu * cc,
                             beh_base + (tu + 1U) * cc,
                             rk.pack_old_lp,
                             nullptr,
                             nullptr,
                             nullptr,
                             nullptr,
                             nullptr,
                             nullptr,
                             nullptr,
                             nullptr,
                             nullptr},
                            rk.stream
                        );
                        if (qcfg.is_v73_wire() && rk.pack_cand_feat != nullptr) {
                            constexpr Sz kCfCols = static_cast<Sz>(kV73CandFeatCols);
                            ck(cudaMemcpyAsync(
                                   rk.pack_cand_feat,
                                   rk.cand_feat_c + tu * cc * kCfCols,
                                   static_cast<Sz>(tc0) * kCfCols * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToDevice,
                                   rk.stream
                               ),
                               "ddp pack qcf0");
                            ck(cudaMemcpyAsync(
                                   rk.pack_cand_feat + static_cast<Sz>(tc0) * kCfCols,
                                   rk.cand_feat_c + (tu + 1U) * cc * kCfCols,
                                   static_cast<Sz>(tc1) * kCfCols * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToDevice,
                                   rk.stream
                               ),
                               "ddp pack qcf1");
                        }
                    }
                    V72ForwardInput fin_q{};
                    fin_q.batch = b_eff;
                    fin_q.total_cands = pure_v_priv_sweep ? 0 : tc_eff;
                    fin_q.tokens_bf16 = reinterpret_cast<const Bf16*>(
                        rk.tok_priv + tu * b * static_cast<Sz>(kV72PrivWireFloats)
                    );
                    if (qcfg.is_v73_wire()) {
                        fin_q.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                            rk.tok_ext + tu * b * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                        );
                        fin_q.cand_feat_bf16 = pure_v_priv_sweep
                            ? nullptr
                            : reinterpret_cast<const Bf16*>(rk.pack_cand_feat);
                    }
                    fin_q.desc_i8 = pure_v_priv_sweep ? nullptr : rk.pack_desc;
                    fin_q.offsets = pure_v_priv_sweep ? nullptr : rk.pack_offsets;
                    fin_q.legal_count = pure_v_priv_sweep ? nullptr : (rk.lc + tu * b);
                    fin_q.events_u32 = (qcfg.enable_event_gru && max_ev > 0)
                        ? (rk.ev_u32 + tu * b * ev_s)
                        : nullptr;
                    fin_q.event_lens =
                        (qcfg.enable_event_gru && max_ev > 0) ? (rk.evl + tu * b) : nullptr;
                    fin_q.event_seq_len = qcfg.enable_event_gru ? max_ev : 0;
                    fin_q.event_stride = qcfg.enable_event_gru ? ev_stride : 0;
                    fin_q.skip_value_head = false;
                    fin_q.emit_regret_head = regret_active;
                    fin_q.q_payoff = payoff_vec;
                    if constexpr (requires { fin_q.q_lane_lambda_opt; }) {
                        fin_q.q_lane_lambda_opt = cfg.multi_lambda ? rk.lane_lambda : nullptr;
                        fin_q.q_utility_mode = cfg.utility_mode;
                    }
                    V72ForwardOutput fout_q{};
                    v72_model_forward(rk.privq_ema, rk.ws_q, fin_q, fout_q, false, rk.stream);
                    launch_v72_extract_act_rank4_probs(
                        b_eff,
                        fout_q.rank4_logits,
                        rk.v_rk4_act + tu * b * 4U,
                        rk.stream
                    );
                    if (eff_qpub_w > 0.0F && fout_q.q_rank4_logits != nullptr) {
                        launch_v72_extract_q_rank4_probs_bf16(
                            {fout_q.q_rank4_logits,
                             rk.priv_q_rk4_bf16 + tu * cc * 4U,
                             rk.priv_q_rk4_bf16 + (tu + 1U) * cc * 4U,
                             tc0,
                             tc1},
                            rk.stream
                        );
                    }
                    if (eff_vh_priv_beta > 0.0F) {
                        launch_v72_extract_priv_vh_probs_bf16(
                            {fout_q.rank4_logits,
                             fout_q.hlgauss_logits,
                             rk.priv_v_rk4_bf16 + tu * b * 16U,
                             rk.priv_v_hlg_bf16 + tu * b * static_cast<Sz>(acfg.hl_gauss_bins),
                             b_eff,
                             acfg.hl_gauss_bins},
                            rk.stream
                        );
                    }
                    if (!pure_v_priv_sweep) {
                        gh200::launch_v72_gh200_unpack_pair_f32(
                            {static_cast<U32>(tc0), static_cast<U32>(tc1)},
                            fout_q.action_logits,
                            rk.qp + tu * cc,
                            rk.qp + (tu + 1U) * cc,
                            rk.stream
                        );
                        if (regret_active && fout_q.regret_logits != nullptr) {
                            gh200::launch_v72_gh200_unpack_pair_f32(
                                {static_cast<U32>(tc0), static_cast<U32>(tc1)},
                                fout_q.regret_logits,
                                rk.regret_priv + tu * cc,
                                rk.regret_priv + (tu + 1U) * cc,
                                rk.stream
                            );
                        }
                    }
                    if (cfg.use_q_boost) {
                        launch_v72_compute_v_exp(
                            b_eff,
                            {rk.pack_offsets,
                             rk.lc + tu * b,
                             rk.pack_old_lp,
                             fout_q.action_logits,
                             rk.ve + tu * b,
                             rk.ch + tu * b,
                             rk.q_ch + tu * b,
                             qboost4_active ? fout_q.action_q4_rel : nullptr,
                             qboost4_active ? (rk.v_exp4_rel + tu * b * 4U) : nullptr,
                             qboost4_active ? (rk.q_ch4_rel + tu * b * 4U) : nullptr},
                            rk.stream
                        );
                    } else {
                        launch_v72_compute_v_state_from_rk4(
                            b_eff,
                            rk.v_rk4_act + tu * b * 4U,
                            cfg.multi_lambda ? rk.lane_lambda : nullptr,
                            cfg.utility_mode,
                            cfg.uma_lambda,
                            rk.ve + tu * b,
                            rk.stream
                        );
                    }
                    t += 2;
                } else {
                    const int max_ev = rk.ev_t[tu];
                    V72ForwardInput fin_q{};
                    fin_q.batch = B;
                    fin_q.total_cands = pure_v_priv_sweep ? 0 : tc0;
                    fin_q.tokens_bf16 = reinterpret_cast<const Bf16*>(
                        rk.tok_priv + tu * b * static_cast<Sz>(kV72PrivWireFloats)
                    );
                    if (qcfg.is_v73_wire()) {
                        fin_q.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                            rk.tok_ext + tu * b * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                        );
                        fin_q.cand_feat_bf16 = pure_v_priv_sweep
                            ? nullptr
                            : reinterpret_cast<const Bf16*>(
                                  rk.cand_feat_c + tu * cc * static_cast<Sz>(kV73CandFeatCols)
                              );
                    }
                    fin_q.desc_i8 = pure_v_priv_sweep ? nullptr : (rk.desc_c + tu * cc * 16U);
                    fin_q.offsets = pure_v_priv_sweep ? nullptr : (rk.offs + tu * b);
                    fin_q.legal_count = pure_v_priv_sweep ? nullptr : (rk.lc + tu * b);
                    fin_q.events_u32 = (qcfg.enable_event_gru && max_ev > 0)
                        ? (rk.ev_u32 + tu * b * ev_s)
                        : nullptr;
                    fin_q.event_lens =
                        (qcfg.enable_event_gru && max_ev > 0) ? (rk.evl + tu * b) : nullptr;
                    fin_q.event_seq_len = qcfg.enable_event_gru ? max_ev : 0;
                    fin_q.event_stride = qcfg.enable_event_gru ? ev_stride : 0;
                    fin_q.skip_value_head = false;
                    fin_q.emit_regret_head = regret_active;
                    fin_q.q_payoff = payoff_vec;
                    if constexpr (requires { fin_q.q_lane_lambda_opt; }) {
                        fin_q.q_lane_lambda_opt = cfg.multi_lambda ? rk.lane_lambda : nullptr;
                        fin_q.q_utility_mode = cfg.utility_mode;
                    }
                    V72ForwardOutput fout_q{};
                    v72_model_forward(rk.privq_ema, rk.ws_q, fin_q, fout_q, false, rk.stream);
                    launch_v72_extract_act_rank4_probs(
                        B,
                        fout_q.rank4_logits,
                        rk.v_rk4_act + tu * b * 4U,
                        rk.stream
                    );
                    if (eff_qpub_w > 0.0F && fout_q.q_rank4_logits != nullptr) {
                        launch_v72_extract_q_rank4_probs_bf16(
                            {fout_q.q_rank4_logits,
                             rk.priv_q_rk4_bf16 + tu * cc * 4U,
                             nullptr,
                             tc0,
                             0},
                            rk.stream
                        );
                    }
                    if (eff_vh_priv_beta > 0.0F) {
                        launch_v72_extract_priv_vh_probs_bf16(
                            {fout_q.rank4_logits,
                             fout_q.hlgauss_logits,
                             rk.priv_v_rk4_bf16 + tu * b * 16U,
                             rk.priv_v_hlg_bf16 + tu * b * static_cast<Sz>(acfg.hl_gauss_bins),
                             B,
                             acfg.hl_gauss_bins},
                            rk.stream
                        );
                    }
                    if (!pure_v_priv_sweep) {
                        ck(cudaMemcpyAsync(
                               rk.qp + tu * cc,
                               fout_q.action_logits,
                               static_cast<Sz>(tc0) * 4U,
                               cudaMemcpyDeviceToDevice,
                               rk.stream
                           ),
                           "qp");
                        if (regret_active && fout_q.regret_logits != nullptr) {
                            ck(cudaMemcpyAsync(
                                   rk.regret_priv + tu * cc,
                                   fout_q.regret_logits,
                                   static_cast<Sz>(tc0) * 4U,
                                   cudaMemcpyDeviceToDevice,
                                   rk.stream
                               ),
                               "ddp regret_priv");
                        }
                    }
                    if (cfg.use_q_boost) {
                        launch_v72_compute_v_exp(
                            B,
                            {fin_q.offsets,
                             fin_q.legal_count,
                             beh_base + tu * cc,
                             rk.qp + tu * cc,
                             rk.ve + tu * b,
                             rk.ch + tu * b,
                             rk.q_ch + tu * b,
                             qboost4_active ? fout_q.action_q4_rel : nullptr,
                             qboost4_active ? (rk.v_exp4_rel + tu * b * 4U) : nullptr,
                             qboost4_active ? (rk.q_ch4_rel + tu * b * 4U) : nullptr},
                            rk.stream
                        );
                    } else {
                        launch_v72_compute_v_state_from_rk4(
                            B,
                            rk.v_rk4_act + tu * b * 4U,
                            cfg.multi_lambda ? rk.lane_lambda : nullptr,
                            cfg.utility_mode,
                            cfg.uma_lambda,
                            rk.ve + tu * b,
                            rk.stream
                        );
                    }
                    ++t;
                }
            }
            if (rk.tv_ring.enabled()) {
                detail::V72TvRolloutInput tv_in{};
                tv_in.tok_priv_tb = rk.tok_priv;
                tv_in.tok_ext_tb = is_v73 ? rk.tok_ext : nullptr;
                tv_in.events_tb = qcfg.enable_event_gru ? rk.ev_u32 : nullptr;
                tv_in.event_lens_tb = qcfg.enable_event_gru ? rk.evl : nullptr;
                tv_in.desc_compact_tc = rk.desc_c;
                tv_in.cand_feat_tc = is_v73 ? rk.cand_feat_c : nullptr;
                tv_in.offsets_tb = rk.offs;
                tv_in.lc_tb = rk.lc;
                tv_in.chosen_idx_tb = rk.ch;
                tv_in.cat_win_tb = rk.cw;
                tv_in.hero_mask_tb = has_league ? rk.hero_mask : nullptr;
                tv_in.term_done_tb = rk.term_done;
                tv_in.term_rank4_abs_tb = rk.term_rk4_abs;
                tv_in.lane_lambda_b = cfg.multi_lambda ? rk.lane_lambda : nullptr;
                tv_in.horizon = T;
                tv_in.cap_cands = static_cast<U32>(cc);
                tv_in.c_tv = cfg.tv_c_scale;
                tv_in.p_calib = cfg.tv_p_calib;
                tv_in.uma_lambda = cfg.uma_lambda;
                tv_in.utility_mode = cfg.utility_mode;
                tv_in.rng_seed = cfg.seed;
                tv_in.rng_step_base = rk.rng + 1ULL;
                tv_in.rng_stream_id = make_v72_rng_stream(V72RngDomain::TvCapture, r, 0);
                tv_in.uniform_train = cfg.tv_uniform_train;
                tv_in.has_multi_lambda = cfg.multi_lambda;
                tv_in.reset_gen_verified = true;
                rk.rng += static_cast<U64>(T);
                rk.tv_ring.capture_and_commit_rollout_batched(tv_in, rk.stream);
                if (all_gh200 && cfg.tv_critic_passes > 0 && cfg.tv_critic_weight > 0.0F) {
                    ck(cudaMemcpyAsync(
                           rk.gh_tv_pin,
                           rk.tv_ring.d_write_cursor,
                           sizeof(U32),
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "ddp gh tv hc");
                    ck(cudaMemcpyAsync(
                           rk.gh_tv_pin + 1,
                           rk.tv_ring.d_gen_verified,
                           sizeof(U32),
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "ddp gh tv hg");
                    ck(cudaMemcpyAsync(
                           rk.gh_tv_pin + 2,
                           rk.tv_ring.d_calib_cursor,
                           sizeof(U32),
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "ddp gh tv hcal");
                    ck(cudaMemcpyAsync(
                           rk.gh_tv_pin + 3,
                           rk.tv_ring.d_pend_overflow,
                           sizeof(U32),
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "ddp gh tv hovf");
                    ck(cudaEventRecord(rk.gh_tv_ev, rk.stream), "ddp gh tv rec");
                }
            }
            if (regret_active && rk.dr_blend_buf != nullptr) {
                launch_v72_blend_f32(
                    {rk.qp,
                     rk.regret_priv,
                     rk.dr_blend_buf,
                     static_cast<int>(static_cast<Sz>(T) * cc),
                     eff_regret_dr_blend},
                    rk.stream
                );
            }
            // Batched post-Sweep-1 Counterfactual CRN Rollout across ALL num_forks
            if (rk.fork_ran) {
                const auto t_fk0 = std::chrono::steady_clock::now();
                const int f2 = 2 * num_forks;
                ++rk.rng;
                launch_v72_fork_sample_alt(
                    {rk.actor_seat,
                     rk.valid_step,
                     nullptr,
                     rk.desc_c,
                     rk.offs,
                     rk.lc,
                     rk.ch,
                     beh_base,
                     rk.qp,
                     rk.fork_src_lane,
                     rk.fork_src_t,
                     rk.fork_valid,
                     rk.fork_alt_idx,
                     rk.fork_alt_qprob,
                     rk.fork_root_seat,
                     rk.fork_c_a,
                     rk.fork_c_b,
                     rk.fork_actions_2f,
                     rk.fork_done_2f,
                     rk.fork_acc_r_2f,
                     rk.fork_steps_2f,
                     0,
                     num_forks,
                     B,
                     cap_cands,
                     cfg.seed,
                     rk.rng,
                     make_v72_rng_stream(V72RngDomain::ForkAlt, r, 0)},
                    rk.stream
                );
                float gpow = 1.0F;
                const bool gh200_nosync_fork = (rk.use_gh200 && f2 * 64 <= rk.ws_a.max_cands);
                for (int fh = 0; fh < cfg.fork_horizon; ++fh) {
                    rk.fork_batch->extract_lane_rollout_meta_async(rk.fork_meta_pre, f2, rk.stream);
                    if (fh > 0) {
                        mahcu::PacketV72DenseViews fpv{};
                        fpv.tok_v71_bf16 = rk.tok71;
                        fpv.desc_i8 = rk.desc_d;
                        fpv.tok_v72_pub_bf16 = rk.boot_pub;
                        fpv.events_u32 = acfg.enable_event_gru ? rk.boot_ev : nullptr;
                        fpv.event_lens = acfg.enable_event_gru ? rk.boot_evl : nullptr;
                        if (acfg.is_v73_wire()) {
                            fpv.tok_ext_bf16 = rk.boot_tok_ext;
                            fpv.cand_feat_bf16 = rk.cand_feat_d;
                        }
                        fpv.max_events = ev_stride;
                        fpv.enable_s3_equiv = acfg.enable_s3_equiv;
                        rk.fork_batch->encode_packet_v72_dense_async(fpv, rk.stream);
                        if (cfg.multi_lambda && rk.lane_lid != nullptr &&
                            rk.lane_lambda != nullptr) {
                            v72_ddp_stamp_lambda_kernel<<<
                                static_cast<unsigned int>((f2 + 255) / 256),
                                256U,
                                0U,
                                rk.stream>>>(
                                {rk.boot_pub,
                                 nullptr,
                                 rk.lane_lid,
                                 rk.lane_lambda,
                                 f2,
                                 rk.fork_src_lane,
                                 num_forks,
                                 B}
                            );
                            ck(cudaGetLastError(), "ddp fk stamp lambda");
                        }
                        int ftc = f2 * 64;
                        int fev = acfg.enable_event_gru ? ev_stride : 0;
                        if (gh200_nosync_fork) {
                            ck(cudaMemsetAsync(rk.d_tc, 0, sizeof(U32), rk.stream), "ddp fk ztc");
                            v72_ddp_compact_desc_kernel<<<
                                static_cast<unsigned int>((f2 + 3) / 4),
                                128U,
                                0U,
                                rk.stream>>>(
                                {rk.desc_d,
                                 nullptr,
                                 rk.fork_desc_c,
                                 rk.fork_offs,
                                 rk.fork_lc,
                                 rk.d_tc,
                                 f2,
                                 static_cast<U32>(f2) * 64U,
                                 acfg.is_v73_wire() ? rk.cand_feat_d : nullptr,
                                 acfg.is_v73_wire() ? rk.fork_cand_feat_c : nullptr}
                            );
                            ck(cudaGetLastError(), "ddp fk compact");
                        } else {
                            ck(cudaMemsetAsync(rk.d_tc, 0, 2U * sizeof(U32), rk.stream),
                               "ddp fk ztc");
                            v72_ddp_compact_desc_kernel<<<
                                static_cast<unsigned int>((f2 + 3) / 4),
                                128U,
                                0U,
                                rk.stream>>>(
                                {rk.desc_d,
                                 acfg.enable_event_gru ? rk.boot_evl : nullptr,
                                 rk.fork_desc_c,
                                 rk.fork_offs,
                                 rk.fork_lc,
                                 rk.d_tc,
                                 f2,
                                 static_cast<U32>(f2) * 64U,
                                 acfg.is_v73_wire() ? rk.cand_feat_d : nullptr,
                                 acfg.is_v73_wire() ? rk.fork_cand_feat_c : nullptr}
                            );
                            ck(cudaGetLastError(), "ddp fk compact");
                            ck(cudaMemcpyAsync(
                                   rk.h_tc,
                                   rk.d_tc,
                                   2U * sizeof(U32),
                                   cudaMemcpyDeviceToHost,
                                   rk.stream
                               ),
                               "ddp fk tc");
                            ck(cudaStreamSynchronize(rk.stream), "ddp fk tc sync");
                            ftc = static_cast<int>(
                                std::min<U32>(rk.h_tc[0], static_cast<U32>(f2) * 64U)
                            );
                            fev = std::min<int>(ev_stride, static_cast<int>(rk.h_tc[1]));
                            if (ftc <= 0) {
                                break;
                            }
                        }
                        V72ForwardInput fin_f{};
                        fin_f.batch = f2;
                        fin_f.total_cands = ftc;
                        fin_f.tokens_bf16 = reinterpret_cast<const Bf16*>(rk.boot_pub);
                        if (acfg.is_v73_wire()) {
                            fin_f.tok_ext_bf16 = reinterpret_cast<const Bf16*>(rk.boot_tok_ext);
                            fin_f.cand_feat_bf16 =
                                reinterpret_cast<const Bf16*>(rk.fork_cand_feat_c);
                        }
                        fin_f.desc_i8 = rk.fork_desc_c;
                        fin_f.offsets = rk.fork_offs;
                        fin_f.legal_count = rk.fork_lc;
                        fin_f.events_u32 =
                            (acfg.enable_event_gru && fev > 0) ? rk.boot_ev : nullptr;
                        fin_f.event_lens =
                            (acfg.enable_event_gru && fev > 0) ? rk.boot_evl : nullptr;
                        fin_f.event_seq_len = acfg.enable_event_gru ? fev : 0;
                        fin_f.event_stride = acfg.enable_event_gru ? ev_stride : 0;
                        fin_f.skip_value_head = true;
                        fin_f.skip_belief_heads = true;
                        fin_f.skip_q_pub_head = true;
                        V72ForwardOutput fout_f{};
                        v72_model_forward(rk.actor_ema, rk.ws_a, fin_f, fout_f, false, rk.stream);
                        launch_v72_logsoftmax_sample(
                            {f2, 0.0F, 0ULL},
                            {fout_f.action_logits,
                             rk.fork_desc_c,
                             rk.fork_offs,
                             rk.fork_lc,
                             nullptr,
                             nullptr,
                             rk.fork_actions_2f,
                             nullptr,
                             nullptr},
                            rk.stream
                        );
                    }
                    rk.fork_batch->step_cohort_async(rk.fork_actions_2f, rk.stream, true);
                    rk.fork_batch
                        ->extract_lane_rollout_meta_async(rk.fork_meta_post, f2, rk.stream);
                    launch_v72_fork_step_accum(
                        {rk.fork_meta_pre,
                         rk.fork_meta_post,
                         rk.fork_root_seat,
                         rk.fork_done_2f,
                         rk.fork_acc_r_2f,
                         rk.fork_steps_2f,
                         rk.fork_term_rk4_2f,
                         num_forks,
                         gpow,
                         cfg.uma_lambda,
                         cfg.utility_mode,
                         cfg.score_shaping_weight,
                         cfg.multi_lambda ? rk.lane_lambda : nullptr,
                         rk.fork_src_lane},
                        rk.stream
                    );
                    gpow *= eff_gamma;
                }
                mahcu::PacketV72DenseViews fpv{};
                fpv.tok_v71_bf16 = rk.tok71;
                fpv.desc_i8 = rk.desc_d;
                fpv.tok_v72_pub_bf16 = rk.boot_pub;
                fpv.tok_v72_priv_bf16 = rk.boot_priv;
                fpv.events_u32 = qcfg.enable_event_gru ? rk.boot_ev : nullptr;
                fpv.event_lens = qcfg.enable_event_gru ? rk.boot_evl : nullptr;
                if (qcfg.is_v73_wire()) {
                    fpv.tok_ext_bf16 = rk.boot_tok_ext;
                }
                fpv.max_events = ev_stride;
                fpv.enable_s3_equiv = qcfg.enable_s3_equiv;
                rk.fork_batch->encode_packet_v72_dense_async(fpv, rk.stream);
                if (cfg.multi_lambda && rk.lane_lid != nullptr && rk.lane_lambda != nullptr) {
                    v72_ddp_stamp_lambda_kernel<<<
                        static_cast<unsigned int>((f2 + 255) / 256),
                        256U,
                        0U,
                        rk.stream>>>(
                        {nullptr,
                         rk.boot_priv,
                         rk.lane_lid,
                         rk.lane_lambda,
                         f2,
                         rk.fork_src_lane,
                         num_forks,
                         B}
                    );
                    ck(cudaGetLastError(), "ddp fkb stamp lambda");
                }
                V72ForwardInput fin_fb{};
                fin_fb.batch = f2;
                fin_fb.total_cands = 0;
                fin_fb.tokens_bf16 = reinterpret_cast<const Bf16*>(rk.boot_priv);
                if (qcfg.is_v73_wire()) {
                    fin_fb.tok_ext_bf16 = reinterpret_cast<const Bf16*>(rk.boot_tok_ext);
                }
                fin_fb.events_u32 = qcfg.enable_event_gru ? rk.boot_ev : nullptr;
                fin_fb.event_lens = qcfg.enable_event_gru ? rk.boot_evl : nullptr;
                fin_fb.event_seq_len = qcfg.enable_event_gru ? ev_stride : 0;
                fin_fb.event_stride = qcfg.enable_event_gru ? ev_stride : 0;
                fin_fb.skip_belief_heads = true;
                fin_fb.q_payoff = payoff_vec;
                V72ForwardOutput fout_fb{};
                v72_model_forward(rk.privq_ema, rk.ws_q, fin_fb, fout_fb, false, rk.stream);
                launch_v72_extract_cur_player(rk.fork_meta_post, rk.fork_cur_p, f2, rk.stream);
                launch_v72_extract_boot_rank4_probs(
                    f2,
                    fout_fb.rank4_logits,
                    rk.fork_cur_p,
                    rk.fork_boot_rk4,
                    rk.stream
                );
                launch_v72_fork_finalize_returns(
                    {rk.fork_root_seat,
                     rk.fork_done_2f,
                     rk.fork_acc_r_2f,
                     rk.fork_steps_2f,
                     rk.fork_term_rk4_2f,
                     rk.fork_boot_rk4,
                     rk.fork_g_a,
                     rk.fork_g_b,
                     rk.fork_rk4_a,
                     rk.fork_rk4_b,
                     num_forks,
                     eff_gamma,
                     cfg.uma_lambda,
                     cfg.utility_mode,
                     cfg.multi_lambda ? rk.lane_lambda : nullptr,
                     rk.fork_src_lane},
                    rk.stream
                );
                const bool has_reg_fk = (regret_active && rk.fork_d_a != nullptr);
                if (has_reg_fk) {
                    launch_v72_fork_extract_regret(
                        {rk.offs,
                         rk.lc,
                         rk.ch,
                         rk.regret_priv,
                         rk.fork_src_lane,
                         rk.fork_src_t,
                         rk.fork_valid,
                         rk.fork_alt_idx,
                         rk.fork_d_a,
                         rk.fork_d_b,
                         num_forks,
                         B,
                         cap_cands},
                        rk.stream
                    );
                }
                if (all_gh200) {
                    const Sz nfu = static_cast<Sz>(num_forks);
                    std::uint8_t* p_fv = rk.gh_fork_u8_pin;
                    std::uint8_t* p_fu = rk.gh_fork_u8_pin + nfu;
                    float* p_ga = rk.gh_fork_f32_pin;
                    float* p_gb = rk.gh_fork_f32_pin + nfu;
                    float* p_ca = rk.gh_fork_f32_pin + 2U * nfu;
                    float* p_cb = rk.gh_fork_f32_pin + 3U * nfu;
                    float* p_da = rk.gh_fork_f32_pin + 4U * nfu;
                    float* p_db = rk.gh_fork_f32_pin + 5U * nfu;
                    ck(cudaMemcpyAsync(p_fv, rk.fork_valid, nfu, cudaMemcpyDeviceToHost, rk.stream),
                       "ddp fk v");
                    ck(cudaMemcpyAsync(
                           p_fu,
                           rk.fork_is_unif,
                           nfu,
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "ddp fk u");
                    ck(cudaMemcpyAsync(
                           p_ga,
                           rk.fork_g_a,
                           nfu * 4U,
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "ddp fk ga");
                    ck(cudaMemcpyAsync(
                           p_gb,
                           rk.fork_g_b,
                           nfu * 4U,
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "ddp fk gb");
                    ck(cudaMemcpyAsync(
                           p_ca,
                           rk.fork_c_a,
                           nfu * 4U,
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "ddp fk ca");
                    ck(cudaMemcpyAsync(
                           p_cb,
                           rk.fork_c_b,
                           nfu * 4U,
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "ddp fk cb");
                    if (has_reg_fk) {
                        ck(cudaMemcpyAsync(
                               p_da,
                               rk.fork_d_a,
                               nfu * 4U,
                               cudaMemcpyDeviceToHost,
                               rk.stream
                           ),
                           "ddp fk da");
                        ck(cudaMemcpyAsync(
                               p_db,
                               rk.fork_d_b,
                               nfu * 4U,
                               cudaMemcpyDeviceToHost,
                               rk.stream
                           ),
                           "ddp fk db");
                    }
                    ck(cudaEventRecord(rk.gh_fork_ev, rk.stream), "ddp gh fk ev");
                    rk.gh_fork_pending = true;
                    rk.gh_fork_has_regret = has_reg_fk;
                } else {
                    std::vector<std::uint8_t> h_fv(static_cast<Sz>(num_forks), 0U);
                    std::vector<std::uint8_t> h_fu(static_cast<Sz>(num_forks), 0U);
                    std::vector<float> h_ga(static_cast<Sz>(num_forks), 0.0F);
                    std::vector<float> h_gb(static_cast<Sz>(num_forks), 0.0F);
                    std::vector<float> h_ca(static_cast<Sz>(num_forks), 0.0F);
                    std::vector<float> h_cb(static_cast<Sz>(num_forks), 0.0F);
                    std::vector<float> h_da;
                    std::vector<float> h_db;
                    if (has_reg_fk) {
                        h_da.assign(static_cast<Sz>(num_forks), 0.0F);
                        h_db.assign(static_cast<Sz>(num_forks), 0.0F);
                    }
                    ck(cudaMemcpyAsync(
                           h_fv.data(),
                           rk.fork_valid,
                           static_cast<Sz>(num_forks),
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "ddp fk v");
                    ck(cudaMemcpyAsync(
                           h_fu.data(),
                           rk.fork_is_unif,
                           static_cast<Sz>(num_forks),
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "ddp fk u");
                    ck(cudaMemcpyAsync(
                           h_ga.data(),
                           rk.fork_g_a,
                           static_cast<Sz>(num_forks) * 4U,
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "ddp fk ga");
                    ck(cudaMemcpyAsync(
                           h_gb.data(),
                           rk.fork_g_b,
                           static_cast<Sz>(num_forks) * 4U,
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "ddp fk gb");
                    ck(cudaMemcpyAsync(
                           h_ca.data(),
                           rk.fork_c_a,
                           static_cast<Sz>(num_forks) * 4U,
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "ddp fk ca");
                    ck(cudaMemcpyAsync(
                           h_cb.data(),
                           rk.fork_c_b,
                           static_cast<Sz>(num_forks) * 4U,
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "ddp fk cb");
                    if (has_reg_fk) {
                        ck(cudaMemcpyAsync(
                               h_da.data(),
                               rk.fork_d_a,
                               static_cast<Sz>(num_forks) * 4U,
                               cudaMemcpyDeviceToHost,
                               rk.stream
                           ),
                           "ddp fk da");
                        ck(cudaMemcpyAsync(
                               h_db.data(),
                               rk.fork_d_b,
                               static_cast<Sz>(num_forks) * 4U,
                               cudaMemcpyDeviceToHost,
                               rk.stream
                           ),
                           "ddp fk db");
                    }
                    ck(cudaStreamSynchronize(rk.stream), "ddp fk sync");
                    for (int fi = 0; fi < num_forks; ++fi) {
                        if (h_fv[static_cast<Sz>(fi)] == 0U) {
                            continue;
                        }
                        const double dg = static_cast<double>(
                            h_gb[static_cast<Sz>(fi)] - h_ga[static_cast<Sz>(fi)]
                        );
                        const double dc = static_cast<double>(
                            h_cb[static_cast<Sz>(fi)] - h_ca[static_cast<Sz>(fi)]
                        );
                        const bool sign_ok = (dg >= 0.0 && dc >= 0.0) || (dg < 0.0 && dc < 0.0);
                        const double dd = (has_reg_fk && !h_da.empty())
                            ? static_cast<double>(
                                  h_db[static_cast<Sz>(fi)] - h_da[static_cast<Sz>(fi)]
                              )
                            : 0.0;
                        const bool d_sign_ok = (dg >= 0.0 && dd >= 0.0) || (dg < 0.0 && dd < 0.0);
                        rk.regret_mse_sum += (dd - dg) * (dd - dg);
                        if (h_fu[static_cast<Sz>(fi)] != 0U) {
                            ++rk.fork_u_valid;
                            rk.fork_s_xy += dg * dc;
                            rk.fork_s_xx += dc * dc;
                            if (sign_ok) {
                                ++rk.fork_u_sign_ok;
                            }
                            rk.regret_s_xy += dg * dd;
                            rk.regret_s_xx += dd * dd;
                            if (d_sign_ok) {
                                ++rk.regret_u_sign_ok;
                            }
                            if (has_reg_fk && !h_da.empty()) {
                                rk.regret_u_dd.push_back(dd);
                                rk.regret_u_dg.push_back(dg);
                            }
                        } else {
                            ++rk.fork_s_valid;
                            if (sign_ok) {
                                ++rk.fork_s_sign_ok;
                            }
                            if (d_sign_ok) {
                                ++rk.regret_s_sign_ok;
                            }
                        }
                    }
                }
                if (r == 0) {
                    fork_ms += std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - t_fk0
                    )
                                   .count();
                }
            }
            auto run_ddp_ref_sweep = [&](const V72ModelParams& ref_m, float* dst_lp) {
                for (int t = 0; t < T;) {
                    const Sz tu = static_cast<Sz>(t);
                    const int tc0 = rk.tc_t[tu];
                    if (tc0 <= 0) {
                        ++t;
                        continue;
                    }
                    const bool can_pair = rk.pack2_enabled && (t + 1 < T) &&
                        (rk.tc_t[tu + 1U] > 0) &&
                        (tc0 + rk.tc_t[tu + 1U] <= static_cast<int>(2U * cap_cands));
                    if (can_pair) {
                        const int tc1 = rk.tc_t[tu + 1U];
                        const int tc_eff = tc0 + tc1;
                        const int b_eff = 2 * B;
                        const int max_ev = std::max(rk.ev_t[tu], rk.ev_t[tu + 1U]);
                        gh200::launch_v72_gh200_pack_pair_offsets(
                            {B, static_cast<U32>(tc0)},
                            {rk.offs + tu * b, rk.offs + (tu + 1U) * b, rk.pack_offsets},
                            rk.stream
                        );
                        gh200::launch_v72_gh200_pack_pair_cands(
                            {static_cast<U32>(tc0), static_cast<U32>(tc1)},
                            {rk.desc_c + tu * cc * 16U,
                             rk.desc_c + (tu + 1U) * cc * 16U,
                             rk.pack_desc,
                             nullptr,
                             nullptr,
                             nullptr,
                             nullptr,
                             nullptr,
                             nullptr,
                             nullptr,
                             nullptr,
                             nullptr,
                             nullptr,
                             nullptr,
                             nullptr},
                            rk.stream
                        );
                        if (acfg.is_v73_wire() && rk.pack_cand_feat != nullptr) {
                            constexpr Sz kCfCols = static_cast<Sz>(kV73CandFeatCols);
                            ck(cudaMemcpyAsync(
                                   rk.pack_cand_feat,
                                   rk.cand_feat_c + tu * cc * kCfCols,
                                   static_cast<Sz>(tc0) * kCfCols * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToDevice,
                                   rk.stream
                               ),
                               "ddp pack rcf0");
                            ck(cudaMemcpyAsync(
                                   rk.pack_cand_feat + static_cast<Sz>(tc0) * kCfCols,
                                   rk.cand_feat_c + (tu + 1U) * cc * kCfCols,
                                   static_cast<Sz>(tc1) * kCfCols * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToDevice,
                                   rk.stream
                               ),
                               "ddp pack rcf1");
                        }
                        V72ForwardInput fin_r{};
                        fin_r.batch = b_eff;
                        fin_r.total_cands = tc_eff;
                        fin_r.tokens_bf16 = reinterpret_cast<const Bf16*>(
                            rk.tok_pub + tu * b * static_cast<Sz>(kV72PublicWireFloats)
                        );
                        if (acfg.is_v73_wire()) {
                            fin_r.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                                rk.tok_ext + tu * b * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                            );
                            fin_r.cand_feat_bf16 = reinterpret_cast<const Bf16*>(rk.pack_cand_feat);
                        }
                        fin_r.desc_i8 = rk.pack_desc;
                        fin_r.offsets = rk.pack_offsets;
                        fin_r.legal_count = rk.lc + tu * b;
                        fin_r.events_u32 = (acfg.enable_event_gru && max_ev > 0)
                            ? (rk.ev_u32 + tu * b * ev_s)
                            : nullptr;
                        fin_r.event_lens =
                            (acfg.enable_event_gru && max_ev > 0) ? (rk.evl + tu * b) : nullptr;
                        fin_r.event_seq_len = acfg.enable_event_gru ? max_ev : 0;
                        fin_r.event_stride = acfg.enable_event_gru ? ev_stride : 0;
                        fin_r.skip_value_head = true;
                        fin_r.skip_belief_heads = true;
                        fin_r.skip_q_pub_head = true;
                        V72ForwardOutput fout_r{};
                        v72_model_forward(ref_m, rk.ws_a, fin_r, fout_r, false, rk.stream);
                        launch_v72_logsoftmax_sample(
                            {b_eff, 0.0F, 0ULL},
                            {fout_r.action_logits,
                             nullptr,
                             fin_r.offsets,
                             fin_r.legal_count,
                             rk.pack_tmp_lp,
                             nullptr,
                             nullptr,
                             nullptr,
                             nullptr},
                            rk.stream
                        );
                        gh200::launch_v72_gh200_unpack_pair_f32(
                            {static_cast<U32>(tc0), static_cast<U32>(tc1)},
                            rk.pack_tmp_lp,
                            dst_lp + tu * cc,
                            dst_lp + (tu + 1U) * cc,
                            rk.stream
                        );
                        t += 2;
                    } else {
                        const int max_ev = rk.ev_t[tu];
                        V72ForwardInput fin_r{};
                        fin_r.batch = B;
                        fin_r.total_cands = tc0;
                        fin_r.tokens_bf16 = reinterpret_cast<const Bf16*>(
                            rk.tok_pub + tu * b * static_cast<Sz>(kV72PublicWireFloats)
                        );
                        if (acfg.is_v73_wire()) {
                            fin_r.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                                rk.tok_ext + tu * b * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                            );
                            fin_r.cand_feat_bf16 = reinterpret_cast<const Bf16*>(
                                rk.cand_feat_c + tu * cc * static_cast<Sz>(kV73CandFeatCols)
                            );
                        }
                        fin_r.desc_i8 = rk.desc_c + tu * cc * 16U;
                        fin_r.offsets = rk.offs + tu * b;
                        fin_r.legal_count = rk.lc + tu * b;
                        fin_r.events_u32 = (acfg.enable_event_gru && max_ev > 0)
                            ? (rk.ev_u32 + tu * b * ev_s)
                            : nullptr;
                        fin_r.event_lens =
                            (acfg.enable_event_gru && max_ev > 0) ? (rk.evl + tu * b) : nullptr;
                        fin_r.event_seq_len = acfg.enable_event_gru ? max_ev : 0;
                        fin_r.event_stride = acfg.enable_event_gru ? ev_stride : 0;
                        fin_r.skip_value_head = true;
                        fin_r.skip_belief_heads = true;
                        fin_r.skip_q_pub_head = true;
                        V72ForwardOutput fout_r{};
                        v72_model_forward(ref_m, rk.ws_a, fin_r, fout_r, false, rk.stream);
                        launch_v72_logsoftmax_sample(
                            {B, 0.0F, 0ULL},
                            {fout_r.action_logits,
                             nullptr,
                             fin_r.offsets,
                             fin_r.legal_count,
                             dst_lp + tu * cc,
                             nullptr,
                             nullptr,
                             nullptr,
                             nullptr},
                            rk.stream
                        );
                        ++t;
                    }
                }
            };
            if (!critic_only) {
                run_ddp_ref_sweep(rk.actor_ema, rk.ema_lp);
                if (want_bc_fwd) {
                    run_ddp_ref_sweep(rk.actor_bc, rk.bc_lp);
                }
            }
            // Post-horizon PrivQCritic EMA forward -> exact 4-seat truncation bootstrap
            // (VR-1C unify_trunc_head evaluates Q_scorer V_exp at t=T to eliminate head mismatch!)
            rk.batch->extract_lane_rollout_meta_async(rk.m_post, B, rk.stream);
            const bool eff_unify_trunc = cfg.unify_trunc_head && cfg.use_q_boost;
            bool used_unif_boot = false;
            {
                const bool boot_any_eg = acfg.enable_event_gru || qcfg.enable_event_gru;
                mahcu::PacketV72DenseViews bpv{};
                bpv.tok_v71_bf16 = rk.tok71;
                bpv.desc_i8 = rk.desc_d;
                bpv.tok_v72_pub_bf16 = rk.boot_pub;
                bpv.tok_v72_priv_bf16 = rk.boot_priv;
                bpv.events_u32 = boot_any_eg ? rk.boot_ev : nullptr;
                bpv.event_lens = boot_any_eg ? rk.boot_evl : nullptr;
                const bool gh200_boot_early = (rk.use_gh200 && eff_unify_trunc);
                if (is_v73) {
                    bpv.tok_ext_bf16 = rk.boot_tok_ext;
                    bpv.cand_feat_bf16 = eff_unify_trunc
                        ? (gh200_boot_early ? rk.boot_cand_feat_c : rk.cand_feat_d)
                        : nullptr;
                }
                bpv.max_events = ev_stride;
                bpv.enable_s3_equiv = acfg.enable_s3_equiv || qcfg.enable_s3_equiv;
                if (gh200_boot_early) {
                    bpv.compact_desc_i8 = rk.boot_desc_c;
                    bpv.compact_offsets = rk.boot_offs;
                    bpv.compact_lc = rk.boot_lc;
                    bpv.d_tc2_out = rk.d_tc;
                    bpv.h_tc2_pinned = rk.h_tc;
                    bpv.tc2_ready_event = rk.gh_tc_ev;
                    bpv.compact_cap_cands = cap_cands;
                }
                rk.batch->encode_packet_v72_dense_async(bpv, rk.stream);
                if (cfg.multi_lambda && rk.lane_lid != nullptr && rk.lane_lambda != nullptr) {
                    v72_ddp_stamp_lambda_kernel<<<
                        static_cast<unsigned int>((B + 255) / 256),
                        256U,
                        0U,
                        rk.stream>>>({rk.boot_pub, rk.boot_priv, rk.lane_lid, rk.lane_lambda, B});
                    ck(cudaGetLastError(), "ddp boot stamp lambda");
                }
                int boot_tc = 0;
                int boot_ev = boot_any_eg ? ev_stride : 0;
                if (eff_unify_trunc) {
                    if (gh200_boot_early) {
                        ck(cudaEventSynchronize(rk.gh_tc_ev), "ddp gh boot sync");
                    } else {
                        ck(cudaMemsetAsync(rk.d_tc, 0, 2U * sizeof(U32), rk.stream),
                           "ddp boot ztc");
                        v72_ddp_compact_desc_kernel<<<
                            static_cast<unsigned int>((B + 3) / 4),
                            128U,
                            0U,
                            rk.stream>>>(
                            {rk.desc_d,
                             boot_any_eg ? rk.boot_evl : nullptr,
                             rk.boot_desc_c,
                             rk.boot_offs,
                             rk.boot_lc,
                             rk.d_tc,
                             B,
                             cap_cands,
                             is_v73 ? rk.cand_feat_d : nullptr,
                             is_v73 ? rk.boot_cand_feat_c : nullptr}
                        );
                        ck(cudaGetLastError(), "ddp boot compact");
                        ck(cudaMemcpyAsync(
                               rk.h_tc,
                               rk.d_tc,
                               2U * sizeof(U32),
                               cudaMemcpyDeviceToHost,
                               rk.stream
                           ),
                           "ddp boot d2h");
                        ck(cudaStreamSynchronize(rk.stream), "ddp boot sync");
                    }
                    boot_tc = static_cast<int>(std::min<U32>(rk.h_tc[0], cap_cands));
                    boot_ev = std::min<int>(ev_stride, static_cast<int>(rk.h_tc[1]));
                }
                if (eff_unify_trunc && boot_tc > 0) {
                    V72ForwardInput fin_ba{};
                    fin_ba.batch = B;
                    fin_ba.total_cands = boot_tc;
                    fin_ba.tokens_bf16 = reinterpret_cast<const Bf16*>(rk.boot_pub);
                    if (acfg.is_v73_wire()) {
                        fin_ba.tok_ext_bf16 = reinterpret_cast<const Bf16*>(rk.boot_tok_ext);
                        fin_ba.cand_feat_bf16 = reinterpret_cast<const Bf16*>(rk.boot_cand_feat_c);
                    }
                    fin_ba.desc_i8 = rk.boot_desc_c;
                    fin_ba.offsets = rk.boot_offs;
                    fin_ba.legal_count = rk.boot_lc;
                    fin_ba.events_u32 =
                        (acfg.enable_event_gru && boot_ev > 0) ? rk.boot_ev : nullptr;
                    fin_ba.event_lens =
                        (acfg.enable_event_gru && boot_ev > 0) ? rk.boot_evl : nullptr;
                    fin_ba.event_seq_len = acfg.enable_event_gru ? boot_ev : 0;
                    fin_ba.event_stride = acfg.enable_event_gru ? ev_stride : 0;
                    fin_ba.skip_value_head = true;
                    fin_ba.skip_belief_heads = true;
                    fin_ba.skip_q_pub_head = true;
                    if (has_league && rk.use_league_slice) {
                        RlLeagueSlicePackArgs lpa{};
                        lpa.desc_compact_in = rk.boot_desc_c;
                        lpa.cand_feat_in = acfg.is_v73_wire() ? rk.boot_cand_feat_c : nullptr;
                        lpa.offsets_in = rk.boot_offs;
                        lpa.lc_in = rk.boot_lc;
                        lpa.opp_desc_out = rk.opp_desc_c;
                        lpa.opp_cand_feat_out = acfg.is_v73_wire() ? rk.opp_cand_feat_c : nullptr;
                        lpa.opp_offsets_out = rk.opp_offsets;
                        lpa.d_tc_opp_out = rk.d_tc_opp;
                        lpa.slice_start = rk.league_slice_start;
                        lpa.slice_len = rk.league_slice_len;
                        lpa.opp_cap_cands = rk.opp_cap_cands;
                        launch_v72_league_slice_pack_cands(lpa, rk.stream);
                        ck(cudaMemcpyAsync(
                               rk.h_tc_opp_pin,
                               rk.d_tc_opp,
                               sizeof(U32),
                               cudaMemcpyDeviceToHost,
                               rk.stream
                           ),
                           "ddp boot d2h tc_opp");
                        ck(cudaEventRecord(rk.league_tc_ev, rk.stream),
                           "ddp boot rec league_tc_ev");
                    }
                    V72ForwardOutput fout_ba{};
                    v72_model_forward(rk.actor, rk.ws_a, fin_ba, fout_ba, false, rk.stream);
                    launch_v72_logsoftmax_sample(
                        {B, inv_tau, 0ULL},
                        {fout_ba.action_logits,
                         nullptr,
                         rk.boot_offs,
                         rk.boot_lc,
                         rk.boot_beh_lp,
                         nullptr,
                         nullptr,
                         nullptr,
                         nullptr},
                        rk.stream
                    );
                    if (has_league) {
                        const int n_lm = static_cast<int>(rk.league_models.size());
                        if (rk.use_league_slice) {
                            ck(cudaEventSynchronize(rk.league_tc_ev), "ddp boot sync league_tc_ev");
                            const int tc_opp =
                                static_cast<int>(std::min<U32>(*rk.h_tc_opp_pin, rk.opp_cap_cands));
                            if (tc_opp > 0) {
                                const V72ForwardInput fin_bo = make_ddp_league_slice_fwd_input(
                                    fin_ba,
                                    rk.league_slice_start,
                                    rk.league_slice_len,
                                    tc_opp,
                                    ev_s,
                                    rk.opp_desc_c,
                                    rk.opp_cand_feat_c,
                                    rk.opp_offsets,
                                    acfg.is_v73_wire()
                                );
                                for (int m = 0; m < n_lm; ++m) {
                                    V72ForwardOutput fout_lg{};
                                    v72_model_forward(
                                        *rk.league_models[static_cast<Sz>(m)],
                                        *rk.ws_league,
                                        fin_bo,
                                        fout_lg,
                                        false,
                                        rk.stream
                                    );
                                    launch_v72_logsoftmax_sample(
                                        {rk.league_slice_len, inv_tau, 0ULL},
                                        {fout_lg.action_logits,
                                         nullptr,
                                         rk.opp_offsets,
                                         rk.boot_lc + static_cast<Sz>(rk.league_slice_start),
                                         rk.opp_lp_tmp,
                                         nullptr,
                                         nullptr,
                                         nullptr,
                                         nullptr},
                                        rk.stream
                                    );
                                    launch_v72_ddp_league_merge_slice(
                                        {rk.m_post,
                                         rk.opp_seat_model,
                                         rk.boot_offs,
                                         rk.boot_lc,
                                         rk.boot_beh_lp,
                                         rk.opp_lp_tmp,
                                         nullptr,
                                         nullptr,
                                         nullptr,
                                         nullptr,
                                         rk.boot_beh_lp,
                                         nullptr,
                                         B,
                                         m,
                                         m},
                                        rk.opp_offsets,
                                        rk.league_slice_start,
                                        rk.stream
                                    );
                                }
                            }
                        } else {
                            for (int m = 0; m < n_lm; ++m) {
                                V72ForwardOutput fout_lg{};
                                v72_model_forward(
                                    *rk.league_models[static_cast<Sz>(m)],
                                    *rk.ws_league,
                                    fin_ba,
                                    fout_lg,
                                    false,
                                    rk.stream
                                );
                                launch_v72_logsoftmax_sample(
                                    {B, inv_tau, 0ULL},
                                    {fout_lg.action_logits,
                                     nullptr,
                                     rk.boot_offs,
                                     rk.boot_lc,
                                     rk.opp_lp_tmp,
                                     nullptr,
                                     nullptr,
                                     nullptr,
                                     nullptr},
                                    rk.stream
                                );
                                launch_v72_ddp_league_merge_slice(
                                    {rk.m_post,
                                     rk.opp_seat_model,
                                     rk.boot_offs,
                                     rk.boot_lc,
                                     rk.boot_beh_lp,
                                     rk.opp_lp_tmp,
                                     nullptr,
                                     nullptr,
                                     nullptr,
                                     nullptr,
                                     rk.boot_beh_lp,
                                     nullptr,
                                     B,
                                     m,
                                     m},
                                    nullptr,
                                    0,
                                    rk.stream
                                );
                            }
                        }
                    }
                }
                V72ForwardInput fin_b{};
                fin_b.batch = B;
                fin_b.total_cands = (eff_unify_trunc && boot_tc > 0) ? boot_tc : 0;
                fin_b.tokens_bf16 = reinterpret_cast<const Bf16*>(rk.boot_priv);
                if (qcfg.is_v73_wire()) {
                    fin_b.tok_ext_bf16 = reinterpret_cast<const Bf16*>(rk.boot_tok_ext);
                    fin_b.cand_feat_bf16 = (eff_unify_trunc && boot_tc > 0)
                        ? reinterpret_cast<const Bf16*>(rk.boot_cand_feat_c)
                        : nullptr;
                }
                fin_b.desc_i8 = (eff_unify_trunc && boot_tc > 0) ? rk.boot_desc_c : nullptr;
                fin_b.offsets = (eff_unify_trunc && boot_tc > 0) ? rk.boot_offs : nullptr;
                fin_b.legal_count = (eff_unify_trunc && boot_tc > 0) ? rk.boot_lc : nullptr;
                fin_b.events_u32 = qcfg.enable_event_gru ? rk.boot_ev : nullptr;
                fin_b.event_lens = qcfg.enable_event_gru ? rk.boot_evl : nullptr;
                fin_b.event_seq_len =
                    qcfg.enable_event_gru ? (eff_unify_trunc ? boot_ev : ev_stride) : 0;
                fin_b.event_stride = qcfg.enable_event_gru ? ev_stride : 0;
                fin_b.skip_belief_heads = true;
                fin_b.q_payoff = payoff_vec;
                if constexpr (requires { fin_b.q_lane_lambda_opt; }) {
                    fin_b.q_lane_lambda_opt = cfg.multi_lambda ? rk.lane_lambda : nullptr;
                    fin_b.q_utility_mode = cfg.utility_mode;
                }
                V72ForwardOutput fout_b{};
                v72_model_forward(rk.privq_ema, rk.ws_q, fin_b, fout_b, false, rk.stream);
                v72_ddp_extract_cur_player_kernel<<<
                    static_cast<unsigned int>((B + 255) / 256),
                    256U,
                    0U,
                    rk.stream>>>(rk.m_post, rk.boot_cur_p, B);
                ck(cudaGetLastError(), "ddp extract cur player");
                launch_v72_extract_boot_rank4_probs(
                    B,
                    fout_b.rank4_logits,
                    rk.boot_cur_p,
                    rk.boot_rk4_abs,
                    rk.stream
                );
                if (eff_unify_trunc && boot_tc > 0 && fout_b.action_logits != nullptr) {
                    launch_v72_compute_boot_v_exp4(
                        {rk.boot_offs,
                         rk.boot_lc,
                         rk.boot_cur_p,
                         rk.boot_beh_lp,
                         fout_b.action_logits,
                         nullptr,  // Keep non-acting seats on trained V_state (avoids cold-start w_q_rank4_opp==0 corruption)
                         rk.boot_rk4_abs,
                         cfg.multi_lambda ? rk.lane_lambda : nullptr,
                         rk.boot_v_exp_abs,
                         B,
                         cfg.uma_lambda,
                         cfg.utility_mode},
                        rk.stream
                    );
                    used_unif_boot = true;
                }
            }
            if (cfg.imag_deal_m > 0 && rk.imag_batch != nullptr && rk.imag_cap > 0) {
                if (rk.use_gh200) {
                    ck(cudaEventSynchronize(rk.gh_kd_cnt_ev), "ddp gh imag sync kd_cnt");
                } else {
                    ck(cudaMemcpyAsync(
                           rk.h_kd_cnt_pin,
                           rk.kd_cnt,
                           sizeof(U32),
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "ddp imag d2h cnt");
                    ck(cudaStreamSynchronize(rk.stream), "ddp imag sync cnt");
                }
                const int n_kd = std::min<int>(static_cast<int>(*rk.h_kd_cnt_pin), rk.imag_cap);
                rk.gen_imag_deal_n = n_kd;
                if (n_kd > 0) {
                    ck(cudaMemsetAsync(
                           rk.imag_v_sum,
                           0,
                           static_cast<Sz>(n_kd) * 4U * sizeof(float),
                           rk.stream
                       ),
                       "ddp imag zero sum");
                    mahcu::PacketV72DenseViews ipv{};
                    ipv.tok_v71_bf16 = rk.imag_tok71;
                    ipv.desc_i8 = rk.imag_desc_dense;
                    ipv.tok_v72_pub_bf16 = rk.imag_tok_pub;
                    ipv.tok_v72_priv_bf16 = rk.imag_tok_priv;
                    if (qcfg.is_v73_wire()) {
                        ipv.tok_ext_bf16 = rk.imag_tok_ext;
                    }
                    ipv.max_events = ev_stride;
                    ipv.enable_s3_equiv = qcfg.enable_s3_equiv;
                    const int chunk_max = std::max(1, std::min(rk.ws_q.max_batch, 2048));
                    auto eval_im = [&](bool is_real) {
                        rk.imag_batch->encode_packet_v72_dense_async(ipv, rk.stream, n_kd);
                        if (cfg.multi_lambda && rk.lane_lid != nullptr &&
                            rk.lane_lambda != nullptr) {
                            launch_v72_imag_deal_stamp_lambda(
                                {rk.imag_tok_priv, rk.kd_g, rk.lane_lid, rk.lane_lambda, n_kd},
                                rk.stream
                            );
                        }
                        for (int off = 0; off < n_kd; off += chunk_max) {
                            const int chunk = std::min(chunk_max, n_kd - off);
                            const int pad_b =
                                pick_imag_pad_batch_ddp(chunk, chunk_max, rk.imag_cap - off);
                            if (pad_b > chunk) {
                                const Sz pad_rows = static_cast<Sz>(pad_b - chunk);
                                const Sz tail_off = static_cast<Sz>(off + chunk);
                                ck(cudaMemsetAsync(
                                       rk.imag_tok_priv +
                                           tail_off * static_cast<Sz>(kV72PrivWireFloats),
                                       0,
                                       pad_rows * static_cast<Sz>(kV72PrivWireFloats) *
                                           sizeof(std::uint16_t),
                                       rk.stream
                                   ),
                                   "ddp imag zero pad tok_priv");
                                if (qcfg.is_v73_wire() && rk.imag_tok_ext != nullptr) {
                                    ck(cudaMemsetAsync(
                                           rk.imag_tok_ext +
                                               tail_off *
                                                   static_cast<Sz>(kV72SeqLen * kV73TokExtCols),
                                           0,
                                           pad_rows * static_cast<Sz>(kV72SeqLen * kV73TokExtCols) *
                                               sizeof(std::uint16_t),
                                           rk.stream
                                       ),
                                       "ddp imag zero pad tok_ext");
                                }
                            }
                            V72ForwardInput fin_im{};
                            fin_im.batch = pad_b;
                            fin_im.total_cands = 0;
                            fin_im.tokens_bf16 = reinterpret_cast<const Bf16*>(
                                rk.imag_tok_priv +
                                static_cast<Sz>(off) * static_cast<Sz>(kV72PrivWireFloats)
                            );
                            if (qcfg.is_v73_wire()) {
                                fin_im.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                                    rk.imag_tok_ext +
                                    static_cast<Sz>(off) *
                                        static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                                );
                            }
                            fin_im.events_u32 = nullptr;
                            fin_im.event_lens = nullptr;
                            fin_im.event_seq_len = 0;
                            fin_im.event_stride = 0;
                            fin_im.skip_value_head = false;
                            fin_im.skip_belief_heads = true;
                            fin_im.q_payoff = payoff_vec;
                            V72ForwardOutput fout_im{};
                            v72_model_forward(
                                rk.privq_ema,
                                rk.ws_q,
                                fin_im,
                                fout_im,
                                false,
                                rk.stream
                            );
                            launch_v72_imag_deal_accum_val(
                                {fout_im.rank4_logits,
                                 rk.kd_dealer,
                                 rk.kd_g,
                                 cfg.multi_lambda ? rk.lane_lambda : nullptr,
                                 rk.imag_v_real,
                                 rk.imag_v_sum,
                                 off,
                                 chunk,
                                 cfg.uma_lambda,
                                 cfg.utility_mode,
                                 is_real},
                                rk.stream
                            );
                        }
                    };
                    ++rk.rng;
                    eval_im(true);
                    for (int m = 1; m <= cfg.imag_deal_m; ++m) {
                        mahcu::imag_deal_reshuffle_async(
                            *rk.imag_batch,
                            {n_kd,
                             mahcu::mix_u64(rk.base_seed ^ 0x1A6DEA1ULL),
                             rk.rng,
                             static_cast<U32>(m),
                             rk.ecfg.rules.enable_ura_dora,
                             rk.ecfg.rules.enable_special_abortive_draw,
                             cfg.imag_deal_anti},
                            rk.stream
                        );
                        eval_im(false);
                    }
                    launch_v72_imag_deal_scatter_cv(
                        {rk.kd_t,
                         rk.kd_g,
                         rk.imag_v_real,
                         rk.imag_v_sum,
                         rk.chance_cv4,
                         n_kd,
                         B,
                         cfg.imag_deal_m,
                         eff_gamma,
                         rk.aivat_delta_ch,
                         rk.aivat_w_lag},
                        rk.stream
                    );
                }
            }
            launch_v72_gae_4seat_semimdp(
                {T,
                 B,
                 eff_gamma,
                 cfg.gae_lambda,
                 cfg.uma_lambda,
                 cfg.utility_mode,
                 cfg.use_q_boost,
                 qboost4_active,
                 cur_opp_cv_scale},
                {rk.actor_seat,
                 rk.valid_step,
                 rk.rew4,
                 rk.ds4_pts,
                 rk.term_done,
                 rk.kyoku_done,
                 rk.term_rk4_abs,
                 rk.ve,
                 rk.boot_rk4_abs,
                 cfg.multi_lambda ? rk.lane_lambda : nullptr,
                 rk.adv,
                 rk.ret,
                 rk.rk4_soft,
                 rk.hlg,
                 rk.hlg_mask,
                 cfg.use_q_boost ? rk.q_ch : nullptr,
                 rk.v_rk4_act,
                 used_unif_boot ? rk.boot_v_exp_abs : nullptr,
                 qboost4_active ? rk.v_exp4_rel : nullptr,
                 qboost4_active ? rk.q_ch4_rel : nullptr,
                 (cfg.aivat_in_rl || cfg.imag_deal_m > 0) ? rk.chance_cv4 : nullptr,
                 qboost4_active ? rk.adv_raw : nullptr,
                 qboost4_active ? rk.opp_cv_unit : nullptr,
                 rk.lc},
                rk.stream
            );
            if (qboost4_active && rk.cstar_opp_stats5 != nullptr) {
                ck(cudaMemsetAsync(rk.cstar_opp_stats5, 0, 5U * sizeof(double), rk.stream),
                   "ddp zcsopp");
                const int n_tb = T * B;
                const unsigned int blks =
                    static_cast<unsigned int>(std::min(64, (n_tb + 255) / 256));
                if (blks > 0U) {
                    v72_ddp_cstar_opp_stats_kernel<<<blks, 256U, 0U, rk.stream>>>(
                        {rk.adv_raw,
                         rk.opp_cv_unit,
                         rk.valid_step,
                         has_league ? rk.hero_mask : nullptr,
                         rk.cstar_opp_stats5,
                         n_tb}
                    );
                    ck(cudaGetLastError(), "ddp cstar_opp_stats");
                }
                ck(cudaMemcpyAsync(
                       rk.h_cstar_opp5,
                       rk.cstar_opp_stats5,
                       5U * sizeof(double),
                       cudaMemcpyDeviceToHost,
                       rk.stream
                   ),
                   "ddp d2h csopp");
                ck(cudaEventRecord(rk.cstar_opp_ev, rk.stream), "ddp rec csopp");
            }
        });
        session_decisions += static_cast<U64>(B) * static_cast<U64>(T) * static_cast<U64>(W);
        summary.total_decisions = base_decisions + session_decisions;
        if (all_gh200 && num_forks > 0) {
            const Sz nfu = static_cast<Sz>(num_forks);
            for (int r = 0; r < W; ++r) {
                auto& rk = *ranks[static_cast<Sz>(r)];
                if (!rk.gh_fork_pending) {
                    continue;
                }
                ck(cudaSetDevice(rk.dev), "ddp gh fk dev");
                ck(cudaEventSynchronize(rk.gh_fork_ev), "ddp gh fk ev sync");
                const std::uint8_t* h_fv = rk.gh_fork_u8_pin;
                const std::uint8_t* h_fu = rk.gh_fork_u8_pin + nfu;
                const float* h_ga = rk.gh_fork_f32_pin;
                const float* h_gb = rk.gh_fork_f32_pin + nfu;
                const float* h_ca = rk.gh_fork_f32_pin + 2U * nfu;
                const float* h_cb = rk.gh_fork_f32_pin + 3U * nfu;
                const float* h_da =
                    rk.gh_fork_has_regret ? (rk.gh_fork_f32_pin + 4U * nfu) : nullptr;
                const float* h_db =
                    rk.gh_fork_has_regret ? (rk.gh_fork_f32_pin + 5U * nfu) : nullptr;
                for (int fi = 0; fi < num_forks; ++fi) {
                    if (h_fv[static_cast<Sz>(fi)] == 0U) {
                        continue;
                    }
                    const double dg =
                        static_cast<double>(h_gb[static_cast<Sz>(fi)] - h_ga[static_cast<Sz>(fi)]);
                    const double dc =
                        static_cast<double>(h_cb[static_cast<Sz>(fi)] - h_ca[static_cast<Sz>(fi)]);
                    const bool sign_ok = (dg >= 0.0 && dc >= 0.0) || (dg < 0.0 && dc < 0.0);
                    const double dd = (rk.gh_fork_has_regret && h_da != nullptr)
                        ? static_cast<double>(h_db[static_cast<Sz>(fi)] - h_da[static_cast<Sz>(fi)])
                        : 0.0;
                    const bool d_sign_ok = (dg >= 0.0 && dd >= 0.0) || (dg < 0.0 && dd < 0.0);
                    rk.regret_mse_sum += (dd - dg) * (dd - dg);
                    if (h_fu[static_cast<Sz>(fi)] != 0U) {
                        ++rk.fork_u_valid;
                        rk.fork_s_xy += dg * dc;
                        rk.fork_s_xx += dc * dc;
                        if (sign_ok) {
                            ++rk.fork_u_sign_ok;
                        }
                        rk.regret_s_xy += dg * dd;
                        rk.regret_s_xx += dd * dd;
                        if (d_sign_ok) {
                            ++rk.regret_u_sign_ok;
                        }
                        if (rk.gh_fork_has_regret && h_da != nullptr) {
                            rk.regret_u_dd.push_back(dd);
                            rk.regret_u_dg.push_back(dg);
                        }
                    } else {
                        ++rk.fork_s_valid;
                        if (sign_ok) {
                            ++rk.fork_s_sign_ok;
                        }
                        if (d_sign_ok) {
                            ++rk.regret_s_sign_ok;
                        }
                    }
                }
                rk.gh_fork_pending = false;
            }
        }
        if (num_forks > 0) {
            double tot_xy = 0.0;
            double tot_xx = 0.0;
            int tot_u_valid = 0;
            int tot_u_sign_ok = 0;
            int tot_s_valid = 0;
            int tot_s_sign_ok = 0;
            double tot_d_xy = 0.0;
            double tot_d_xx = 0.0;
            double tot_d_mse = 0.0;
            int tot_du_sign_ok = 0;
            int tot_ds_sign_ok = 0;
            for (int r = 0; r < W; ++r) {
                tot_xy += ranks[static_cast<Sz>(r)]->fork_s_xy;
                tot_xx += ranks[static_cast<Sz>(r)]->fork_s_xx;
                tot_u_valid += ranks[static_cast<Sz>(r)]->fork_u_valid;
                tot_u_sign_ok += ranks[static_cast<Sz>(r)]->fork_u_sign_ok;
                tot_s_valid += ranks[static_cast<Sz>(r)]->fork_s_valid;
                tot_s_sign_ok += ranks[static_cast<Sz>(r)]->fork_s_sign_ok;
                tot_d_xy += ranks[static_cast<Sz>(r)]->regret_s_xy;
                tot_d_xx += ranks[static_cast<Sz>(r)]->regret_s_xx;
                tot_d_mse += ranks[static_cast<Sz>(r)]->regret_mse_sum;
                tot_du_sign_ok += ranks[static_cast<Sz>(r)]->regret_u_sign_ok;
                tot_ds_sign_ok += ranks[static_cast<Sz>(r)]->regret_s_sign_ok;
                const auto& r_dd = ranks[static_cast<Sz>(r)]->regret_u_dd;
                const auto& r_dg = ranks[static_cast<Sz>(r)]->regret_u_dg;
                for (Sz ui = 0U; ui < r_dd.size(); ++ui) {
                    regret_pool.push(r_dd[ui], r_dg[ui]);
                }
            }
            const int tot_valid = tot_u_valid + tot_s_valid;
            gen_fork_unif_valid = tot_u_valid;
            gen_fork_strat_valid = tot_s_valid;
            if (tot_valid > 0) {
                summary.fork_pairs_run += static_cast<U64>(tot_valid);
                gen_valid_forks_per_mdec = 1.0e6F * static_cast<float>(tot_valid) /
                    static_cast<float>(std::max(1, W * B * T));
                summary.last_valid_forks_per_mdec = gen_valid_forks_per_mdec;
                if (regret_active) {
                    gen_regret_pair_mse =
                        static_cast<float>(tot_d_mse / static_cast<double>(tot_valid));
                    summary.last_regret_pair_mse = gen_regret_pair_mse;
                }
            }
            if (tot_u_valid > 0) {
                const double mean_xx = tot_xx / static_cast<double>(tot_u_valid);
                const float sign_acc =
                    static_cast<float>(tot_u_sign_ok) / static_cast<float>(tot_u_valid);
                if (!has_fork_stats) {
                    ema_fork_sign = sign_acc;
                    has_fork_stats = true;
                } else {
                    ema_fork_sign = 0.85F * ema_fork_sign + 0.15F * sign_acc;
                }
                if (mean_xx > 1.0e-5) {
                    const float slope = static_cast<float>(std::clamp(tot_xy / tot_xx, -5.0, 5.0));
                    if (!has_fork_slope) {
                        ema_fork_slope = slope;
                        has_fork_slope = true;
                    } else {
                        ema_fork_slope = 0.85F * ema_fork_slope + 0.15F * slope;
                    }
                }
                summary.last_fork_gap_slope = ema_fork_slope;
                summary.last_fork_sign_acc = ema_fork_sign;
                if (regret_active) {
                    const float d_sacc =
                        static_cast<float>(tot_du_sign_ok) / static_cast<float>(tot_u_valid);
                    if (!has_regret_stats) {
                        ema_regret_sign = d_sacc;
                        has_regret_stats = true;
                    } else {
                        ema_regret_sign = 0.85F * ema_regret_sign + 0.15F * d_sacc;
                    }
                    if ((tot_d_xx / static_cast<double>(tot_u_valid)) > 1.0e-5) {
                        const float d_slp =
                            static_cast<float>(std::clamp(tot_d_xy / tot_d_xx, -5.0, 5.0));
                        if (!has_regret_slope) {
                            ema_regret_slope = d_slp;
                            has_regret_slope = true;
                        } else {
                            ema_regret_slope = 0.85F * ema_regret_slope + 0.15F * d_slp;
                        }
                    }
                    summary.last_regret_sign_acc = ema_regret_sign;
                    summary.last_regret_gap_slope = ema_regret_slope;
                    gen_regret_pool = regret_pool.compute();
                    summary.last_regret_pool_n = gen_regret_pool.n;
                    summary.last_regret_pred_rms = gen_regret_pool.pred_rms;
                    summary.last_regret_pool_slope = gen_regret_pool.slope;
                    summary.last_regret_pool_slope_se = gen_regret_pool.slope_se;
                    summary.last_regret_pool_corr = gen_regret_pool.corr;
                    summary.last_regret_pool_sign_acc = gen_regret_pool.sign_acc;
                }
            }
            if (tot_s_valid > 0) {
                const float s_acc =
                    static_cast<float>(tot_s_sign_ok) / static_cast<float>(tot_s_valid);
                if (!has_strat_fork_stats) {
                    ema_strat_fork_sign = s_acc;
                    has_strat_fork_stats = true;
                } else {
                    ema_strat_fork_sign = 0.85F * ema_strat_fork_sign + 0.15F * s_acc;
                }
                summary.last_strat_fork_sign_acc = ema_strat_fork_sign;
                if (regret_active) {
                    const float ds_acc =
                        static_cast<float>(tot_ds_sign_ok) / static_cast<float>(tot_s_valid);
                    if (!has_regret_strat_stats) {
                        ema_regret_strat_sign = ds_acc;
                        has_regret_strat_stats = true;
                    } else {
                        ema_regret_strat_sign = 0.85F * ema_regret_strat_sign + 0.15F * ds_acc;
                    }
                    summary.last_regret_strat_sign_acc = ema_regret_strat_sign;
                }
            }
        }
        const bool critic_calibrated = (num_forks > 0)
            ? (summary.fork_pairs_run >= 128ULL && has_fork_stats && has_fork_slope &&
               ema_fork_slope >= 0.25F && ema_fork_sign >= cfg.calib_min_sign)
            : true;
        // Unify DDP calibration schedule with single-GPU v72_rl_trainer.cu ({+0.02, -0.02, true}).
        if (critic_only) {
            live_alpha_q = 0.0F;
        } else if (cfg.gate_alpha_q_on_calib && num_forks > 0) {
            if (critic_calibrated) {
                live_alpha_q = std::min(target_alpha_q, live_alpha_q + 0.02F);
            } else {
                live_alpha_q = std::max(0.0F, live_alpha_q - 0.02F);
            }
        } else {
            live_alpha_q = target_alpha_q;
        }
        const float alpha_q = live_alpha_q;

        // BC->EMA KL weight transfer (holds beta_ema + beta_bc const, matching single-GPU PPO).
        const float max_bc_transfer = std::clamp(cfg.bc_transfer_max, 0.0F, 1.0F);
        if (!critic_only) {
            if (cfg.kl_bc_decay_gens > 0) {
                const float step_tr = max_bc_transfer / static_cast<float>(cfg.kl_bc_decay_gens);
                if (!cfg.bc_transfer_to_ema || critic_calibrated) {
                    bc_transfer_frac = std::min(max_bc_transfer, bc_transfer_frac + step_tr);
                }
            } else if (cfg.bc_transfer_to_ema && rl_gen > cfg.alpha_q_warmup_gens) {
                if (critic_calibrated) {
                    bc_transfer_frac = std::min(max_bc_transfer, bc_transfer_frac + 0.02F);
                } else {
                    bc_transfer_frac = std::max(0.0F, bc_transfer_frac - 0.02F);
                }
            }
        }
        const float eff_kl_bc = want_bc_fwd ? (cfg.kl_bc_beta * (1.0F - bc_transfer_frac)) : 0.0F;
        const float eff_kl_ema = cur_kl_ema_base + cfg.kl_bc_beta * bc_transfer_frac;
        summary.last_eff_kl_bc = eff_kl_bc;
        const double rollout_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_gen0)
                .count();

        // 2. Actor DDP PPO epochs
        const auto t_ppo0 = std::chrono::steady_clock::now();
        const int r_accum_eff = critic_only ? 1 : r_accum;
        const bool start_accum = (r_accum_eff == 1) || (((rl_gen - 1) % r_accum_eff) == 0);
        const bool do_opt_step =
            (r_accum_eff == 1) || ((rl_gen % r_accum_eff) == 0) || (gen == cfg.gens);
        const int win_start_rl = ((rl_gen - 1) / r_accum_eff) * r_accum_eff + 1;
        const int win_end_rl = std::min(total_rl_gens, win_start_rl + r_accum_eff - 1);
        const int cur_accum_denom =
            (r_accum_eff == 1) ? 1 : std::max(1, win_end_rl - win_start_rl + 1);
        const int actor_mb_t = (r_accum_eff > 1) ? T : base_mb_t;
        const int critic_mb_t = base_mb_t;
        const int num_mb_actor = (T + actor_mb_t - 1) / actor_mb_t;
        const int num_mb_critic = (T + critic_mb_t - 1) / critic_mb_t;
        const float act_div = static_cast<float>(std::max(1, cfg.ppo_epochs * num_mb_actor)) /
            static_cast<float>(cur_accum_denom);
        const bool want_log =
            (gen == start_gen || gen == cfg.gens ||
             (cfg.log_every > 0 && (gen % cfg.log_every) == 0));
        auto build_tick_perm = [&](int mb_t, int num_mb, int salt, bool allow_pack2_units) {
            std::vector<int> perm(static_cast<Sz>(T));
            if (!cfg.shuffle_mb_ticks || num_mb < 2 || T < 2) {
                std::iota(perm.begin(), perm.end(), 0);
                return perm;
            }
            U64 s_rng = mahcu::mix_u64(
                cfg.seed ^ (static_cast<U64>(gen) * static_cast<U64>(0x9E3779B97F4A7C15ULL)) ^
                (static_cast<U64>(salt) * static_cast<U64>(0x517CC1B727220A95ULL))
            );
            if (allow_pack2_units && ((T & 1) == 0) && ((mb_t & 1) == 0)) {
                const int n_u = T >> 1;
                std::vector<int> u_perm(static_cast<Sz>(n_u));
                std::iota(u_perm.begin(), u_perm.end(), 0);
                detail::V72CriticReplayRing::shuffle_ticks(u_perm, s_rng);
                for (int u = 0; u < n_u; ++u) {
                    perm[static_cast<Sz>(2 * u)] = 2 * u_perm[static_cast<Sz>(u)];
                    perm[static_cast<Sz>(2 * u + 1)] = 2 * u_perm[static_cast<Sz>(u)] + 1;
                }
            } else {
                std::iota(perm.begin(), perm.end(), 0);
                detail::V72CriticReplayRing::shuffle_ticks(perm, s_rng);
            }
            return perm;
        };
        run_ranks(devs, test_same_gpu, [&](int r) {
            auto& rk = *ranks[static_cast<Sz>(r)];
            ck(cudaMemsetAsync(rk.ppod6, 0, 6U * sizeof(float), rk.stream), "ddp zero ppod6");
            ck(cudaMemsetAsync(rk.rll2, 0, 8U, rk.stream), "ddp zero rll2");
            ck(cudaMemsetAsync(rk.reg6, 0, 24U, rk.stream), "ddp zero reg6");
            ck(cudaMemsetAsync(rk.al7, 0, 7U * sizeof(float), rk.stream), "ddp zero al7");
            if (!critic_only && has_league) {
                RlMaskNonHeroActorAuxArgs mna{};
                mna.hero_mask_tb = rk.hero_mask;
                mna.b1_counts_tb148 = rk.b1c;
                mna.b1_rows_tb4 = rk.b1r;
                mna.b1_cols_tb37 = rk.b1k;
                mna.b2_wait_tb102 = rk.b2w;
                mna.b2_danger_tb102 = rk.b2d;
                mna.rank4_soft_tb16 = eff_skip_actor_vh ? nullptr : rk.rk4_soft;
                mna.hlgauss_mask_tb = eff_skip_actor_vh ? nullptr : rk.hlg_mask;
                mna.horizon = T;
                mna.games = B;
                launch_v72_mask_nonhero_actor_aux(mna, rk.stream);
            }
            if (!critic_only && cfg.adaptive_dr_cstar && rk.cstar_stats8 != nullptr) {
                ck(cudaMemsetAsync(rk.cstar_stats8, 0, 8U * sizeof(float), rk.stream),
                   "ddp zero cstar8");
                if (cfg.dr_control_variate) {
                    const float* dr_src_cs = (eff_regret_dr_blend >= 0.999F)
                        ? rk.regret_priv
                        : ((eff_regret_dr_blend > 0.0F && rk.dr_blend_buf != nullptr)
                               ? rk.dr_blend_buf
                               : rk.qp);
                    RlDecoupledCstarArgs dca{};
                    dca.offsets_tb = rk.offs;
                    dca.lc_tb = rk.lc;
                    dca.chosen_idx_tb = rk.ch;
                    dca.cat_win_tb = rk.cw;
                    dca.valid_tb = rk.valid_step;
                    dca.hero_mask_tb = has_league ? rk.hero_mask : nullptr;
                    dca.old_logp_tc = rk.old_lp;
                    dca.q_priv_tc = dr_src_cs;
                    dca.adv_tb = rk.adv;
                    dca.v_exp_tb = rk.ve;
                    dca.v_rk4_act_tb4 = rk.v_rk4_act;
                    dca.lane_lambda_b = cfg.multi_lambda ? rk.lane_lambda : nullptr;
                    dca.cstar_stats8_out = rk.cstar_stats8;
                    dca.horizon = T;
                    dca.games = B;
                    dca.cap_cands = cap_cands;
                    dca.uma_lambda = cfg.uma_lambda;
                    dca.utility_mode = cfg.utility_mode;
                    dca.adv_clip = cfg.adv_clip;
                    dca.adv_scale =
                        (cfg.adv_fixed_scale > 0.0F) ? (1.0F / cfg.adv_fixed_scale) : 1.0F;
                    launch_v72_accum_decoupled_cstar(dca, rk.stream);
                }
            }
            if (!critic_only && has_league) {
                ck(cudaEventSynchronize(rk.hero_cnt_ev), "ddp sync hero_cnt_ev");
            }
        });
        for (int ep = 0; !critic_only && ep < cfg.ppo_epochs; ++ep) {
            const std::vector<int> actor_perm =
                build_tick_perm(actor_mb_t, num_mb_actor, ep + 1, all_pack2);
            for (int t0 = 0; t0 < T; t0 += actor_mb_t) {
                const int t1 = std::min(T, t0 + actor_mb_t);
                const float inv_mb_w = inv_w / static_cast<float>((t1 - t0) * cur_accum_denom);
                run_ranks(devs, test_same_gpu, [&](int r) {
                    auto& rk = *ranks[static_cast<Sz>(r)];
                    if (start_accum) {
                        rk.actor.zero_grad(rk.stream);
                    }
                    for (int idx = t0; idx < t1;) {
                        const int t = actor_perm[static_cast<Sz>(idx)];
                        const Sz tu = static_cast<Sz>(t);
                        const int tc = rk.tc_t[tu];
                        if (tc <= 0) {
                            ++idx;
                            continue;
                        }
                        const bool pair2 = rk.pack2_enabled && (idx + 1 < t1) &&
                            (actor_perm[static_cast<Sz>(idx + 1)] == t + 1) &&
                            (rk.tc_t[tu + 1U] > 0) &&
                            (tc + rk.tc_t[tu + 1U] <= static_cast<int>(2U * cap_cands));
                        const int b_eff = pair2 ? (2 * B) : B;
                        const int tc_eff = pair2 ? (tc + rk.tc_t[tu + 1U]) : tc;
                        const float w_mult = pair2 ? 2.0F : 1.0F;
                        const std::int8_t* desc_ptr = rk.desc_c + tu * cc * 16U;
                        const U32* off_ptr = rk.offs + tu * b;
                        const float* old_ptr = rk.old_lp + tu * cc;
                        const float* ema_ptr = rk.ema_lp + tu * cc;
                        const float* bc_ptr = want_bc_fwd ? (rk.bc_lp + tu * cc) : nullptr;
                        const float* dr_src = (eff_regret_dr_blend >= 0.999F)
                            ? rk.regret_priv
                            : ((eff_regret_dr_blend > 0.0F && rk.dr_blend_buf != nullptr)
                                   ? rk.dr_blend_buf
                                   : rk.qp);
                        const float* qp_ptr = dr_src + tu * cc;
                        const std::uint16_t* cf_ptr = acfg.is_v73_wire()
                            ? (rk.cand_feat_c + tu * cc * static_cast<Sz>(kV73CandFeatCols))
                            : nullptr;
                        if (pair2) {
                            const U32 u_tc0 = static_cast<U32>(tc);
                            const U32 u_tc1 = static_cast<U32>(rk.tc_t[tu + 1U]);
                            gh200::launch_v72_gh200_pack_pair_offsets(
                                {B, u_tc0},
                                {rk.offs + tu * b, rk.offs + (tu + 1U) * b, rk.pack_offsets},
                                rk.stream
                            );
                            gh200::launch_v72_gh200_pack_pair_cands(
                                {u_tc0, u_tc1},
                                {rk.desc_c + tu * cc * 16U,
                                 rk.desc_c + (tu + 1U) * cc * 16U,
                                 rk.pack_desc,
                                 rk.old_lp + tu * cc,
                                 rk.old_lp + (tu + 1U) * cc,
                                 rk.pack_old_lp,
                                 rk.ema_lp + tu * cc,
                                 rk.ema_lp + (tu + 1U) * cc,
                                 rk.pack_ema_lp,
                                 want_bc_fwd ? (rk.bc_lp + tu * cc) : nullptr,
                                 want_bc_fwd ? (rk.bc_lp + (tu + 1U) * cc) : nullptr,
                                 want_bc_fwd ? rk.pack_bc_lp : nullptr,
                                 dr_src + tu * cc,
                                 dr_src + (tu + 1U) * cc,
                                 rk.pack_qp},
                                rk.stream
                            );
                            if (acfg.is_v73_wire() && rk.pack_cand_feat != nullptr) {
                                constexpr Sz kCfCols = static_cast<Sz>(kV73CandFeatCols);
                                ck(cudaMemcpyAsync(
                                       rk.pack_cand_feat,
                                       rk.cand_feat_c + tu * cc * kCfCols,
                                       static_cast<Sz>(u_tc0) * kCfCols * sizeof(std::uint16_t),
                                       cudaMemcpyDeviceToDevice,
                                       rk.stream
                                   ),
                                   "ddp pack acf0");
                                ck(cudaMemcpyAsync(
                                       rk.pack_cand_feat + static_cast<Sz>(u_tc0) * kCfCols,
                                       rk.cand_feat_c + (tu + 1U) * cc * kCfCols,
                                       static_cast<Sz>(u_tc1) * kCfCols * sizeof(std::uint16_t),
                                       cudaMemcpyDeviceToDevice,
                                       rk.stream
                                   ),
                                   "ddp pack acf1");
                                cf_ptr = rk.pack_cand_feat;
                            }
                            desc_ptr = rk.pack_desc;
                            off_ptr = rk.pack_offsets;
                            old_ptr = rk.pack_old_lp;
                            ema_ptr = rk.pack_ema_lp;
                            bc_ptr = want_bc_fwd ? rk.pack_bc_lp : nullptr;
                            qp_ptr = rk.pack_qp;
                        }
                        const int max_ev =
                            pair2 ? std::max(rk.ev_t[tu], rk.ev_t[tu + 1U]) : rk.ev_t[tu];
                        V72ForwardInput fin_a{};
                        fin_a.batch = b_eff;
                        fin_a.total_cands = tc_eff;
                        fin_a.tokens_bf16 = reinterpret_cast<const Bf16*>(
                            rk.tok_pub + tu * b * static_cast<Sz>(kV72PublicWireFloats)
                        );
                        if (acfg.is_v73_wire()) {
                            fin_a.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                                rk.tok_ext + tu * b * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                            );
                            fin_a.cand_feat_bf16 = reinterpret_cast<const Bf16*>(cf_ptr);
                        }
                        fin_a.desc_i8 = desc_ptr;
                        fin_a.offsets = off_ptr;
                        fin_a.legal_count = rk.lc + tu * b;
                        fin_a.events_u32 = (acfg.enable_event_gru && max_ev > 0)
                            ? (rk.ev_u32 + tu * b * ev_s)
                            : nullptr;
                        fin_a.event_lens =
                            (acfg.enable_event_gru && max_ev > 0) ? (rk.evl + tu * b) : nullptr;
                        fin_a.event_seq_len = acfg.enable_event_gru ? max_ev : 0;
                        fin_a.event_stride = acfg.enable_event_gru ? ev_stride : 0;
                        fin_a.cd1_row_sums_4 = rk.b1r + tu * b * 4U;
                        fin_a.cd1_col_sums_37 = rk.b1k + tu * b * 37U;
                        fin_a.skip_value_head = eff_skip_actor_vh;
                        fin_a.skip_q_pub_head = !(eff_qpub_w > 0.0F);
                        V72ForwardOutput fout_a{};
                        v72_model_forward(rk.actor, rk.ws_a, fin_a, fout_a, true, rk.stream);
                        // P1-20: normalize league PG & KL by max(n_hero, 1) matching B1/B2 & TPU rl_loss.py
                        // (preserves bit-exact self-play inv_mb_w / B when !has_league).
                        const float ds = has_league
                            ? ((inv_mb_w * w_mult) /
                               static_cast<float>(std::max<U32>(
                                   1U,
                                   rk.h_hero_cnt_t[tu] + (pair2 ? rk.h_hero_cnt_t[tu + 1U] : 0U)
                               )))
                            : (inv_mb_w / static_cast<float>(B));
                        const std::uint8_t* hmask_ptr =
                            has_league ? (rk.hero_mask + tu * b) : nullptr;
                        AllActionsQPrivConfig qpcfg{};
                        qpcfg.batch = b_eff;
                        qpcfg.alpha_q = alpha_q;
                        qpcfg.adv_clip = cfg.adv_clip;
                        qpcfg.clip_lo = cur_clip_lo;
                        qpcfg.clip_hi = cur_clip_hi;
                        qpcfg.dual_clip = cfg.dual_clip;
                        qpcfg.loss_scale = ds;
                        qpcfg.dr_control_variate = cfg.dr_control_variate;
                        qpcfg.live_vpi = cfg.live_vpi && (alpha_q > 0.0F || cfg.use_q_boost);
                        qpcfg.kuba_baseline = cfg.kuba_baseline;
                        qpcfg.adaptive_cstar = cfg.adaptive_dr_cstar && (alpha_q > 0.0F);
                        qpcfg.is_on_policy_ep0 = (ep == 0 && t0 == 0);
                        qpcfg.adv_scale =
                            (cfg.adv_fixed_scale > 0.0F) ? (1.0F / cfg.adv_fixed_scale) : 1.0F;
                        qpcfg.dr_p_gate_p0 = cfg.dr_p_gate_p0;
                        qpcfg.use_hbspo = cfg.use_hbspo;
                        qpcfg.hbspo_eps_mult = cfg.hbspo_eps_mult;
                        qpcfg.hbspo_r_max = cfg.hbspo_r_max;
                        for (int k = 0; k < 4; ++k) {
                            qpcfg.cstar_cat[k] = std::min(alpha_q, cstar_cat[k]);
                        }
                        launch_v72_all_actions_qpriv_loss(
                            qpcfg,
                            {fin_a.offsets,
                             fin_a.legal_count,
                             rk.ch + tu * b,
                             fout_a.action_logits,
                             old_ptr,
                             qp_ptr,
                             rk.adv + tu * b,
                             rk.dl_ext,
                             rk.rll2,
                             rk.ppod6,
                             hmask_ptr,
                             rk.cw + tu * b,
                             nullptr},
                            rk.stream
                        );
                        RlRegV72Config rc{};
                        rc.batch = b_eff;
                        rc.kl_ema_beta = eff_kl_ema;
                        rc.kl_ema_forward = cfg.kl_ema_forward;
                        rc.kl_bc_beta = eff_kl_bc;
                        rc.kl_old_beta = cfg.kl_old_beta;
                        rc.kl_unif_beta = cur_kl_unif;
                        rc.ent_alpha0 *= cur_ent_scale;
                        rc.ent_alpha1 *= cur_ent_scale;
                        rc.ent_alpha2 *= cur_ent_scale;
                        rc.ent_alpha3 *= cur_ent_scale;
                        for (int k = 0; k < 4; ++k) {
                            rc.kl_unif_fwd_w[k] = cfg.kl_unif_fwd_w[k] * cur_kl_unif_fwd_scale;
                        }
                        rc.kl_riichi_dama_beta = cfg.kl_riichi_dama_beta;
                        rc.p_dama_target = cfg.p_dama_target;
                        rc.kl_riichi_dama_one_sided = cfg.kl_riichi_dama_one_sided;
                        rc.loss_scale = ds;
                        launch_v72_rl_reg_loss_bwd(
                            rc,
                            {fin_a.offsets,
                             fin_a.legal_count,
                             rk.cw + tu * b,
                             fout_a.action_logits,
                             old_ptr,
                             ema_ptr,
                             bc_ptr,
                             rk.dl_ext,
                             rk.reg6,
                             hmask_ptr,
                             fin_a.desc_i8,
                             fin_a.tokens_bf16},
                            rk.stream
                        );
                        const bool actor_step_fork =
                            rk.fork_ran && (step_has_fork[tu] || (pair2 && step_has_fork[tu + 1U]));
                        if (!cfg.dr_control_variate && cfg.fork_apply_dr_contrast &&
                            actor_step_fork && alpha_q > 0.0F) {
                            const float rho_fork = static_cast<float>(num_forks) /
                                static_cast<float>(std::max(1, B * T));
                            launch_v72_sparse_contrast_bwd(
                                {num_forks,
                                 0,
                                 1.0F / std::max(rho_fork, 1.0e-4F),
                                 alpha_q * ds,
                                 10.0F,
                                 t,
                                 pair2 ? (t + 1) : -1,
                                 B},
                                {fin_a.offsets,
                                 fin_a.legal_count,
                                 fout_a.action_logits,
                                 rk.fork_valid,
                                 rk.fork_alt_idx,
                                 rk.fork_alt_qprob,
                                 rk.fork_g_a,
                                 rk.fork_g_b,
                                 rk.fork_c_a,
                                 rk.fork_c_b,
                                 rk.dl_ext,
                                 rk.fork_src_lane,
                                 rk.fork_src_t},
                                rk.stream
                            );
                        }
                        if (has_league) {
                            v72_ddp_mask_nonhero_dlogits_kernel<<<
                                static_cast<unsigned int>((b_eff + 255) / 256),
                                256U,
                                0U,
                                rk.stream>>>(
                                {fin_a.offsets,
                                 fin_a.legal_count,
                                 rk.hero_mask + tu * b,
                                 rk.dl_ext,
                                 b_eff}
                            );
                            ck(cudaGetLastError(), "ddp mask nonhero");
                        }
                        if (use_cand_target) {
                            ck(cudaMemsetAsync(
                                   rk.cand_target_mb,
                                   0,
                                   static_cast<Sz>(tc_eff) * static_cast<Sz>(kV73CandTargetDim) *
                                       sizeof(float),
                                   rk.stream
                               ),
                               "ddp zct");
                            ck(cudaMemsetAsync(
                                   rk.cand_target_mask_mb,
                                   0,
                                   static_cast<Sz>(tc_eff) * sizeof(float),
                                   rk.stream
                               ),
                               "ddp zctm");
                            v72_ddp_scatter_cand_target_kernel<<<
                                static_cast<unsigned int>((b_eff + 255) / 256),
                                256U,
                                0U,
                                rk.stream>>>(
                                {fin_a.offsets,
                                 fin_a.legal_count,
                                 rk.ch + tu * b,
                                 rk.hlg + tu * b,
                                 rk.hlg_mask + tu * b,
                                 hmask_ptr,
                                 rk.cand_target_mb,
                                 rk.cand_target_mask_mb,
                                 b_eff}
                            );
                            ck(cudaGetLastError(), "ddp scatter cand_target");
                        }
                        V72LossTargets tgt{};
                        tgt.external_d_logits_f32 = rk.dl_ext;
                        if (eff_qpub_w > 0.0F && fout_a.actor_q_pub_rank4_logits != nullptr &&
                            rk.priv_q_rk4_bf16 != nullptr && rk.d_q_pub_mb != nullptr) {
                            const Bf16* qpub_priv_ptr = rk.priv_q_rk4_bf16 + tu * cc * 4U;
                            if (pair2 && rk.pack_priv_q_rk4_bf16 != nullptr) {
                                const Sz tc0_u = static_cast<Sz>(tc);
                                const Sz tc1_u = static_cast<Sz>(rk.tc_t[tu + 1U]);
                                ck(cudaMemcpyAsync(
                                       rk.pack_priv_q_rk4_bf16,
                                       rk.priv_q_rk4_bf16 + tu * cc * 4U,
                                       tc0_u * 4U * sizeof(Bf16),
                                       cudaMemcpyDeviceToDevice,
                                       rk.stream
                                   ),
                                   "ddp pack qpub0");
                                ck(cudaMemcpyAsync(
                                       rk.pack_priv_q_rk4_bf16 + tc0_u * 4U,
                                       rk.priv_q_rk4_bf16 + (tu + 1U) * cc * 4U,
                                       tc1_u * 4U * sizeof(Bf16),
                                       cudaMemcpyDeviceToDevice,
                                       rk.stream
                                   ),
                                   "ddp pack qpub1");
                                qpub_priv_ptr = rk.pack_priv_q_rk4_bf16;
                            }
                            launch_v72_q_pub_rank4_distill_bwd(
                                {fin_a.offsets,
                                 fin_a.legal_count,
                                 hmask_ptr,
                                 old_ptr,
                                 fout_a.actor_q_pub_rank4_logits,
                                 qpub_priv_ptr,
                                 rk.d_q_pub_mb,
                                 nullptr,
                                 b_eff,
                                 eff_qpub_w,
                                 cfg.actor_qpub_p0,
                                 ds},
                                rk.stream
                            );
                            tgt.d_actor_q_pub_rank4_logits = rk.d_q_pub_mb;
                        }
                        if (!eff_skip_actor_vh) {
                            if (eff_vh_priv_beta > 0.0F && rk.priv_v_rk4_bf16 != nullptr &&
                                rk.actor_rk4_blend_mb != nullptr) {
                                launch_v72_blend_actor_vh_rank4(
                                    {rk.rk4_soft + tu * b * 16U,
                                     rk.priv_v_rk4_bf16 + tu * b * 16U,
                                     hmask_ptr,
                                     rk.actor_rk4_blend_mb,
                                     b_eff,
                                     eff_vh_priv_beta},
                                    rk.stream
                                );
                                tgt.rank4_soft_targets = rk.actor_rk4_blend_mb;
                            } else {
                                tgt.rank4_soft_targets = rk.rk4_soft + tu * b * 16U;
                            }
                            tgt.rank4_weight = eff_actor_rk4_w * inv_mb_w * w_mult;
                            tgt.hlgauss_targets = rk.hlg + tu * b;
                            tgt.hlgauss_mask = rk.hlg_mask + tu * b;
                            tgt.hlgauss_weight = eff_actor_hlg_w * inv_mb_w * w_mult;
                            if (eff_vh_hlg_beta > 0.0F && rk.priv_v_hlg_bf16 != nullptr) {
                                tgt.hlgauss_soft_blend_bf16 = rk.priv_v_hlg_bf16 +
                                    tu * b * static_cast<Sz>(acfg.hl_gauss_bins);
                                tgt.hlgauss_soft_blend_beta = eff_vh_hlg_beta;
                            }
                        }
                        tgt.b1_target_counts = rk.b1c + tu * b * 148U;
                        tgt.b1_weight = cfg.b1_weight * inv_mb_w * w_mult;
                        tgt.b2_wait_targets = rk.b2w + tu * b * 102U;
                        tgt.b2_wait_weight = cfg.b2_weight * inv_mb_w * w_mult;
                        tgt.b2_danger_targets = rk.b2d + tu * b * 102U;
                        tgt.b2_danger_weight = cfg.b2_weight * inv_mb_w * w_mult;
                        tgt.b2_pos_weight = cfg.b2_pos_weight;
                        if (use_cand_target) {
                            tgt.cand_target_targets = rk.cand_target_mb;
                            tgt.cand_target_mask = rk.cand_target_mask_mb;
                            tgt.cand_target_weight = cfg.cand_target_weight * inv_mb_w * w_mult;
                            tgt.cand_target_stop_grad = cfg.cand_target_stop_grad;
                        }
                        if (use_reading_target && cur_reading_target_w > 0.0F) {
                            tgt.read_opp_targets =
                                rk.reading_opp + tu * b * 3U * static_cast<Sz>(kV73ReadingOppDim);
                            tgt.read_tile_targets = rk.reading_tile +
                                tu * b * 34U * static_cast<Sz>(kV73ReadingTileDim);
                            tgt.read_target_weight = cur_reading_target_w * inv_mb_w * w_mult;
                        }
                        v72_model_backward_and_loss(
                            rk.actor,
                            rk.ws_a,
                            fin_a,
                            tgt,
                            rk.al7,
                            rk.stream
                        );
                        idx += pair2 ? 2 : 1;
                    }
                });
                if (ep == 0 && t0 == 0) {
                    auto& r0 = *ranks[0];
                    ck(cudaSetDevice(r0.dev), "ep0 dev");
                    if (all_gh200) {
                        ck(cudaMemcpyAsync(
                               r0.gh_ep0_pin,
                               r0.reg6,
                               24U,
                               cudaMemcpyDeviceToHost,
                               r0.stream
                           ),
                           "ddp gh ep0");
                        ck(cudaEventRecord(r0.gh_ep0_ev, r0.stream), "ddp gh ep0 rec");
                        gh200_ep0_pending = true;
                    } else {
                        ck(cudaMemcpyAsync(
                               r0.h_m16,
                               r0.reg6,
                               24U,
                               cudaMemcpyDeviceToHost,
                               r0.stream
                           ),
                           "ep0");
                        ck(cudaStreamSynchronize(r0.stream), "ep0 sync");
                        gen_ep0_kl = r0.h_m16[3] / std::max(1.0F, r0.h_m16[4]);
                        summary.max_ep0_init_kl =
                            std::max(summary.max_ep0_init_kl, std::fabs(gen_ep0_kl));
                    }
                }
                if (do_opt_step) {
                    ddp.allreduce_sum_f32(a_gbufs, a_numel, streams);
                    ++a_step;
                    run_ranks(devs, test_same_gpu, [&](int r) {
                        auto& rk = *ranks[static_cast<Sz>(r)];
                        if (use_actor_gpa && rk.actor_gpa_tmp_f32 != nullptr) {
                            ck(cudaMemcpyAsync(
                                   rk.actor_gpa_tmp_f32,
                                   rk.actor.master_f32,
                                   a_numel * sizeof(float),
                                   cudaMemcpyDeviceToDevice,
                                   rk.stream
                               ),
                               "ddp gpa snap y_old");
                        }
                        if (cfg.use_muon) {
                            V72OptConfig ocfg{};
                            ocfg.lr_muon = cur_actor_lr * cfg.muon_lr_ratio;
                            ocfg.lr_adamw = cur_actor_lr;
                            ocfg.muon_wd = use_actor_gpa ? 0.0F : cfg.muon_wd;
                            ocfg.adam_wd = use_actor_gpa ? 0.0F : cfg.adam_wd;
                            ocfg.max_grad_norm = cfg.max_grad_norm;
                            ocfg.v73_new_layer_lr_mult = cur_v73_lr_mult;
                            ocfg.l2_init_wd = use_actor_gpa ? 0.0F : cfg.actor_l2_init_wd;
                            ocfg.skip_simbav2_proj = use_actor_gpa;
                            ocfg.step_idx = a_step;
                            apply_muon_recipe_cfg_ddp(cfg, ocfg);
                            v72_model_optimizer_step(
                                rk.actor,
                                rk.opt_a_muon,
                                rk.ws_a,
                                ocfg,
                                rk.stream
                            );
                            if (use_actor_gpa) {
                                const bool use_muon_l2i =
                                    (cfg.actor_l2_init_wd > 0.0F && rk.actor.init_f32 != nullptr);
                                const bool use_muon_bc_anc =
                                    (!use_muon_l2i && need_bc_anchor_wd &&
                                     rk.actor_bc.master_f32 != nullptr);
                                const float* gpa_anc = use_muon_l2i
                                    ? rk.actor.init_f32
                                    : (use_muon_bc_anc ? rk.actor_bc.master_f32 : nullptr);
                                const float gpa_l2i_wd = use_muon_l2i
                                    ? cfg.actor_l2_init_wd
                                    : (use_muon_bc_anc ? cfg.actor_anchor_wd : 0.0F);
                                apply_ddp_smooth_gpa_step(
                                    rk.actor,
                                    rk.actor_gpa_z_f32,
                                    rk.actor_gpa_tmp_f32,
                                    gpa_anc,
                                    rk.opt_a_muon.nonfinite_dev,
                                    nullptr,
                                    cfg,
                                    cur_actor_lr,
                                    cfg.adam_wd,
                                    gpa_l2i_wd,
                                    cur_v73_lr_mult,
                                    rk.stream
                                );
                            }
                        } else {
                            const bool use_a_l2i =
                                (!need_bc_anchor_wd && cfg.actor_l2_init_wd > 0.0F &&
                                 rk.actor.init_f32 != nullptr);
                            const float eff_actor_wd = need_bc_anchor_wd
                                ? cfg.actor_anchor_wd
                                : (use_a_l2i ? cfg.actor_l2_init_wd : cfg.adam_wd);
                            const float* eff_actor_anc = need_bc_anchor_wd
                                ? rk.actor_bc.master_f32
                                : (use_a_l2i ? rk.actor.init_f32 : nullptr);
                            step_adam(
                                rk.actor,
                                rk.am,
                                rk.av,
                                rk.agn,
                                rk.anf,
                                rk.a_wd_mask,
                                use_actor_gpa ? nullptr : eff_actor_anc,
                                cur_actor_lr,
                                use_actor_gpa ? 0.0F : eff_actor_wd,
                                cfg.max_grad_norm,
                                a_step,
                                rk.stream,
                                use_actor_gpa
                            );
                            if (use_actor_gpa) {
                                const float gpa_adam_wd = need_bc_anchor_wd ? 0.0F : cfg.adam_wd;
                                const float gpa_l2i_wd = need_bc_anchor_wd
                                    ? cfg.actor_anchor_wd
                                    : (use_a_l2i ? cfg.actor_l2_init_wd : 0.0F);
                                apply_ddp_smooth_gpa_step(
                                    rk.actor,
                                    rk.actor_gpa_z_f32,
                                    rk.actor_gpa_tmp_f32,
                                    eff_actor_anc,
                                    rk.anf,
                                    rk.a_wd_mask,
                                    cfg,
                                    cur_actor_lr,
                                    gpa_adam_wd,
                                    gpa_l2i_wd,
                                    cur_v73_lr_mult,
                                    rk.stream
                                );
                            }
                        }
                        if (!use_actor_gpa && acfg.enable_s3_equiv) {
                            v72_project_s3_equiv(rk.actor, rk.stream);
                        }
                    });
                }
            }
        }
        const double ppo_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ppo0)
                .count();
        // [P1-2b] Snapshot lagged prev_cstar_cat BEFORE update_tether_eb_cstar_ddp so VR-2 Gram
        // matches the exact cstar_cat that all_actions_qpriv used during this gen's actor epochs!
        const float prev_cstar_cat[4] = {cstar_cat[0], cstar_cat[1], cstar_cat[2], cstar_cat[3]};
        // VR-1D Strictly Lagged TETHER Empirical-Bayes Precision Shrinkage across all W ranks
        if (!critic_only && cfg.adaptive_dr_cstar) {
            double sum_num[4] = {0.0, 0.0, 0.0, 0.0};
            double sum_den[4] = {0.0, 0.0, 0.0, 0.0};
            for (int r = 0; r < W; ++r) {
                auto& rk = *ranks[static_cast<Sz>(r)];
                ck(cudaSetDevice(rk.dev), "ddp cstar dev");
                ck(cudaMemcpyAsync(
                       rk.h_cstar8,
                       rk.cstar_stats8,
                       8U * sizeof(float),
                       cudaMemcpyDeviceToHost,
                       rk.stream
                   ),
                   "ddp d2h cstar8");
                ck(cudaStreamSynchronize(rk.stream), "ddp sync cstar8");
                for (int k = 0; k < 4; ++k) {
                    sum_num[k] += static_cast<double>(rk.h_cstar8[k]);
                    sum_den[k] += static_cast<double>(rk.h_cstar8[4 + k]);
                }
            }
            update_tether_eb_cstar_ddp(
                sum_num,
                sum_den,
                ema_cstar_num,
                ema_cstar_den,
                has_cstar_ema,
                cstar_cat
            );
            for (int k = 0; k < 4; ++k) {
                summary.last_cstar[k] = cstar_cat[k];
            }
        }
        // [P0-4] Update lagged cstar_opp = clamp(-Cov(adv_raw, opp_cv_unit)/Var, 0, 1) across ranks
        if (qboost4_active) {
            double s5[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
            for (int r = 0; r < W; ++r) {
                auto& rk = *ranks[static_cast<Sz>(r)];
                ck(cudaSetDevice(rk.dev), "ddp csopp dev");
                ck(cudaEventSynchronize(rk.cstar_opp_ev), "ddp sync csopp");
                for (int k = 0; k < 5; ++k) {
                    s5[k] += rk.h_cstar_opp5[k];
                }
            }
            if (s5[4] > 1.0) {
                const double cov = s5[2] - (s5[0] * s5[1]) / s5[4];
                const double var_z = std::max(0.0, s5[3] - (s5[1] * s5[1]) / s5[4]);
                if (var_z > 1.0e-12) {
                    if (!has_cstar_opp_ema) {
                        ema_cstar_opp_num = -cov;
                        ema_cstar_opp_den = var_z;
                        has_cstar_opp_ema = true;
                    } else {
                        ema_cstar_opp_num = 0.85 * ema_cstar_opp_num + 0.15 * (-cov);
                        ema_cstar_opp_den = 0.85 * ema_cstar_opp_den + 0.15 * var_z;
                    }
                    if (ema_cstar_opp_den > 1.0e-12) {
                        cstar_opp = std::clamp(
                            static_cast<float>(ema_cstar_opp_num / ema_cstar_opp_den),
                            0.0F,
                            1.0F
                        );
                    }
                }
            }
        }
        // VR-2 Unified 21x21 Score-Weighted Lagged Gram accumulation launched AFTER actor updates
        // (D2H overlaps critic epochs; exact host AllReduce across all W GPUs happens post-critic!).
        if (vr2_active) {
            run_ranks(devs, test_same_gpu, [&](int r) {
                auto& rk = *ranks[static_cast<Sz>(r)];
                ck(cudaMemsetAsync(
                       rk.aivat_gram463,
                       0,
                       static_cast<Sz>(kV72Vr2GramDoubles) * sizeof(double),
                       rk.stream
                   ),
                   "ddp zero vr2 gram");
                RlAivatGramArgs ga{};
                ga.actor_seat_tb = rk.actor_seat;
                ga.valid_tb = rk.valid_step;
                ga.term_done_tb = rk.term_done;
                ga.hero_mask_tb = has_league ? rk.hero_mask : nullptr;
                ga.delta_ch_tb4x20 = rk.aivat_delta_ch;
                ga.adv_out_tb = rk.adv;
                ga.w_lag20_cur = rk.aivat_w_lag;
                ga.out_gram421 = rk.aivat_gram463;
                ga.horizon = T;
                ga.games = B;
                ga.gamma = eff_gamma;
                ga.gae_lambda = cfg.gae_lambda;
                ga.num_channels = kV72Vr2RidgeDim;
                ga.score_wt_tb = rk.score_wt;
                const float dr_q_eff = alpha_q * (1.0F - eff_regret_dr_blend);
                if (cfg.dr_control_variate && !critic_only && dr_q_eff > 1.0e-6F) {
                    ga.q_chosen_tb = rk.q_ch;
                    ga.v_exp_tb = rk.ve;
                    ga.cat_win_tb = rk.cw;
                    ga.dr_alpha_q = dr_q_eff;
                    ga.dr_adv_clip = cfg.adv_clip;
                    ga.dr_use_cstar = cfg.adaptive_dr_cstar;
                    for (int k = 0; k < 4; ++k) {
                        ga.dr_cstar_cat[k] =
                            std::min(alpha_q, prev_cstar_cat[k]) * (1.0F - eff_regret_dr_blend);
                    }
                }
                launch_v72_aivat_rl_accum_gram(ga, rk.stream);
                ck(cudaMemcpyAsync(
                       rk.h_aivat_gram_pin,
                       rk.aivat_gram463,
                       static_cast<Sz>(kV72Vr2GramDoubles) * sizeof(double),
                       cudaMemcpyDeviceToHost,
                       rk.stream
                   ),
                   "ddp d2h vr2 gram");
                ck(cudaEventRecord(rk.aivat_gram_ev, rk.stream), "ddp rec vr2 ev");
            });
        }

        // 3. PrivQCritic DDP epochs
        const auto t_cr0 = std::chrono::steady_clock::now();
        run_ranks(devs, test_same_gpu, [&](int r) {
            auto& rk = *ranks[static_cast<Sz>(r)];
            ck(cudaMemsetAsync(rk.cl7, 0, 7U * sizeof(float), rk.stream), "ddp zero cl7");
            ck(cudaMemsetAsync(rk.replay_cl7, 0, 7U * sizeof(float), rk.stream), "ddp zero rcl7");
            if (want_log) {
                ck(cudaMemsetAsync(rk.critic_ev6, 0, 6U * sizeof(double), rk.stream), "ddp zcev6");
                launch_v72_critic_ev_stats(
                    T * B,
                    rk.ve,
                    rk.ret,
                    rk.valid_step,
                    rk.critic_ev6,
                    rk.stream,
                    has_league ? rk.hero_mask : nullptr
                );
                ck(cudaMemsetAsync(rk.stage_critic_ev15, 0, 15U * sizeof(double), rk.stream),
                   "ddp zscev15");
                {
                    const int n_tb = T * B;
                    const unsigned int sx_blks =
                        static_cast<unsigned int>(std::min(64, (n_tb + 255) / 256));
                    if (sx_blks > 0U) {
                        v72_ddp_stage_critic_ev_kernel<<<
                            dim3(sx_blks, 3U, 1U),
                            256U,
                            0U,
                            rk.stream>>>(
                            {rk.ve,
                             rk.ret,
                             rk.valid_step,
                             rk.round_id,
                             rk.stage_critic_ev15,
                             n_tb,
                             has_league ? rk.hero_mask : nullptr}
                        );
                        ck(cudaGetLastError(), "ddp stage_critic_ev");
                    }
                }
                ck(cudaMemsetAsync(rk.cat_ent_stats8, 0, 8U * sizeof(double), rk.stream),
                   "ddp zcent8");
                {
                    const int n_tb = T * B;
                    const unsigned int ce_blks = static_cast<unsigned int>((n_tb + 3) / 4);
                    if (ce_blks > 0U) {
                        v72_ddp_cat_entropy_kernel<<<ce_blks, 128U, 0U, rk.stream>>>(
                            {rk.old_lp,
                             rk.offs,
                             rk.lc,
                             rk.cw,
                             rk.valid_step,
                             has_league ? rk.hero_mask : nullptr,
                             rk.cat_ent_stats8,
                             T,
                             B,
                             cap_cands}
                        );
                        ck(cudaGetLastError(), "ddp cat_entropy");
                    }
                }
            }
            if (rk.tv_ring.enabled() || has_league) {
                launch_v72_mask_tv_heldout_critic_targets(
                    T,
                    B,
                    rk.rk4_soft,
                    rk.hlg_mask,
                    rk.stream,
                    rk.tv_ring.enabled(),
                    has_league ? rk.hero_mask : nullptr,
                    has_league ? rk.ch : nullptr
                );
            }
            if (rk.replay_ring.cap_waves > 0) {
                rk.replay_ring.push_wave(
                    {rk.tok_priv,
                     rk.ev_u32,
                     rk.evl,
                     rk.desc_c,
                     rk.offs,
                     rk.lc,
                     rk.ch,
                     rk.ret,
                     rk.rk4_soft,
                     rk.hlg,
                     rk.hlg_mask,
                     is_v73 ? rk.tok_ext : nullptr,
                     is_v73 ? rk.cand_feat_c : nullptr},
                    rk.tc_t,
                    rk.ev_t,
                    rk.stream
                );
            }
        });
        // G1-TV: Synchronized cross-rank split train/calib fill + overflow check once per gen.
        std::vector<int> tv_rank_fills(static_cast<Sz>(W), 0);
        std::vector<int> tv_rank_calib_fills(static_cast<Sz>(W), 0);
        bool tv_active_this_gen = false;
        if (ranks[0]->tv_ring.enabled() && cfg.tv_critic_passes > 0 &&
            cfg.tv_critic_weight > 0.0F) {
            U64 sum_cur = 0ULL;
            U64 sum_cal = 0ULL;
            U64 sum_ovf = 0ULL;
            U32 sum_gen = 0U;
            int min_fill = ranks[0]->tv_ring.cap;
            int sum_cal_fill = 0;
            for (int r = 0; r < W; ++r) {
                auto& rk = *ranks[static_cast<Sz>(r)];
                ck(cudaSetDevice(rk.dev), "ddp tv cur dev");
                U32 hc = 0U, hg = 0U, hcal = 0U, hovf = 0U;
                if (all_gh200) {
                    ck(cudaEventSynchronize(rk.gh_tv_ev), "ddp gh tv sync");
                    hc = rk.gh_tv_pin[0];
                    hg = rk.gh_tv_pin[1];
                    hcal = rk.gh_tv_pin[2];
                    hovf = rk.gh_tv_pin[3];
                } else {
                    ck(cudaMemcpyAsync(
                           &hc,
                           rk.tv_ring.d_write_cursor,
                           sizeof(U32),
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "ddp tv hc");
                    ck(cudaMemcpyAsync(
                           &hg,
                           rk.tv_ring.d_gen_verified,
                           sizeof(U32),
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "ddp tv hg");
                    ck(cudaMemcpyAsync(
                           &hcal,
                           rk.tv_ring.d_calib_cursor,
                           sizeof(U32),
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "ddp tv hcal");
                    ck(cudaMemcpyAsync(
                           &hovf,
                           rk.tv_ring.d_pend_overflow,
                           sizeof(U32),
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "ddp tv hovf");
                    ck(cudaStreamSynchronize(rk.stream), "ddp tv sync");
                }
                const int rf = std::min<int>(rk.tv_ring.cap, static_cast<int>(hc));
                const int cf = std::min<int>(rk.tv_ring.calib_cap, static_cast<int>(hcal));
                tv_rank_fills[static_cast<Sz>(r)] = rf;
                tv_rank_calib_fills[static_cast<Sz>(r)] = cf;
                min_fill = std::min(min_fill, rf);
                sum_cal_fill += cf;
                sum_cur += static_cast<U64>(hc);
                sum_cal += static_cast<U64>(hcal);
                sum_ovf += static_cast<U64>(hovf);
                sum_gen += hg;
            }
            gen_tv_verified = sum_gen;
            gen_tv_overflow = static_cast<U32>(std::min<U64>(sum_ovf, 0xFFFFFFFFULL));
            summary.tv_verified_total = sum_cur + sum_cal;
            summary.tv_pend_overflow = sum_ovf;
            gen_tv_ring_fill = min_fill;
            gen_tv_calib_fill = sum_cal_fill;
            const int tv_min_fill = (cfg.tv_min_fill > 0)
                ? std::min(
                      ranks[0]->tv_ring.cap,
                      std::max(ranks[0]->tv_ring.batch_tv, cfg.tv_min_fill)
                  )
                : std::min(
                      ranks[0]->tv_ring.cap,
                      std::max(
                          ranks[0]->tv_ring.batch_tv,
                          std::min(2048, ranks[0]->tv_ring.cap / 4)
                      )
                  );
            tv_active_this_gen = (min_fill >= tv_min_fill);
            if (tv_active_this_gen) {
                run_ranks(devs, test_same_gpu, [&](int r) {
                    auto& rk = *ranks[static_cast<Sz>(r)];
                    ck(cudaMemsetAsync(rk.tv_ring.mb_loss7, 0, 7U * sizeof(float), rk.stream),
                       "ddp tv zloss");
                });
            }
        }
        const bool skip_ro_critic = (cfg.critic_rollout_weight <= 0.0F && tv_active_this_gen);
        const float eff_ro_w =
            tv_active_this_gen ? std::max(0.0F, cfg.critic_rollout_weight) : 1.0F;
        bool any_rank_fork_ran = false;
        for (int r = 0; r < W; ++r) {
            if (ranks[static_cast<Sz>(r)]->fork_ran) {
                any_rank_fork_ran = true;
                break;
            }
        }
        int tv_mb_runs_this_gen = 0;
        const float tv_rk4_base = std::max(cfg.rank4_weight, 1.0F);
        const float tv_scale_w =
            (cfg.tv_critic_weight / static_cast<float>(std::max(1, cfg.tv_critic_passes))) * inv_w;
        for (int ep = 0; ep < cfg.critic_epochs; ++ep) {
            const std::vector<int> critic_perm =
                build_tick_perm(critic_mb_t, num_mb_critic, 1000 + ep + 1, all_pack2);
            for (int t0 = 0; t0 < T; t0 += critic_mb_t) {
                const int t1 = std::min(T, t0 + critic_mb_t);
                const float inv_mb_w = inv_w / static_cast<float>(t1 - t0);
                const bool run_tv_here =
                    tv_active_this_gen && (cfg.tv_every_mb || (ep == 0 && t0 == 0));
                bool mb_has_fork = false;
                if (ep == 0 && any_rank_fork_ran &&
                    (cfg.fork_pair_weight > 0.0F || regret_active)) {
                    for (int fidx = t0; fidx < t1; ++fidx) {
                        if (step_has_fork[static_cast<Sz>(critic_perm[static_cast<Sz>(fidx)])]) {
                            mb_has_fork = true;
                            break;
                        }
                    }
                }
                // All W ranks share identical host-computed skip_ro_critic, run_tv_here, and
                // mb_has_fork (tv_active_this_gen uses cross-rank min_fill >= tv_min_fill), so
                // every rank takes the exact same continue / AllReduce / optimizer step decision.
                if (skip_ro_critic && !run_tv_here && !mb_has_fork) {
                    continue;
                }
                if (run_tv_here) {
                    ++tv_opt_steps_total;
                    ++tv_mb_runs_this_gen;
                }
                run_ranks(devs, test_same_gpu, [&](int r) {
                    auto& rk = *ranks[static_cast<Sz>(r)];
                    rk.privq.zero_grad(rk.stream);
                    if (!skip_ro_critic || mb_has_fork) {
                        for (int idx = t0; idx < t1;) {
                            const int t = critic_perm[static_cast<Sz>(idx)];
                            const Sz tu = static_cast<Sz>(t);
                            const int tc = rk.tc_t[tu];
                            if (tc <= 0) {
                                ++idx;
                                continue;
                            }
                            const bool pair2 = rk.pack2_enabled && (idx + 1 < t1) &&
                                (critic_perm[static_cast<Sz>(idx + 1)] == t + 1) &&
                                (rk.tc_t[tu + 1U] > 0) &&
                                (tc + rk.tc_t[tu + 1U] <= static_cast<int>(2U * cap_cands));
                            const bool use_fork_pair = (ep == 0) && rk.fork_ran &&
                                (step_has_fork[tu] || (pair2 && step_has_fork[tu + 1U]));
                            if (skip_ro_critic && !use_fork_pair) {
                                idx += pair2 ? 2 : 1;
                                continue;
                            }
                            const bool pure_vhead_ro_step =
                                (cfg.q_mse_weight <= 0.0F && cfg.q_rk4_weight <= 0.0F &&
                                 !use_fork_pair && !regret_active && !qboost4_active);
                            const int b_eff = pair2 ? (2 * B) : B;
                            const int tc_eff = pair2 ? (tc + rk.tc_t[tu + 1U]) : tc;
                            const float w_mult = pair2 ? 2.0F : 1.0F;
                            const std::int8_t* desc_ptr = rk.desc_c + tu * cc * 16U;
                            const U32* off_ptr = rk.offs + tu * b;
                            const float* beh_src_q = has_league ? rk.beh_lp : rk.old_lp;
                            const float* beh_ptr_q =
                                regret_active ? (beh_src_q + tu * cc) : nullptr;
                            const std::uint16_t* cf_ptr = qcfg.is_v73_wire()
                                ? (rk.cand_feat_c + tu * cc * static_cast<Sz>(kV73CandFeatCols))
                                : nullptr;
                            if (pair2 && !pure_vhead_ro_step) {
                                const U32 u_tc0 = static_cast<U32>(tc);
                                const U32 u_tc1 = static_cast<U32>(rk.tc_t[tu + 1U]);
                                gh200::launch_v72_gh200_pack_pair_offsets(
                                    {B, u_tc0},
                                    {rk.offs + tu * b, rk.offs + (tu + 1U) * b, rk.pack_offsets},
                                    rk.stream
                                );
                                gh200::launch_v72_gh200_pack_pair_cands(
                                    {u_tc0, u_tc1},
                                    {rk.desc_c + tu * cc * 16U,
                                     rk.desc_c + (tu + 1U) * cc * 16U,
                                     rk.pack_desc,
                                     regret_active ? (beh_src_q + tu * cc) : nullptr,
                                     regret_active ? (beh_src_q + (tu + 1U) * cc) : nullptr,
                                     regret_active ? rk.pack_old_lp : nullptr,
                                     nullptr,
                                     nullptr,
                                     nullptr,
                                     nullptr,
                                     nullptr,
                                     nullptr,
                                     nullptr,
                                     nullptr,
                                     nullptr},
                                    rk.stream
                                );
                                if (qcfg.is_v73_wire() && rk.pack_cand_feat != nullptr) {
                                    constexpr Sz kCfCols = static_cast<Sz>(kV73CandFeatCols);
                                    ck(cudaMemcpyAsync(
                                           rk.pack_cand_feat,
                                           rk.cand_feat_c + tu * cc * kCfCols,
                                           static_cast<Sz>(u_tc0) * kCfCols * sizeof(std::uint16_t),
                                           cudaMemcpyDeviceToDevice,
                                           rk.stream
                                       ),
                                       "ddp pack ccf0");
                                    ck(cudaMemcpyAsync(
                                           rk.pack_cand_feat + static_cast<Sz>(u_tc0) * kCfCols,
                                           rk.cand_feat_c + (tu + 1U) * cc * kCfCols,
                                           static_cast<Sz>(u_tc1) * kCfCols * sizeof(std::uint16_t),
                                           cudaMemcpyDeviceToDevice,
                                           rk.stream
                                       ),
                                       "ddp pack ccf1");
                                    cf_ptr = rk.pack_cand_feat;
                                }
                                desc_ptr = rk.pack_desc;
                                off_ptr = rk.pack_offsets;
                                beh_ptr_q = regret_active ? rk.pack_old_lp : nullptr;
                            }
                            const int max_ev =
                                pair2 ? std::max(rk.ev_t[tu], rk.ev_t[tu + 1U]) : rk.ev_t[tu];
                            V72ForwardInput fin_q{};
                            fin_q.batch = b_eff;
                            fin_q.total_cands = pure_vhead_ro_step ? 0 : tc_eff;
                            fin_q.tokens_bf16 = reinterpret_cast<const Bf16*>(
                                rk.tok_priv + tu * b * static_cast<Sz>(kV72PrivWireFloats)
                            );
                            if (qcfg.is_v73_wire()) {
                                fin_q.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                                    rk.tok_ext +
                                    tu * b * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                                );
                                fin_q.cand_feat_bf16 = pure_vhead_ro_step
                                    ? nullptr
                                    : reinterpret_cast<const Bf16*>(cf_ptr);
                            }
                            fin_q.desc_i8 = pure_vhead_ro_step ? nullptr : desc_ptr;
                            fin_q.offsets = pure_vhead_ro_step ? nullptr : off_ptr;
                            fin_q.legal_count = pure_vhead_ro_step ? nullptr : (rk.lc + tu * b);
                            fin_q.events_u32 = (qcfg.enable_event_gru && max_ev > 0)
                                ? (rk.ev_u32 + tu * b * ev_s)
                                : nullptr;
                            fin_q.event_lens =
                                (qcfg.enable_event_gru && max_ev > 0) ? (rk.evl + tu * b) : nullptr;
                            fin_q.event_seq_len = qcfg.enable_event_gru ? max_ev : 0;
                            fin_q.event_stride = qcfg.enable_event_gru ? ev_stride : 0;
                            fin_q.emit_regret_head = regret_active;
                            fin_q.q_payoff = payoff_vec;
                            if constexpr (requires { fin_q.q_lane_lambda_opt; }) {
                                fin_q.q_lane_lambda_opt =
                                    cfg.multi_lambda ? rk.lane_lambda : nullptr;
                                fin_q.q_utility_mode = cfg.utility_mode;
                            }
                            V72ForwardOutput fout_q{};
                            v72_model_forward(rk.privq, rk.ws_q, fin_q, fout_q, true, rk.stream);
                            if (!pure_vhead_ro_step) {
                                if (!gh200_skip_q_tgt_memset) {
                                    ck(cudaMemsetAsync(
                                           rk.qt_mb,
                                           0,
                                           static_cast<Sz>(tc_eff) * 4U,
                                           rk.stream
                                       ),
                                       "qt");
                                }
                                ck(cudaMemsetAsync(
                                       rk.qm_mb,
                                       0,
                                       static_cast<Sz>(tc_eff) * 4U,
                                       rk.stream
                                   ),
                                   "qm");
                                if (cfg.dist_q_rank4) {
                                    if (!gh200_skip_q_tgt_memset) {
                                        ck(cudaMemsetAsync(
                                               rk.qrk4_t_mb,
                                               0,
                                               static_cast<Sz>(tc_eff) * 16U,
                                               rk.stream
                                           ),
                                           "qrt");
                                    }
                                    ck(cudaMemsetAsync(
                                           rk.qrk4_m_mb,
                                           0,
                                           static_cast<Sz>(tc_eff) * 4U,
                                           rk.stream
                                       ),
                                       "qrm");
                                    if (qboost4_active) {
                                        if (!gh200_skip_q_tgt_memset) {
                                            ck(cudaMemsetAsync(
                                                   rk.qrk4_opp_t_mb,
                                                   0,
                                                   static_cast<Sz>(tc_eff) * 48U,
                                                   rk.stream
                                               ),
                                               "qrot");
                                        }
                                        ck(cudaMemsetAsync(
                                               rk.qrk4_opp_m_mb,
                                               0,
                                               static_cast<Sz>(tc_eff) * 4U,
                                               rk.stream
                                           ),
                                           "qrom");
                                    }
                                }
                                launch_v72_scatter_chosen_q_targets(
                                    b_eff,
                                    {fin_q.offsets,
                                     fin_q.legal_count,
                                     rk.ch + tu * b,
                                     rk.ret + tu * b,
                                     rk.qt_mb,
                                     rk.qm_mb,
                                     cfg.dist_q_rank4 ? (rk.rk4_soft + tu * b * 16U) : nullptr,
                                     cfg.dist_q_rank4 ? rk.qrk4_t_mb : nullptr,
                                     cfg.dist_q_rank4 ? rk.qrk4_m_mb : nullptr,
                                     qboost4_active ? rk.qrk4_opp_t_mb : nullptr,
                                     qboost4_active ? rk.qrk4_opp_m_mb : nullptr,
                                     B,
                                     rk.tv_ring.enabled(),
                                     has_league ? (rk.hero_mask + tu * b) : nullptr},
                                    rk.stream
                                );
                            }
                            if (use_fork_pair) {
                                ck(cudaMemsetAsync(
                                       rk.q_pair_grad_mb,
                                       0,
                                       static_cast<Sz>(tc_eff) * sizeof(float),
                                       rk.stream
                                   ),
                                   "ddp zero q_pair_grad");
                                launch_v72_fork_scatter_critic_pair(
                                    {fin_q.offsets,
                                     fin_q.legal_count,
                                     rk.ch + tu * b,
                                     rk.fork_valid,
                                     rk.fork_alt_idx,
                                     rk.fork_g_a,
                                     rk.fork_g_b,
                                     rk.fork_rk4_b,
                                     fout_q.action_logits,
                                     rk.qt_mb,
                                     rk.qm_mb,
                                     cfg.dist_q_rank4 ? rk.qrk4_t_mb : nullptr,
                                     cfg.dist_q_rank4 ? rk.qrk4_m_mb : nullptr,
                                     rk.q_pair_grad_mb,
                                     rk.fork_src_lane,
                                     rk.fork_src_t,
                                     0,
                                     num_forks,
                                     t,
                                     pair2 ? (t + 1) : -1,
                                     B,
                                     cfg.fork_pair_weight * inv_w,
                                     num_mb_critic,
                                     rk.tv_ring.enabled()},
                                    rk.stream
                                );
                            }
                            if (regret_active && fout_q.regret_logits != nullptr) {
                                launch_v72_regret_gauge_grad(
                                    {fin_q.offsets,
                                     fin_q.legal_count,
                                     beh_ptr_q,
                                     fout_q.regret_logits,
                                     rk.regret_grad_mb,
                                     b_eff,
                                     cfg.regret_gauge_weight * inv_mb_w * w_mult,
                                     B,
                                     rk.tv_ring.enabled(),
                                     has_league ? (rk.hero_mask + tu * b) : nullptr},
                                    rk.stream
                                );
                                if (use_fork_pair) {
                                    launch_v72_fork_scatter_regret_pair(
                                        {fin_q.offsets,
                                         fin_q.legal_count,
                                         rk.ch + tu * b,
                                         rk.fork_valid,
                                         rk.fork_alt_idx,
                                         rk.fork_g_a,
                                         rk.fork_g_b,
                                         fout_q.regret_logits,
                                         rk.regret_grad_mb,
                                         nullptr,
                                         rk.fork_src_lane,
                                         rk.fork_src_t,
                                         num_forks,
                                         t,
                                         pair2 ? (t + 1) : -1,
                                         B,
                                         cfg.regret_weight * inv_w,
                                         cfg.regret_huber_delta,
                                         num_mb_critic,
                                         rk.tv_ring.enabled()},
                                        rk.stream
                                    );
                                }
                            }
                            V72LossTargets qt{};
                            qt.q_targets = pure_vhead_ro_step ? nullptr : rk.qt_mb;
                            qt.q_mask = pure_vhead_ro_step ? nullptr : rk.qm_mb;
                            qt.q_weight = (cfg.q_mse_weight <= 0.0F)
                                ? 0.0F
                                : ((cfg.dist_q_rank4 ? (cfg.q_mse_weight * inv_mb_w) : inv_mb_w) *
                                   w_mult * eff_ro_w);
                            qt.q_huber_delta = cfg.q_huber_delta;
                            qt.q_rank4_soft_targets =
                                (cfg.dist_q_rank4 && !pure_vhead_ro_step) ? rk.qrk4_t_mb : nullptr;
                            qt.q_rank4_mask =
                                (cfg.dist_q_rank4 && !pure_vhead_ro_step) ? rk.qrk4_m_mb : nullptr;
                            qt.q_rank4_weight = cfg.dist_q_rank4
                                ? (cfg.q_rk4_weight * inv_mb_w * w_mult * eff_ro_w)
                                : 0.0F;
                            qt.q_rank4_opp_soft_targets =
                                qboost4_active ? rk.qrk4_opp_t_mb : nullptr;
                            qt.q_rank4_opp_mask = qboost4_active ? rk.qrk4_opp_m_mb : nullptr;
                            qt.fix_qmse_jacobian = cfg.fix_qmse_jacobian;
                            qt.q_pair_grad_in = use_fork_pair ? rk.q_pair_grad_mb : nullptr;
                            qt.regret_grad_in = (regret_active && fout_q.regret_logits != nullptr)
                                ? rk.regret_grad_mb
                                : nullptr;
                            qt.rank4_soft_targets = rk.rk4_soft + tu * b * 16U;
                            qt.rank4_weight =
                                std::max(cfg.rank4_weight, 1.0F) * inv_mb_w * w_mult * eff_ro_w;
                            qt.hlgauss_targets = rk.hlg + tu * b;
                            qt.hlgauss_mask = rk.hlg_mask + tu * b;
                            qt.hlgauss_weight = cfg.hlgauss_weight * inv_mb_w * w_mult * eff_ro_w;
                            if constexpr (requires { qt.q_lane_lambda_opt; }) {
                                qt.q_lane_lambda_opt = cfg.multi_lambda ? rk.lane_lambda : nullptr;
                                qt.q_utility_mode = cfg.utility_mode;
                            }
                            v72_model_backward_and_loss(
                                rk.privq,
                                rk.ws_q,
                                fin_q,
                                qt,
                                rk.cl7,
                                rk.stream
                            );
                            idx += pair2 ? 2 : 1;
                        }
                    }
                    // G1-TV-CAD: run TV passes 1x/gen by default, or every critic mb when tv_every_mb
                    if (run_tv_here) {
                        const bool pure_vhead_tv_step =
                            (cfg.q_mse_weight <= 0.0F && cfg.q_rk4_weight <= 0.0F &&
                             !qboost4_active);
                        for (int tp = 0; tp < cfg.tv_critic_passes; ++tp) {
                            ++rk.rng;
                            RlTvGatherArgs ga{};
                            ga.ring_tok_priv = rk.tv_ring.ring_tok_priv;
                            ga.ring_events = rk.tv_ring.ring_events;
                            ga.ring_event_lens = rk.tv_ring.ring_event_lens;
                            ga.ring_desc16 = rk.tv_ring.ring_desc16;
                            ga.ring_rank4_rel = rk.tv_ring.ring_rank4_rel;
                            ga.ring_hero_u = rk.tv_ring.ring_hero_u;
                            ga.ring_lambda = rk.tv_ring.ring_lambda;
                            ga.out_tok_priv = rk.tv_ring.mb_tok_priv;
                            ga.out_events = rk.tv_ring.mb_events;
                            ga.out_event_lens = rk.tv_ring.mb_event_lens;
                            ga.out_desc16 = rk.tv_ring.mb_desc16;
                            ga.out_offsets = rk.tv_ring.mb_offsets;
                            ga.out_lc = rk.tv_ring.mb_lc;
                            ga.out_rank4_hard = rk.tv_ring.mb_rank4_hard;
                            ga.out_q_tgt = rk.tv_ring.mb_q_tgt;
                            ga.out_q_mask = rk.tv_ring.mb_q_mask;
                            ga.out_q_rk4_soft = rk.tv_ring.mb_q_rk4_soft;
                            ga.out_q_rk4_opp_soft = qboost4_active ? rk.tv_qrk4_opp_mb : nullptr;
                            ga.out_lambda = rk.tv_ring.mb_lambda;
                            ga.batch_tv = rk.tv_ring.batch_tv;
                            ga.filled_verified = tv_rank_fills[static_cast<Sz>(r)];
                            ga.ring_cap = rk.tv_ring.cap;
                            ga.default_lambda = cfg.uma_lambda;
                            ga.rng_seed = cfg.seed;
                            ga.rng_step = rk.rng;
                            ga.rng_stream_id = make_v72_rng_stream(V72RngDomain::TvGather, r, 0);
                            launch_v72_tv_gather_minibatch_v73(
                                ga,
                                rk.tv_ring.gather_v73_ext(false),
                                rk.stream
                            );
                            V72ForwardInput fin_tv{};
                            fin_tv.batch = rk.tv_ring.batch_tv;
                            fin_tv.total_cands = pure_vhead_tv_step ? 0 : rk.tv_ring.batch_tv;
                            fin_tv.tokens_bf16 =
                                reinterpret_cast<const Bf16*>(rk.tv_ring.mb_tok_priv);
                            if (rk.tv_ring.mb_tok_ext != nullptr) {
                                fin_tv.tok_ext_bf16 =
                                    reinterpret_cast<const Bf16*>(rk.tv_ring.mb_tok_ext);
                            }
                            if (!pure_vhead_tv_step && rk.tv_ring.mb_cand_feat16 != nullptr) {
                                fin_tv.cand_feat_bf16 =
                                    reinterpret_cast<const Bf16*>(rk.tv_ring.mb_cand_feat16);
                            }
                            fin_tv.desc_i8 = pure_vhead_tv_step ? nullptr : rk.tv_ring.mb_desc16;
                            fin_tv.offsets = pure_vhead_tv_step ? nullptr : rk.tv_ring.mb_offsets;
                            fin_tv.legal_count = pure_vhead_tv_step ? nullptr : rk.tv_ring.mb_lc;
                            fin_tv.events_u32 =
                                qcfg.enable_event_gru ? rk.tv_ring.mb_events : nullptr;
                            fin_tv.event_lens =
                                qcfg.enable_event_gru ? rk.tv_ring.mb_event_lens : nullptr;
                            fin_tv.event_seq_len =
                                qcfg.enable_event_gru ? rk.tv_ring.max_events : 0;
                            fin_tv.event_stride = qcfg.enable_event_gru ? rk.tv_ring.max_events : 0;
                            fin_tv.q_payoff = payoff_vec;
                            if constexpr (requires { fin_tv.q_lane_lambda_opt; }) {
                                fin_tv.q_lane_lambda_opt =
                                    cfg.multi_lambda ? rk.tv_ring.mb_lambda : nullptr;
                                fin_tv.q_utility_mode = cfg.utility_mode;
                            }
                            V72ForwardOutput fout_tv{};
                            v72_model_forward(rk.privq, rk.ws_q, fin_tv, fout_tv, true, rk.stream);

                            V72LossTargets qt_tv{};
                            qt_tv.q_targets = pure_vhead_tv_step ? nullptr : rk.tv_ring.mb_q_tgt;
                            qt_tv.q_mask = pure_vhead_tv_step ? nullptr : rk.tv_ring.mb_q_mask;
                            qt_tv.q_weight = (cfg.q_mse_weight <= 0.0F)
                                ? 0.0F
                                : ((cfg.dist_q_rank4 ? cfg.q_mse_weight : 1.0F) * tv_scale_w);
                            qt_tv.q_huber_delta = cfg.q_huber_delta;
                            qt_tv.q_rank4_soft_targets = (cfg.dist_q_rank4 && !pure_vhead_tv_step)
                                ? rk.tv_ring.mb_q_rk4_soft
                                : nullptr;
                            qt_tv.q_rank4_mask = (cfg.dist_q_rank4 && !pure_vhead_tv_step)
                                ? rk.tv_ring.mb_q_mask
                                : nullptr;
                            qt_tv.q_rank4_weight =
                                cfg.dist_q_rank4 ? (cfg.q_rk4_weight * tv_scale_w) : 0.0F;
                            qt_tv.q_rank4_opp_soft_targets =
                                qboost4_active ? rk.tv_qrk4_opp_mb : nullptr;
                            qt_tv.q_rank4_opp_mask =
                                qboost4_active ? rk.tv_ring.mb_q_mask : nullptr;
                            qt_tv.fix_qmse_jacobian = cfg.fix_qmse_jacobian;
                            qt_tv.rank4_targets = rk.tv_ring.mb_rank4_hard;
                            qt_tv.rank4_weight = tv_rk4_base * tv_scale_w;
                            qt_tv.hlgauss_weight = 0.0F;
                            if constexpr (requires { qt_tv.q_lane_lambda_opt; }) {
                                qt_tv.q_lane_lambda_opt =
                                    cfg.multi_lambda ? rk.tv_ring.mb_lambda : nullptr;
                                qt_tv.q_utility_mode = cfg.utility_mode;
                            }
                            v72_model_backward_and_loss(
                                rk.privq,
                                rk.ws_q,
                                fin_tv,
                                qt_tv,
                                rk.tv_ring.mb_loss7,
                                rk.stream
                            );
                        }
                    }
                });
                ddp.allreduce_sum_f32(q_gbufs, q_numel, streams);
                ++q_step;
                run_ranks(devs, test_same_gpu, [&](int r) {
                    auto& rk = *ranks[static_cast<Sz>(r)];
                    if (cfg.use_muon) {
                        V72OptConfig ocfg{};
                        ocfg.lr_muon = cur_critic_lr * cfg.muon_lr_ratio;
                        ocfg.lr_adamw = cur_critic_lr;
                        ocfg.muon_wd =
                            (cfg.critic_muon_wd >= 0.0F) ? cfg.critic_muon_wd : cfg.muon_wd;
                        ocfg.adam_wd = cfg.critic_wd;
                        ocfg.max_grad_norm = cfg.max_grad_norm;
                        ocfg.v73_new_layer_lr_mult = cur_v73_lr_mult;
                        ocfg.l2_init_wd = cfg.critic_l2_init_wd;
                        ocfg.step_idx = q_step;
                        apply_muon_recipe_cfg_ddp(cfg, ocfg);
                        v72_model_optimizer_step(rk.privq, rk.opt_q_muon, rk.ws_q, ocfg, rk.stream);
                    } else {
                        const bool use_q_l2i =
                            (cfg.critic_l2_init_wd > 0.0F && rk.privq.init_f32 != nullptr);
                        step_adam(
                            rk.privq,
                            rk.qm,
                            rk.qv,
                            rk.qgn,
                            rk.qnf,
                            rk.q_wd_mask,
                            use_q_l2i ? rk.privq.init_f32 : nullptr,
                            cur_critic_lr,
                            use_q_l2i ? cfg.critic_l2_init_wd : cfg.critic_wd,
                            cfg.max_grad_norm,
                            q_step,
                            rk.stream
                        );
                    }
                    if (qcfg.enable_s3_equiv) {
                        v72_project_s3_equiv(rk.privq, rk.stream);
                    }
                });
            }
        }
        // Optional Asymmetric PrivQCritic Shuffled Replay Passes across all W GPUs
        if (ranks[0]->replay_ring.filled_waves >= 2 && cfg.critic_replay_passes > 0) {
            const int ft = ranks[0]->replay_ring.filled_ticks();
            const int r_mb = std::max(1, std::min(ft, base_mb_t));
            const bool rr_pack2 = all_pack2 && ((ft & 1) == 0) && ((r_mb & 1) == 0);
            const int n_units = rr_pack2 ? (ft >> 1) : ft;
            const int u_mb = rr_pack2 ? (r_mb >> 1) : r_mb;
            std::vector<std::vector<int>> perms(static_cast<Sz>(W));
            std::vector<U64> rrngs(static_cast<Sz>(W), 0ULL);
            std::vector<int> cursors(static_cast<Sz>(W), 0);
            for (int r = 0; r < W; ++r) {
                perms[static_cast<Sz>(r)].resize(static_cast<Sz>(n_units));
                for (int i = 0; i < n_units; ++i) {
                    perms[static_cast<Sz>(r)][static_cast<Sz>(i)] = i;
                }
                rrngs[static_cast<Sz>(r)] = cfg.seed ^
                    (static_cast<U64>(gen) * static_cast<U64>(0x517CC1B727220A95ULL)) ^
                    (static_cast<U64>(r + 1) * static_cast<U64>(0x9E3779B97F4A7C15ULL));
                detail::V72CriticReplayRing::shuffle_ticks(
                    perms[static_cast<Sz>(r)],
                    rrngs[static_cast<Sz>(r)]
                );
            }
            const float inv_rmb_w = inv_w / static_cast<float>(r_mb);
            for (int rp = 0; rp < cfg.critic_replay_passes; ++rp) {
                run_ranks(devs, test_same_gpu, [&](int r) {
                    auto& rk = *ranks[static_cast<Sz>(r)];
                    auto& perm = perms[static_cast<Sz>(r)];
                    int& cur = cursors[static_cast<Sz>(r)];
                    if (cur + u_mb > n_units) {
                        detail::V72CriticReplayRing::shuffle_ticks(perm, rrngs[static_cast<Sz>(r)]);
                        cur = 0;
                    }
                    rk.privq.zero_grad(rk.stream);
                    for (int k = 0; k < u_mb; ++k) {
                        const int unit = perm[static_cast<Sz>(cur++)];
                        Sz su = static_cast<Sz>(rr_pack2 ? (unit * 2) : unit);
                        int tc0 = rk.replay_ring.tc_slot[su];
                        const int tc1 = rr_pack2 ? rk.replay_ring.tc_slot[su + 1U] : 0;
                        const bool pair2 = rr_pack2 && rk.pack2_enabled && (tc0 > 0) && (tc1 > 0) &&
                            (tc0 + tc1 <= static_cast<int>(2U * cap_cands));
                        if (!pair2 && tc0 <= 0) {
                            if (rr_pack2 && tc1 > 0) {
                                su += 1U;
                                tc0 = tc1;
                            } else {
                                continue;
                            }
                        }
                        const bool pure_vhead_rr_step =
                            (cfg.dist_q_rank4 && cfg.q_mse_weight <= 0.0F &&
                             cfg.q_rk4_weight <= 0.0F && !qboost4_active);
                        const int b_eff = pair2 ? (2 * B) : B;
                        const int tc_eff = pair2 ? (tc0 + tc1) : tc0;
                        const float w_mult = pair2 ? 2.0F : 1.0F;
                        const std::int8_t* desc_ptr = rk.replay_ring.desc_compact + su * cc * 16U;
                        const U32* off_ptr = rk.replay_ring.offsets + su * b;
                        const std::uint16_t* cf_ptr =
                            (qcfg.is_v73_wire() && rk.replay_ring.cand_feat != nullptr)
                            ? (rk.replay_ring.cand_feat +
                               su * cc * static_cast<Sz>(kV73CandFeatCols))
                            : nullptr;
                        if (pair2 && !pure_vhead_rr_step) {
                            const U32 u_tc0 = static_cast<U32>(tc0);
                            const U32 u_tc1 = static_cast<U32>(rk.replay_ring.tc_slot[su + 1U]);
                            gh200::launch_v72_gh200_pack_pair_offsets(
                                {B, u_tc0},
                                {rk.replay_ring.offsets + su * b,
                                 rk.replay_ring.offsets + (su + 1U) * b,
                                 rk.pack_offsets},
                                rk.stream
                            );
                            gh200::launch_v72_gh200_pack_pair_cands(
                                {u_tc0, u_tc1},
                                {rk.replay_ring.desc_compact + su * cc * 16U,
                                 rk.replay_ring.desc_compact + (su + 1U) * cc * 16U,
                                 rk.pack_desc,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 nullptr},
                                rk.stream
                            );
                            if (qcfg.is_v73_wire() && rk.replay_ring.cand_feat != nullptr &&
                                rk.pack_cand_feat != nullptr) {
                                constexpr Sz kCfCols = static_cast<Sz>(kV73CandFeatCols);
                                ck(cudaMemcpyAsync(
                                       rk.pack_cand_feat,
                                       rk.replay_ring.cand_feat + su * cc * kCfCols,
                                       static_cast<Sz>(u_tc0) * kCfCols * sizeof(std::uint16_t),
                                       cudaMemcpyDeviceToDevice,
                                       rk.stream
                                   ),
                                   "ddp rr pack cf0");
                                ck(cudaMemcpyAsync(
                                       rk.pack_cand_feat + static_cast<Sz>(u_tc0) * kCfCols,
                                       rk.replay_ring.cand_feat + (su + 1U) * cc * kCfCols,
                                       static_cast<Sz>(u_tc1) * kCfCols * sizeof(std::uint16_t),
                                       cudaMemcpyDeviceToDevice,
                                       rk.stream
                                   ),
                                   "ddp rr pack cf1");
                                cf_ptr = rk.pack_cand_feat;
                            }
                            desc_ptr = rk.pack_desc;
                            off_ptr = rk.pack_offsets;
                        }
                        const int max_ev = pair2
                            ? std::max(rk.replay_ring.ev_slot[su], rk.replay_ring.ev_slot[su + 1U])
                            : rk.replay_ring.ev_slot[su];
                        V72ForwardInput fin_q{};
                        fin_q.batch = b_eff;
                        fin_q.total_cands = pure_vhead_rr_step ? 0 : tc_eff;
                        fin_q.tokens_bf16 = reinterpret_cast<const Bf16*>(
                            rk.replay_ring.tok_priv + su * b * static_cast<Sz>(kV72PrivWireFloats)
                        );
                        if (qcfg.is_v73_wire() && rk.replay_ring.tok_ext != nullptr) {
                            fin_q.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                                rk.replay_ring.tok_ext +
                                su * b * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                            );
                            fin_q.cand_feat_bf16 = pure_vhead_rr_step
                                ? nullptr
                                : reinterpret_cast<const Bf16*>(cf_ptr);
                        }
                        fin_q.desc_i8 = pure_vhead_rr_step ? nullptr : desc_ptr;
                        fin_q.offsets = pure_vhead_rr_step ? nullptr : off_ptr;
                        fin_q.legal_count =
                            pure_vhead_rr_step ? nullptr : (rk.replay_ring.lc + su * b);
                        fin_q.events_u32 = (qcfg.enable_event_gru && max_ev > 0)
                            ? (rk.replay_ring.events_u32 +
                               su * b * static_cast<Sz>(rk.replay_ring.max_events))
                            : nullptr;
                        fin_q.event_lens = (qcfg.enable_event_gru && max_ev > 0)
                            ? (rk.replay_ring.event_lens + su * b)
                            : nullptr;
                        fin_q.event_seq_len = qcfg.enable_event_gru ? max_ev : 0;
                        fin_q.event_stride = qcfg.enable_event_gru ? rk.replay_ring.max_events : 0;
                        fin_q.q_payoff = payoff_vec;
                        if constexpr (requires { fin_q.q_lane_lambda_opt; }) {
                            fin_q.q_lane_lambda_opt = cfg.multi_lambda ? rk.lane_lambda : nullptr;
                            fin_q.q_utility_mode = cfg.utility_mode;
                        }
                        V72ForwardOutput fout_q{};
                        v72_model_forward(rk.privq, rk.ws_q, fin_q, fout_q, true, rk.stream);
                        if (!pure_vhead_rr_step) {
                            if (!gh200_skip_q_tgt_memset) {
                                ck(cudaMemsetAsync(
                                       rk.qt_mb,
                                       0,
                                       static_cast<Sz>(tc_eff) * 4U,
                                       rk.stream
                                   ),
                                   "ddp rr qt");
                            }
                            ck(cudaMemsetAsync(
                                   rk.qm_mb,
                                   0,
                                   static_cast<Sz>(tc_eff) * 4U,
                                   rk.stream
                               ),
                               "ddp rr qm");
                            if (cfg.dist_q_rank4) {
                                if (!gh200_skip_q_tgt_memset) {
                                    ck(cudaMemsetAsync(
                                           rk.qrk4_t_mb,
                                           0,
                                           static_cast<Sz>(tc_eff) * 16U,
                                           rk.stream
                                       ),
                                       "ddp rr qrt");
                                }
                                ck(cudaMemsetAsync(
                                       rk.qrk4_m_mb,
                                       0,
                                       static_cast<Sz>(tc_eff) * 4U,
                                       rk.stream
                                   ),
                                   "ddp rr qrm");
                                if (qboost4_active) {
                                    if (!gh200_skip_q_tgt_memset) {
                                        ck(cudaMemsetAsync(
                                               rk.qrk4_opp_t_mb,
                                               0,
                                               static_cast<Sz>(tc_eff) * 48U,
                                               rk.stream
                                           ),
                                           "ddp rr qrot");
                                    }
                                    ck(cudaMemsetAsync(
                                           rk.qrk4_opp_m_mb,
                                           0,
                                           static_cast<Sz>(tc_eff) * 4U,
                                           rk.stream
                                       ),
                                       "ddp rr qrom");
                                }
                            }
                            launch_v72_scatter_chosen_q_targets(
                                b_eff,
                                {fin_q.offsets,
                                 fin_q.legal_count,
                                 rk.replay_ring.chosen_idx + su * b,
                                 rk.replay_ring.ret + su * b,
                                 rk.qt_mb,
                                 rk.qm_mb,
                                 cfg.dist_q_rank4 ? (rk.replay_ring.rank4_soft_tgt + su * b * 16U)
                                                  : nullptr,
                                 cfg.dist_q_rank4 ? rk.qrk4_t_mb : nullptr,
                                 cfg.dist_q_rank4 ? rk.qrk4_m_mb : nullptr,
                                 qboost4_active ? rk.qrk4_opp_t_mb : nullptr,
                                 qboost4_active ? rk.qrk4_opp_m_mb : nullptr,
                                 B,
                                 rk.tv_ring.enabled()},
                                rk.stream
                            );
                        }
                        V72LossTargets qt{};
                        qt.q_targets = pure_vhead_rr_step ? nullptr : rk.qt_mb;
                        qt.q_mask = pure_vhead_rr_step ? nullptr : rk.qm_mb;
                        qt.q_weight =
                            (cfg.dist_q_rank4 ? (cfg.q_mse_weight * inv_rmb_w) : inv_rmb_w) *
                            w_mult;
                        qt.q_huber_delta = cfg.q_huber_delta;
                        qt.q_rank4_soft_targets =
                            (cfg.dist_q_rank4 && !pure_vhead_rr_step) ? rk.qrk4_t_mb : nullptr;
                        qt.q_rank4_mask =
                            (cfg.dist_q_rank4 && !pure_vhead_rr_step) ? rk.qrk4_m_mb : nullptr;
                        qt.q_rank4_weight =
                            cfg.dist_q_rank4 ? (cfg.q_rk4_weight * inv_rmb_w * w_mult) : 0.0F;
                        qt.q_rank4_opp_soft_targets = qboost4_active ? rk.qrk4_opp_t_mb : nullptr;
                        qt.q_rank4_opp_mask = qboost4_active ? rk.qrk4_opp_m_mb : nullptr;
                        qt.fix_qmse_jacobian = cfg.fix_qmse_jacobian;
                        qt.rank4_soft_targets = rk.replay_ring.rank4_soft_tgt + su * b * 16U;
                        qt.rank4_weight = std::max(cfg.rank4_weight, 1.0F) * inv_rmb_w * w_mult;
                        qt.hlgauss_targets = rk.replay_ring.hlgauss_tgt + su * b;
                        qt.hlgauss_mask = rk.replay_ring.hlgauss_mask + su * b;
                        qt.hlgauss_weight = cfg.hlgauss_weight * inv_rmb_w * w_mult;
                        if constexpr (requires { qt.q_lane_lambda_opt; }) {
                            qt.q_lane_lambda_opt = cfg.multi_lambda ? rk.lane_lambda : nullptr;
                            qt.q_utility_mode = cfg.utility_mode;
                        }
                        v72_model_backward_and_loss(
                            rk.privq,
                            rk.ws_q,
                            fin_q,
                            qt,
                            rk.replay_cl7,
                            rk.stream
                        );
                    }
                });
                ddp.allreduce_sum_f32(q_gbufs, q_numel, streams);
                ++q_step;
                run_ranks(devs, test_same_gpu, [&](int r) {
                    auto& rk = *ranks[static_cast<Sz>(r)];
                    if (cfg.use_muon) {
                        V72OptConfig ocfg{};
                        ocfg.lr_muon = cur_critic_lr * cfg.muon_lr_ratio;
                        ocfg.lr_adamw = cur_critic_lr;
                        ocfg.muon_wd =
                            (cfg.critic_muon_wd >= 0.0F) ? cfg.critic_muon_wd : cfg.muon_wd;
                        ocfg.adam_wd = cfg.critic_wd;
                        ocfg.max_grad_norm = cfg.max_grad_norm;
                        ocfg.v73_new_layer_lr_mult = cur_v73_lr_mult;
                        ocfg.l2_init_wd = cfg.critic_l2_init_wd;
                        ocfg.step_idx = q_step;
                        apply_muon_recipe_cfg_ddp(cfg, ocfg);
                        v72_model_optimizer_step(rk.privq, rk.opt_q_muon, rk.ws_q, ocfg, rk.stream);
                    } else {
                        const bool use_q_l2i =
                            (cfg.critic_l2_init_wd > 0.0F && rk.privq.init_f32 != nullptr);
                        step_adam(
                            rk.privq,
                            rk.qm,
                            rk.qv,
                            rk.qgn,
                            rk.qnf,
                            rk.q_wd_mask,
                            use_q_l2i ? rk.privq.init_f32 : nullptr,
                            cur_critic_lr,
                            use_q_l2i ? cfg.critic_l2_init_wd : cfg.critic_wd,
                            cfg.max_grad_norm,
                            q_step,
                            rk.stream
                        );
                    }
                    if (qcfg.enable_s3_equiv) {
                        v72_project_s3_equiv(rk.privq, rk.stream);
                    }
                });
            }
        }

        const bool replay_ran_this_gen =
            (ranks[0]->replay_ring.filled_waves >= 2 && cfg.critic_replay_passes > 0);

        // Read co-accumulated G1-TV zero-bootstrap critic losses across all ranks
        bool gh200_tv_loss_queued = false;
        if (tv_active_this_gen) {
            if (all_gh200) {
                if (want_log) {
                    for (int r = 0; r < W; ++r) {
                        auto& rkt = *ranks[static_cast<Sz>(r)];
                        ck(cudaSetDevice(rkt.dev), "ddp gh tv ldev");
                        ck(cudaMemcpyAsync(
                               rkt.gh_tv_loss_pin,
                               rkt.tv_ring.mb_loss7,
                               7U * sizeof(float),
                               cudaMemcpyDeviceToHost,
                               rkt.stream
                           ),
                           "ddp gh tv l7");
                    }
                    gh200_tv_loss_queued = true;
                }
            } else {
                float sum_tv_l[7]{};
                for (int r = 0; r < W; ++r) {
                    auto& rkt = *ranks[static_cast<Sz>(r)];
                    ck(cudaSetDevice(rkt.dev), "ddp tv ldev");
                    float h_tv_l[7]{};
                    ck(cudaMemcpyAsync(
                           h_tv_l,
                           rkt.tv_ring.mb_loss7,
                           7U * sizeof(float),
                           cudaMemcpyDeviceToHost,
                           rkt.stream
                       ),
                       "ddp tv l7");
                    ck(cudaStreamSynchronize(rkt.stream), "ddp tv lsync");
                    for (int k = 0; k < 7; ++k) {
                        sum_tv_l[k] += h_tv_l[k];
                    }
                }
                const float tv_norm = std::max(cfg.tv_critic_weight, 1.0e-4F) *
                    static_cast<float>(std::max(1, tv_mb_runs_this_gen));
                const float tv_mse_raw = cfg.dist_q_rank4 ? sum_tv_l[5] : sum_tv_l[1];
                const float tv_mse_div =
                    tv_norm * (cfg.dist_q_rank4 ? std::max(cfg.q_mse_weight, 1.0e-4F) : 1.0F);
                gen_tv_q_loss_total = sum_tv_l[1] / tv_norm;
                gen_tv_q_mse = tv_mse_raw / tv_mse_div;
                gen_tv_q_act_rk4_ce = cfg.dist_q_rank4
                    ? (sum_tv_l[4] / (tv_norm * std::max(cfg.q_rk4_weight, 1.0e-4F)))
                    : 0.0F;
                gen_tv_rk4_ce = sum_tv_l[2] / (tv_norm * tv_rk4_base);
                summary.last_tv_q_mse = gen_tv_q_mse;
                summary.last_tv_rk4_ce = gen_tv_rk4_ce;
            }
        }
        const double critic_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cr0)
                .count();

        // 4. EMA sync on all ranks (continuous EMA or NashPG periodic hard reference snapshot)
        const float eff_privq_ema =
            critic_only ? std::min(cfg.privq_ema_beta, 0.90F) : cfg.privq_ema_beta;
        // Sync on the first RL actor step (rl_gen == 1 / win_start_rl == 1) so
        // ref_reset_every > 1 never freezes the KL reference at gen-0 random noise.
        const bool sync_actor_ref =
            (cfg.ref_reset_every <= 0 || rl_gen == 1 || win_start_rl == 1 ||
             (rl_gen % cfg.ref_reset_every) == 0);
        const bool do_edm2_update = (!critic_only && do_opt_step && cfg.enable_edm2_ema);
        float edm2_b0 = 0.0F;
        float edm2_b1 = 0.0F;
        if (do_edm2_update) {
            ++edm2_step;
            edm2_b0 = edm2_power_ema_beta_ddp(edm2_step, edm2_gamma0);
            edm2_b1 = edm2_power_ema_beta_ddp(edm2_step, edm2_gamma1);
        }
        run_ranks(devs, test_same_gpu, [&](int r) {
            auto& rk = *ranks[static_cast<Sz>(r)];
            if (!critic_only && do_opt_step) {
                rk.actor.update_ema(cur_ema_beta, rk.stream);
                if (r == 0 && rk.eval_ema_f32 != nullptr) {
                    launch_v72_ema_update_f32(
                        rk.actor.total_numel,
                        rk.actor.master_f32,
                        rk.eval_ema_f32,
                        cfg.eval_ema_beta,
                        rk.stream
                    );
                }
                if (r == 0 && do_edm2_update && rk.actor_edm2_0_f32 != nullptr &&
                    rk.actor_edm2_1_f32 != nullptr) {
                    launch_v72_ema_update_f32(
                        rk.actor.total_numel,
                        rk.actor.master_f32,
                        rk.actor_edm2_0_f32,
                        edm2_b0,
                        rk.stream
                    );
                    launch_v72_ema_update_f32(
                        rk.actor.total_numel,
                        rk.actor.master_f32,
                        rk.actor_edm2_1_f32,
                        edm2_b1,
                        rk.stream
                    );
                }
                if (sync_actor_ref) {
                    ck(cudaMemcpyAsync(
                           rk.actor_ema.master_f32,
                           rk.actor.ema_f32,
                           a_numel * 4U,
                           cudaMemcpyDeviceToDevice,
                           rk.stream
                       ),
                       "ae");
                    rk.actor_ema.sync_bf16_from_f32(rk.stream);
                }
            }
            rk.privq.update_ema(eff_privq_ema, rk.stream);
            ck(cudaMemcpyAsync(
                   rk.privq_ema.master_f32,
                   rk.privq.ema_f32,
                   q_numel * 4U,
                   cudaMemcpyDeviceToDevice,
                   rk.stream
               ),
               "qe");
            rk.privq_ema.sync_bf16_from_f32(rk.stream);
            if (want_log && r == 0) {
                ck(cudaMemsetAsync(rk.ema_rd2, 0, 2U * sizeof(double), rk.stream), "ddp zemard2");
                launch_v72_param_rel_diff2(
                    rk.actor.total_numel,
                    rk.actor.master_f32,
                    rk.actor.ema_f32,
                    rk.ema_rd2,
                    rk.stream
                );
                ck(cudaMemsetAsync(rk.eg_norm_stats3, 0, 3U * sizeof(double), rk.stream),
                   "ddp zegn3");
                if (acfg.enable_event_gru && rk.actor.f32.eg_dw1_w != nullptr &&
                    rk.actor.f32.eg_dw2_w != nullptr && rk.actor.f32.eg_gru_wx != nullptr &&
                    rk.actor.f32.eg_gru_wh != nullptr) {
                    const Sz dw_n =
                        static_cast<Sz>(acfg.event_conv_k) * static_cast<Sz>(acfg.event_dim);
                    const Sz gru_n =
                        static_cast<Sz>(acfg.event_dim) * 3U * static_cast<Sz>(acfg.event_dim);
                    const Sz max_n = std::max(dw_n, gru_n);
                    const unsigned int eg_blks =
                        static_cast<unsigned int>(std::min<Sz>(128U, (max_n + 255U) / 256U));
                    if (eg_blks > 0U) {
                        v72_ddp_event_gru_norm_kernel<<<eg_blks, 256U, 0U, rk.stream>>>(
                            {rk.actor.f32.eg_dw1_w,
                             rk.actor.f32.eg_dw2_w,
                             rk.actor.f32.eg_gru_wx,
                             rk.actor.f32.eg_gru_wh,
                             rk.eg_norm_stats3,
                             dw_n,
                             gru_n}
                        );
                        ck(cudaGetLastError(), "ddp event_gru_norm");
                    }
                }
            }
        });
        summary.gens_done = gen;
        gen_imag_deal_n = 0;
        if (cfg.imag_deal_m > 0) {
            for (int r = 0; r < W; ++r) {
                gen_imag_deal_n += ranks[static_cast<Sz>(r)]->gen_imag_deal_n;
            }
            summary.last_imag_deal_n = gen_imag_deal_n;
        }
        if (vr2_active) {
            double sum_gram[kV72Vr2GramDoubles]{};
            for (int r = 0; r < W; ++r) {
                auto& rk = *ranks[static_cast<Sz>(r)];
                ck(cudaSetDevice(rk.dev), "ddp vr2 dev");
                ck(cudaEventSynchronize(rk.aivat_gram_ev), "ddp sync vr2 gram");
                for (int i = 0; i < kV72Vr2GramDoubles; ++i) {
                    sum_gram[i] += rk.h_aivat_gram_pin[i];
                }
            }
            if (!has_aivat_gram) {
                for (int i = 0; i < kV72Vr2GramDoubles; ++i) {
                    ema_aivat_gram[i] = sum_gram[i];
                }
                has_aivat_gram = true;
            } else {
                for (int i = 0; i < kV72Vr2GramDoubles; ++i) {
                    ema_aivat_gram[i] = 0.85 * ema_aivat_gram[i] + 0.15 * sum_gram[i];
                }
            }
            float shared_w[kV72Vr2RidgeDim]{};
            last_aivat_w_l2 =
                v72_solve_vr2_ridge_corr(ema_aivat_gram, kV72Vr2RidgeDim, shared_w, 4.0F, 0.002);
            if (cfg.imag_deal_m > 0 &&
                ema_aivat_gram[kV72AivatChannels * kV72Vr2RidgeDim + kV72AivatChannels] <=
                    1.0e-12) {
                shared_w[kV72AivatChannels] = init_w_ch20;
            }
            summary.last_aivat_w_l2 = last_aivat_w_l2;
            run_ranks(devs, test_same_gpu, [&](int r) {
                auto& rk = *ranks[static_cast<Sz>(r)];
                for (int i = 0; i < kV72Vr2RidgeDim; ++i) {
                    rk.h_aivat_w_pin[i] = shared_w[i];
                }
                ck(cudaMemcpyAsync(
                       rk.aivat_w_lag,
                       rk.h_aivat_w_pin,
                       static_cast<Sz>(kV72Vr2RidgeDim) * sizeof(float),
                       cudaMemcpyHostToDevice,
                       rk.stream
                   ),
                   "ddp h2d vr2 w");
            });
        }

        if (all_gh200 && gh200_ep0_pending) {
            auto& r0 = *ranks[0];
            ck(cudaSetDevice(r0.dev), "ddp gh ep0 dev");
            ck(cudaEventSynchronize(r0.gh_ep0_ev), "ddp gh ep0 sync");
            gen_ep0_kl = r0.gh_ep0_pin[3] / std::max(1.0F, r0.gh_ep0_pin[4]);
            summary.max_ep0_init_kl = std::max(summary.max_ep0_init_kl, std::fabs(gen_ep0_kl));
            gh200_ep0_pending = false;
        }
        if (want_log) {
            if (ranks[0]->tv_ring.enabled() && gen_tv_calib_fill > 0) {
                double u_mse_tot = 0.0;
                double u_ce_tot = 0.0;
                int u_cnt_tot = 0;
                for (int r = 0; r < W; ++r) {
                    if (tv_rank_calib_fills[static_cast<Sz>(r)] <= 0) {
                        continue;
                    }
                    auto& rku = *ranks[static_cast<Sz>(r)];
                    ck(cudaSetDevice(rku.dev), "ddp tv unif dev");
                    ++rku.rng;
                    const bool pure_vhead_tv =
                        (cfg.q_rk4_weight <= 0.0F && cfg.q_mse_weight <= 0.0F);
                    const auto uev = detail::v72_eval_tv_uniform_ema(
                        rku.tv_ring,
                        rku.privq_ema,
                        rku.ws_q,
                        payoff_vec,
                        tv_rank_calib_fills[static_cast<Sz>(r)],
                        cfg.seed,
                        rku.rng,
                        make_v72_rng_stream(V72RngDomain::TvGather, r, 1),
                        rku.stream,
                        cfg.multi_lambda,
                        cfg.utility_mode,
                        cfg.uma_lambda,
                        pure_vhead_tv
                    );
                    if (uev.count > 0) {
                        u_mse_tot +=
                            static_cast<double>(uev.q_mse) * static_cast<double>(uev.count);
                        u_ce_tot +=
                            static_cast<double>(uev.rk4_ce) * static_cast<double>(uev.count);
                        u_cnt_tot += uev.count;
                    }
                }
                gen_tv_unif = detail::V72TvUniformEval{};
                if (u_cnt_tot > 0) {
                    gen_tv_unif.count = u_cnt_tot;
                    gen_tv_unif.q_mse =
                        static_cast<float>(u_mse_tot / static_cast<double>(u_cnt_tot));
                    gen_tv_unif.rk4_ce =
                        static_cast<float>(u_ce_tot / static_cast<double>(u_cnt_tot));
                    summary.last_tv_unif_q_mse = gen_tv_unif.q_mse;
                    summary.last_tv_unif_rk4_ce = gen_tv_unif.rk4_ce;
                    summary.last_tv_unif_n = gen_tv_unif.count;
                }
            }
            // Global exact reduction across ALL W ranks (never report rank-0 alone as global!).
            double g_reg6[6]{};
            double g_rll2[2]{};
            double g_ppod6[6]{};
            double g_cl7[7]{};
            double g_al7[7]{};
            double g_rcl7[7]{};
            double g_cev6[6]{};
            double g_stage_ev15[15]{};
            double g_cat_ent8[8]{};
            U64 g_style7[7]{};
            U64 g_game4[4]{};
            float g_max_agn_sq = 0.0F;
            float g_max_agn_a_sq = 0.0F;
            float g_max_agn_b_sq = 0.0F;
            float g_max_cgn_sq = 0.0F;
            float g_max_cgn_a_sq = 0.0F;
            float g_max_cgn_b_sq = 0.0F;
            U64 g_actor_nf = 0ULL;
            U64 g_critic_nf = 0ULL;
            auto enqueue_rank_log_d2h = [&](RlRank& rkl, int r_idx) {
                ck(cudaSetDevice(rkl.dev), "ddp rl log dev");
                if (!critic_only) {
                    ck(cudaMemcpyAsync(
                           rkl.h_m16,
                           rkl.reg6,
                           6U * 4U,
                           cudaMemcpyDeviceToHost,
                           rkl.stream
                       ),
                       "ddp reg6");
                    ck(cudaMemcpyAsync(
                           rkl.h_m16 + 6,
                           rkl.rll2,
                           2U * 4U,
                           cudaMemcpyDeviceToHost,
                           rkl.stream
                       ),
                       "ddp rll2");
                    ck(cudaMemcpyAsync(
                           rkl.h_m16 + 15,
                           rkl.ppod6,
                           6U * 4U,
                           cudaMemcpyDeviceToHost,
                           rkl.stream
                       ),
                       "ddp ppod6");
                    const float* agn_base =
                        cfg.use_muon ? rkl.opt_a_muon.grad_norm_sq_dev : rkl.agn;
                    const U32* anf_p = (cfg.use_muon ? rkl.opt_a_muon.nonfinite_dev : rkl.anf) + 1;
                    ck(cudaMemcpyAsync(
                           rkl.h_m16 + 21,
                           agn_base + 4,
                           4U * 4U,
                           cudaMemcpyDeviceToHost,
                           rkl.stream
                       ),
                       "ddp agn4");
                    ck(cudaMemcpyAsync(
                           rkl.h_m16 + 31,
                           rkl.al7,
                           7U * 4U,
                           cudaMemcpyDeviceToHost,
                           rkl.stream
                       ),
                       "ddp al7");
                    ck(cudaMemcpyAsync(
                           rkl.h_u16 + 12,
                           anf_p,
                           4U,
                           cudaMemcpyDeviceToHost,
                           rkl.stream
                       ),
                       "ddp anf");
                } else {
                    for (int k = 0; k < 56; ++k) {
                        rkl.h_m16[k] = 0.0F;
                    }
                    rkl.h_u16[12] = 0U;
                }
                const float* qgn_base = cfg.use_muon ? rkl.opt_q_muon.grad_norm_sq_dev : rkl.qgn;
                const U32* qnf_p = (cfg.use_muon ? rkl.opt_q_muon.nonfinite_dev : rkl.qnf) + 1;
                ck(cudaMemcpyAsync(
                       rkl.h_m16 + 8,
                       rkl.cl7,
                       7U * 4U,
                       cudaMemcpyDeviceToHost,
                       rkl.stream
                   ),
                   "ddp cl7");
                ck(cudaMemcpyAsync(
                       rkl.h_m16 + 26,
                       qgn_base + 4,
                       4U * 4U,
                       cudaMemcpyDeviceToHost,
                       rkl.stream
                   ),
                   "ddp qgn4");
                ck(cudaMemcpyAsync(
                       rkl.h_m16 + 39,
                       rkl.replay_cl7,
                       7U * 4U,
                       cudaMemcpyDeviceToHost,
                       rkl.stream
                   ),
                   "ddp rcl7");
                ck(cudaMemcpyAsync(
                       rkl.h_diag_f64,
                       rkl.critic_ev6,
                       6U * sizeof(double),
                       cudaMemcpyDeviceToHost,
                       rkl.stream
                   ),
                   "ddp cev6");
                if (r_idx == 0) {
                    ck(cudaMemcpyAsync(
                           rkl.h_diag_f64 + 6,
                           rkl.ema_rd2,
                           2U * sizeof(double),
                           cudaMemcpyDeviceToHost,
                           rkl.stream
                       ),
                       "ddp emard2");
                    ck(cudaMemcpyAsync(
                           rkl.h_diag_f64 + 31,
                           rkl.eg_norm_stats3,
                           3U * sizeof(double),
                           cudaMemcpyDeviceToHost,
                           rkl.stream
                       ),
                       "ddp egn3");
                }
                ck(cudaMemcpyAsync(
                       rkl.h_diag_f64 + 8,
                       rkl.stage_critic_ev15,
                       15U * sizeof(double),
                       cudaMemcpyDeviceToHost,
                       rkl.stream
                   ),
                   "ddp scev15");
                ck(cudaMemcpyAsync(
                       rkl.h_diag_f64 + 23,
                       rkl.cat_ent_stats8,
                       8U * sizeof(double),
                       cudaMemcpyDeviceToHost,
                       rkl.stream
                   ),
                   "ddp cent8");
                ck(cudaMemcpyAsync(
                       rkl.h_u16 + 1,
                       rkl.style7,
                       7U * 4U,
                       cudaMemcpyDeviceToHost,
                       rkl.stream
                   ),
                   "ddp st7");
                ck(cudaMemcpyAsync(
                       rkl.h_u16 + 8,
                       rkl.game4,
                       4U * 4U,
                       cudaMemcpyDeviceToHost,
                       rkl.stream
                   ),
                   "ddp gm4");
                ck(cudaMemsetAsync(rkl.game4, 0, 4U * sizeof(U32), rkl.stream), "ddp zero gm4");
                ck(cudaMemcpyAsync(rkl.h_u16 + 13, qnf_p, 4U, cudaMemcpyDeviceToHost, rkl.stream),
                   "ddp qnf");
                U32* anf_rst = cfg.use_muon ? rkl.opt_a_muon.nonfinite_dev : rkl.anf;
                U32* qnf_rst = cfg.use_muon ? rkl.opt_q_muon.nonfinite_dev : rkl.qnf;
                if (anf_rst != nullptr) {
                    ck(cudaMemsetAsync(anf_rst + 1, 0, sizeof(U32), rkl.stream), "ddp zero anf");
                }
                if (qnf_rst != nullptr) {
                    ck(cudaMemsetAsync(qnf_rst + 1, 0, sizeof(U32), rkl.stream), "ddp zero qnf");
                }
            };
            auto accum_rank_log = [&](const RlRank& rkl) {
                for (int k = 0; k < 6; ++k) {
                    g_reg6[k] += static_cast<double>(rkl.h_m16[k]);
                    g_ppod6[k] += static_cast<double>(rkl.h_m16[15 + k]);
                    g_cev6[k] += rkl.h_diag_f64[k];
                }
                for (int k = 0; k < 15; ++k) {
                    g_stage_ev15[k] += rkl.h_diag_f64[8 + k];
                }
                for (int k = 0; k < 8; ++k) {
                    g_cat_ent8[k] += rkl.h_diag_f64[23 + k];
                }
                for (int k = 0; k < 7; ++k) {
                    g_style7[k] += static_cast<U64>(rkl.h_u16[1 + k]);
                    g_cl7[k] += static_cast<double>(rkl.h_m16[8 + k]);
                    g_al7[k] += static_cast<double>(rkl.h_m16[31 + k]);
                    g_rcl7[k] += static_cast<double>(rkl.h_m16[39 + k]);
                }
                for (int k = 0; k < 2; ++k) {
                    g_rll2[k] += static_cast<double>(rkl.h_m16[6 + k]);
                }
                for (int k = 0; k < 4; ++k) {
                    g_game4[k] += static_cast<U64>(rkl.h_u16[8 + k]);
                }
                g_max_agn_sq = std::max(g_max_agn_sq, rkl.h_m16[21 + 0]);
                g_max_agn_a_sq = std::max(g_max_agn_a_sq, rkl.h_m16[21 + 1]);
                g_max_agn_b_sq = std::max(g_max_agn_b_sq, rkl.h_m16[21 + 2]);
                g_max_cgn_sq = std::max(g_max_cgn_sq, rkl.h_m16[26 + 0]);
                g_max_cgn_a_sq = std::max(g_max_cgn_a_sq, rkl.h_m16[26 + 1]);
                g_max_cgn_b_sq = std::max(g_max_cgn_b_sq, rkl.h_m16[26 + 2]);
                // After allreduce_sum_f32, every rank observes identical nonfinite steps;
                // take max across ranks instead of W-summing (avoids 4x overcount on 4x GH200).
                g_actor_nf = std::max(g_actor_nf, static_cast<U64>(rkl.h_u16[12]));
                g_critic_nf = std::max(g_critic_nf, static_cast<U64>(rkl.h_u16[13]));
            };
            if (all_gh200) {
                for (int r = 0; r < W; ++r) {
                    enqueue_rank_log_d2h(*ranks[static_cast<Sz>(r)], r);
                }
                float sum_tv_l[7]{};
                for (int r = 0; r < W; ++r) {
                    auto& rkl = *ranks[static_cast<Sz>(r)];
                    ck(cudaSetDevice(rkl.dev), "ddp gh log sync dev");
                    ck(cudaStreamSynchronize(rkl.stream), "ddp rl log sync");
                    accum_rank_log(rkl);
                    if (gh200_tv_loss_queued) {
                        for (int k = 0; k < 7; ++k) {
                            sum_tv_l[k] += rkl.gh_tv_loss_pin[k];
                        }
                    }
                }
                if (gh200_tv_loss_queued) {
                    const float tv_norm = std::max(cfg.tv_critic_weight, 1.0e-4F) *
                        static_cast<float>(std::max(1, tv_mb_runs_this_gen));
                    const float tv_mse_raw = cfg.dist_q_rank4 ? sum_tv_l[5] : sum_tv_l[1];
                    const float tv_mse_div =
                        tv_norm * (cfg.dist_q_rank4 ? std::max(cfg.q_mse_weight, 1.0e-4F) : 1.0F);
                    gen_tv_q_loss_total = sum_tv_l[1] / tv_norm;
                    gen_tv_q_mse = tv_mse_raw / tv_mse_div;
                    gen_tv_q_act_rk4_ce = cfg.dist_q_rank4
                        ? (sum_tv_l[4] / (tv_norm * std::max(cfg.q_rk4_weight, 1.0e-4F)))
                        : 0.0F;
                    gen_tv_rk4_ce = sum_tv_l[2] / (tv_norm * tv_rk4_base);
                    summary.last_tv_q_mse = gen_tv_q_mse;
                    summary.last_tv_rk4_ce = gen_tv_rk4_ce;
                }
            } else {
                for (int r = 0; r < W; ++r) {
                    auto& rkl = *ranks[static_cast<Sz>(r)];
                    enqueue_rank_log_d2h(rkl, r);
                    ck(cudaStreamSynchronize(rkl.stream), "ddp rl log sync");
                    accum_rank_log(rkl);
                }
            }

            const double gen_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_gen0)
                    .count();
            const float gen_ms_p95 = rolling_p95_ddp(win_gen_ms, static_cast<float>(gen_ms));
            const double n_act = std::max(1.0, g_reg6[4]);
            const float kl_ema = critic_only ? 0.0F : static_cast<float>(g_reg6[0] / n_act);
            const float kl_bc =
                (critic_only || !want_bc_fwd) ? 0.0F : static_cast<float>(g_reg6[1] / n_act);
            const float ent = critic_only ? 0.0F : static_cast<float>(g_reg6[2] / n_act);
            const float approx_kl = critic_only ? 0.0F : static_cast<float>(g_reg6[3] / n_act);
            const float all_act_l =
                critic_only ? 0.0F : static_cast<float>(g_rll2[0] / static_cast<double>(act_div));
            const float dapo_l =
                critic_only ? 0.0F : static_cast<float>(g_rll2[1] / static_cast<double>(act_div));
            const double pd_n = std::max(1.0, g_ppod6[2]);
            const float clip_f = critic_only ? 0.0F : static_cast<float>(g_ppod6[0] / pd_n);
            const float dclip_f = critic_only ? 0.0F : static_cast<float>(g_ppod6[1] / pd_n);
            const float adv_m = critic_only ? 0.0F : static_cast<float>(g_ppod6[3] / pd_n);
            const float adv_std = critic_only
                ? 0.0F
                : static_cast<float>(std::sqrt(
                      std::max(0.0, (g_ppod6[4] / pd_n) - static_cast<double>(adv_m) * adv_m)
                  ));
            const float rdev_m = critic_only ? 0.0F : static_cast<float>(g_ppod6[5] / pd_n);
            const bool actor_stepped = (!critic_only && do_opt_step);
            const float agn = actor_stepped ? std::sqrt(std::max(0.0F, g_max_agn_sq)) : 0.0F;
            const float agn_a = actor_stepped ? std::sqrt(std::max(0.0F, g_max_agn_a_sq)) : 0.0F;
            const float agn_b = actor_stepped ? std::sqrt(std::max(0.0F, g_max_agn_b_sq)) : 0.0F;
            const float cgn = std::sqrt(std::max(0.0F, g_max_cgn_sq));
            const float cgn_a = std::sqrt(std::max(0.0F, g_max_cgn_a_sq));
            const float cgn_b = std::sqrt(std::max(0.0F, g_max_cgn_b_sq));
            const float agn_p95 = rolling_p95_ddp(win_agn, agn);
            const float cgn_p95 = rolling_p95_ddp(win_cgn, cgn);
            const float clip_p95 = rolling_p95_ddp(win_clip, clip_f);
            const U64 actor_nf = g_actor_nf;
            const U64 critic_nf = g_critic_nf;
            const U64 nf_gen = actor_nf + critic_nf;
            summary.nonfinite_steps += nf_gen;

            const float actor_loss_rk4 =
                (!critic_only && !eff_skip_actor_vh && eff_actor_rk4_w > 0.0F)
                ? static_cast<float>(g_al7[2] / (static_cast<double>(act_div) * eff_actor_rk4_w))
                : 0.0F;
            const float actor_loss_hlg =
                (!critic_only && !eff_skip_actor_vh && eff_actor_hlg_w > 0.0F)
                ? static_cast<float>(g_al7[3] / (static_cast<double>(act_div) * eff_actor_hlg_w))
                : 0.0F;
            const float actor_loss_b1 = (!critic_only && cfg.b1_weight > 0.0F)
                ? static_cast<float>(g_al7[4] / (static_cast<double>(act_div) * cfg.b1_weight))
                : 0.0F;
            const float actor_loss_b2a = (!critic_only && cfg.b2_weight > 0.0F)
                ? static_cast<float>(g_al7[5] / (static_cast<double>(act_div) * cfg.b2_weight))
                : 0.0F;
            const float actor_loss_b2b = (!critic_only && cfg.b2_weight > 0.0F)
                ? static_cast<float>(g_al7[6] / (static_cast<double>(act_div) * cfg.b2_weight))
                : 0.0F;

            float critic_ev = 0.0F;
            float critic_bias = 0.0F;
            if (g_cev6[5] > 1.0) {
                const double mean_y = g_cev6[0] / g_cev6[5];
                const double var_y = std::max(0.0, g_cev6[1] / g_cev6[5] - mean_y * mean_y);
                const double bias_d = g_cev6[3] / g_cev6[5];
                const double var_e = std::max(0.0, g_cev6[4] / g_cev6[5] - bias_d * bias_d);
                critic_bias = static_cast<float>(bias_d);
                critic_ev = (var_y > 1.0e-12) ? static_cast<float>(1.0 - var_e / var_y) : 0.0F;
            }
            const double ema_d2 = std::max(0.0, ranks[0]->h_diag_f64[6]);
            const double ema_w2 = ranks[0]->h_diag_f64[7];
            const float actor_ema_rel_diff =
                (ema_w2 > 1.0e-20) ? static_cast<float>(std::sqrt(ema_d2 / ema_w2)) : 0.0F;
            auto calc_ddp_stage_ev =
                [](const double* st5, float& ev_out, float& bias_out) noexcept {
                    const double cnt = st5[4];
                    if (cnt > 1.0) {
                        const double mean_y = st5[0] / cnt;
                        const double var_y = std::max(0.0, st5[1] / cnt - mean_y * mean_y);
                        const double bias_d = st5[2] / cnt;
                        const double var_e = std::max(0.0, st5[3] / cnt - bias_d * bias_d);
                        bias_out = static_cast<float>(bias_d);
                        ev_out = (var_y > 1.0e-12) ? static_cast<float>(1.0 - var_e / var_y) : 0.0F;
                    } else if (cnt > 0.0) {
                        bias_out = static_cast<float>(st5[2] / cnt);
                        ev_out = 0.0F;
                    }
                };
            float critic_ev_east = 0.0F;
            float critic_ev_south = 0.0F;
            float critic_ev_s4 = 0.0F;
            float critic_bias_east = 0.0F;
            float critic_bias_south = 0.0F;
            float critic_bias_s4 = 0.0F;
            calc_ddp_stage_ev(g_stage_ev15, critic_ev_east, critic_bias_east);
            calc_ddp_stage_ev(g_stage_ev15 + 5, critic_ev_south, critic_bias_south);
            calc_ddp_stage_ev(g_stage_ev15 + 10, critic_ev_s4, critic_bias_s4);
            float ent_cat[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            for (int k = 0; k < 4; ++k) {
                const double ce_cnt = g_cat_ent8[4 + k];
                ent_cat[k] = (ce_cnt > 0.0) ? static_cast<float>(g_cat_ent8[k] / ce_cnt) : 0.0F;
            }
            const double eg_dw2 = std::max(0.0, ranks[0]->h_diag_f64[31]);
            const double eg_wx2 = std::max(0.0, ranks[0]->h_diag_f64[32]);
            const double eg_wh2 = std::max(0.0, ranks[0]->h_diag_f64[33]);
            const float event_gru_wx_norm = static_cast<float>(std::sqrt(eg_wx2));
            const float event_gru_wh_norm = static_cast<float>(std::sqrt(eg_wh2));
            const float event_gru_norm = static_cast<float>(std::sqrt(eg_dw2 + eg_wx2 + eg_wh2));

            const float cr_div = static_cast<float>(std::max(1, cfg.critic_epochs * num_mb_critic));
            const float ro_div = cr_div * std::max(eff_ro_w, 1.0e-4F);
            const float q_loss_total =
                skip_ro_critic ? gen_tv_q_loss_total : (static_cast<float>(g_cl7[1]) / ro_div);
            const float q_mse_pure = skip_ro_critic
                ? gen_tv_q_mse
                : (cfg.dist_q_rank4 ? (static_cast<float>(g_cl7[5]) /
                                       (ro_div * std::max(cfg.q_mse_weight, 1.0e-4F)))
                                    : q_loss_total);
            const float q_act_rk4_ce = skip_ro_critic
                ? gen_tv_q_act_rk4_ce
                : (cfg.dist_q_rank4 ? (static_cast<float>(g_cl7[4]) /
                                       (ro_div * std::max(cfg.q_rk4_weight, 1.0e-4F)))
                                    : 0.0F);
            const float q_mse = q_mse_pure;
            const float q_rk4 = skip_ro_critic
                ? gen_tv_rk4_ce
                : (static_cast<float>(g_cl7[2]) / (ro_div * std::max(cfg.rank4_weight, 1.0F)));
            const float q_hlg = skip_ro_critic
                ? 0.0F
                : (static_cast<float>(g_cl7[3]) / (ro_div * std::max(cfg.hlgauss_weight, 1.0e-4F)));
            const float rpl_div = static_cast<float>(std::max(1, cfg.critic_replay_passes));
            const float replay_q_mse = replay_ran_this_gen
                ? (cfg.dist_q_rank4 ? (static_cast<float>(g_rcl7[5]) /
                                       (rpl_div * std::max(cfg.q_mse_weight, 1.0e-4F)))
                                    : (static_cast<float>(g_rcl7[1]) / rpl_div))
                : 0.0F;
            const float replay_rk4 = replay_ran_this_gen
                ? (static_cast<float>(g_rcl7[2]) / (rpl_div * std::max(cfg.rank4_weight, 1.0F)))
                : 0.0F;
            const float replay_hlg = replay_ran_this_gen
                ? (static_cast<float>(g_rcl7[3]) /
                   (rpl_div * std::max(cfg.hlgauss_weight, 1.0e-4F)))
                : 0.0F;
            summary.actor_opt_steps = static_cast<U64>(a_step);
            summary.critic_opt_steps = static_cast<U64>(q_step);
            const double st_dec = std::max(1.0, static_cast<double>(g_style7[0]));
            const float win_ch_r = static_cast<float>(static_cast<double>(g_style7[1]) / st_dec);
            const float win_legal_r = static_cast<float>(static_cast<double>(g_style7[6]) / st_dec);
            const float win_take_r = (g_style7[6] > 0ULL)
                ? std::min(
                      1.0F,
                      static_cast<float>(
                          static_cast<double>(g_style7[1]) / static_cast<double>(g_style7[6])
                      )
                  )
                : 1.0F;
            const float riichi_r = static_cast<float>(
                static_cast<double>(g_style7[2]) / std::max(1.0, static_cast<double>(g_style7[5]))
            );
            const float call_r = static_cast<float>(
                static_cast<double>(g_style7[3]) / std::max(1.0, static_cast<double>(g_style7[4]))
            );
            const U64 hc_gen = g_game4[0];
            const U64 ky_gen = g_game4[1];
            hc_total += hc_gen;
            ky_total += ky_gen;
            const float dealin_k = static_cast<float>(
                static_cast<double>(g_game4[2]) / std::max(1.0, static_cast<double>(g_game4[1]))
            );
            const float tsumo_k = static_cast<float>(
                static_cast<double>(g_game4[3]) / std::max(1.0, static_cast<double>(g_game4[1]))
            );

            summary.last_kl_ema = kl_ema;
            summary.last_kl_bc = kl_bc;
            summary.last_entropy = ent;
            summary.last_q_mse = q_mse;
            summary.last_q_mse_pure = q_mse_pure;
            summary.last_q_act_rk4_ce = q_act_rk4_ce;
            summary.last_clip_frac = clip_f;
            summary.last_actor_grad_norm = agn;
            summary.last_critic_grad_norm = cgn;
            summary.last_actor_loss_b1 = actor_loss_b1;
            summary.last_actor_loss_b2a = actor_loss_b2a;
            summary.last_actor_loss_b2b = actor_loss_b2b;
            summary.last_actor_loss_rk4 = actor_loss_rk4;
            summary.last_actor_loss_hlg = actor_loss_hlg;
            summary.last_actor_grad_norm_a = agn_a;
            summary.last_actor_grad_norm_b = agn_b;
            summary.last_critic_grad_norm_a = cgn_a;
            summary.last_critic_grad_norm_b = cgn_b;
            summary.last_critic_ev = critic_ev;
            summary.last_critic_bias = critic_bias;
            summary.last_actor_ema_rel_diff = actor_ema_rel_diff;
            summary.last_win_take_ratio = win_take_r;
            summary.last_critic_ev_east = critic_ev_east;
            summary.last_critic_ev_south = critic_ev_south;
            summary.last_critic_ev_s4 = critic_ev_s4;
            summary.last_critic_bias_east = critic_bias_east;
            summary.last_critic_bias_south = critic_bias_south;
            summary.last_critic_bias_s4 = critic_bias_s4;
            summary.last_ent_disc = ent_cat[0];
            summary.last_ent_riichi = ent_cat[1];
            summary.last_ent_meld = ent_cat[2];
            summary.last_ent_other = ent_cat[3];
            summary.last_event_gru_norm = event_gru_norm;
            const double sec =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            summary.decisions_per_sec =
                (sec > 1.0e-6) ? (static_cast<double>(session_decisions) / sec) : 0.0;
            std::printf(
                "[ddp gen %4d/%d] aq=%.2f ep0_kl=%.2e kl_ema=%.4f ent=%.3f adv=%+.4f clip=%.3f "
                "gn=%.2f/%.2f q_mse=%.4f rk4=%.4f fork_s=%.2f/%.0f%% call=%.1f%% dl=%.2f %.0f "
                "dec/s (%dxGPU)\n",
                gen,
                cfg.gens,
                alpha_q,
                gen_ep0_kl,
                kl_ema,
                ent,
                adv_m,
                clip_f,
                agn,
                cgn,
                q_mse,
                q_rk4,
                ema_fork_slope,
                100.0F * ema_fork_sign,
                100.0F * call_r,
                dealin_k,
                summary.decisions_per_sec,
                W
            );
            std::fflush(stdout);
            if (logf) {
                logf << "{\"gen\":" << gen << ",\"gpus\":" << W
                     << ",\"decisions\":" << summary.total_decisions << ",\"alpha_q\":" << alpha_q
                     << ",\"gamma\":" << eff_gamma << ",\"gae_lambda\":" << cfg.gae_lambda
                     << ",\"kl_old_beta\":" << cfg.kl_old_beta << ",\"kl_unif\":" << cur_kl_unif
                     << ",\"rollout_accum\":" << r_accum
                     << ",\"critic_replay_gens\":" << cfg.critic_replay_gens
                     << ",\"critic_replay_passes\":" << cfg.critic_replay_passes
                     << ",\"dr_cv\":" << (cfg.dr_control_variate ? "true" : "false")
                     << ",\"cstar_discard\":" << cstar_cat[0]
                     << ",\"cstar_riichi\":" << cstar_cat[1] << ",\"cstar_call\":" << cstar_cat[2]
                     << ",\"cstar_other\":" << cstar_cat[3] << ",\"cstar_opp\":" << cstar_opp
                     << ",\"opp_cv_scale\":" << cur_opp_cv_scale << ",\"edm2_step\":" << edm2_step
                     << ",\"reading_w\":" << cur_reading_target_w
                     << ",\"aivat_in_rl\":" << (cfg.aivat_in_rl ? "true" : "false")
                     << ",\"aivat_w_l2\":" << last_aivat_w_l2
                     << ",\"imag_deal_m\":" << cfg.imag_deal_m
                     << ",\"imag_deal_n\":" << gen_imag_deal_n
                     << ",\"use_muon\":" << (cfg.use_muon ? "true" : "false")
                     << ",\"utility_mode\":\"" << v72_utility_mode_name(cfg.utility_mode)
                     << "\",\"from_scratch\":" << (is_scratch ? "true" : "false")
                     << ",\"ep0_init_kl\":" << gen_ep0_kl << ",\"approx_kl\":" << approx_kl
                     << ",\"kl_ema\":" << kl_ema << ",\"kl_bc\":" << kl_bc
                     << ",\"eff_kl_bc\":" << eff_kl_bc << ",\"entropy\":" << ent
                     << ",\"ent_disc\":" << ent_cat[0] << ",\"ent_riichi\":" << ent_cat[1]
                     << ",\"ent_meld\":" << ent_cat[2] << ",\"ent_other\":" << ent_cat[3]
                     << ",\"ent_scale\":" << cur_ent_scale << ",\"clip_frac\":" << clip_f
                     << ",\"clip_frac_p95\":" << clip_p95 << ",\"dual_clip_frac\":" << dclip_f
                     << ",\"ratio_dev_mean\":" << rdev_m << ",\"adv_mean\":" << adv_m
                     << ",\"adv_std\":" << adv_std << ",\"all_act_loss\":" << all_act_l
                     << ",\"dapo_loss\":" << dapo_l << ",\"actor_grad_norm\":" << agn
                     << ",\"actor_grad_norm_a\":" << agn_a << ",\"actor_grad_norm_b\":" << agn_b
                     << ",\"actor_grad_norm_p95\":" << agn_p95 << ",\"critic_grad_norm\":" << cgn
                     << ",\"critic_grad_norm_a\":" << cgn_a << ",\"critic_grad_norm_b\":" << cgn_b
                     << ",\"critic_grad_norm_p95\":" << cgn_p95
                     << ",\"actor/loss_b1\":" << actor_loss_b1
                     << ",\"actor/loss_b2a\":" << actor_loss_b2a
                     << ",\"actor/loss_b2b\":" << actor_loss_b2b
                     << ",\"actor/loss_rk4\":" << actor_loss_rk4
                     << ",\"actor/loss_hlg\":" << actor_loss_hlg << ",\"critic_ev\":" << critic_ev
                     << ",\"critic_ev_east\":" << critic_ev_east
                     << ",\"critic_ev_south\":" << critic_ev_south
                     << ",\"critic_ev_s4\":" << critic_ev_s4 << ",\"critic_bias\":" << critic_bias
                     << ",\"critic_bias_east\":" << critic_bias_east
                     << ",\"critic_bias_south\":" << critic_bias_south
                     << ",\"critic_bias_s4\":" << critic_bias_s4
                     << ",\"actor_ema_rel_diff\":" << actor_ema_rel_diff
                     << ",\"event_gru_norm\":" << event_gru_norm
                     << ",\"event_gru_wx_norm\":" << event_gru_wx_norm
                     << ",\"event_gru_wh_norm\":" << event_gru_wh_norm
                     << ",\"replay_q_mse\":" << replay_q_mse
                     << ",\"replay_rank4_ce\":" << replay_rk4
                     << ",\"replay_hlgauss\":" << replay_hlg << ",\"actor_lr\":" << cur_actor_lr
                     << ",\"critic_lr\":" << cur_critic_lr << ",\"actor_nonfinite\":" << actor_nf
                     << ",\"critic_nonfinite\":" << critic_nf << ",\"nonfinite_steps\":" << nf_gen
                     << ",\"nonfinite_total\":" << summary.nonfinite_steps << ",\"q_mse\":" << q_mse
                     << ",\"q_loss_total\":" << q_loss_total << ",\"q_act_rk4_ce\":" << q_act_rk4_ce
                     << ",\"rank4_ce\":" << q_rk4 << ",\"hlgauss\":" << q_hlg
                     << ",\"fork_pairs\":" << summary.fork_pairs_run
                     << ",\"fork_gap_slope\":" << ema_fork_slope
                     << ",\"fork_sign_acc\":" << ema_fork_sign
                     << ",\"strat_fork_sign_acc\":" << ema_strat_fork_sign
                     << ",\"fork_unif_valid\":" << gen_fork_unif_valid
                     << ",\"fork_strat_valid\":" << gen_fork_strat_valid
                     << ",\"valid_forks_per_mdec\":" << gen_valid_forks_per_mdec
                     << ",\"regret_sign_acc\":" << ema_regret_sign
                     << ",\"regret_gap_slope\":" << ema_regret_slope
                     << ",\"regret_strat_sign_acc\":" << ema_regret_strat_sign
                     << ",\"regret_pair_mse\":" << gen_regret_pair_mse
                     << ",\"regret_pool_n\":" << gen_regret_pool.n
                     << ",\"regret_pred_rms\":" << gen_regret_pool.pred_rms
                     << ",\"regret_pool_slope\":" << gen_regret_pool.slope
                     << ",\"regret_pool_slope_se\":" << gen_regret_pool.slope_se
                     << ",\"regret_pool_corr\":" << gen_regret_pool.corr
                     << ",\"regret_pool_sign_acc\":" << gen_regret_pool.sign_acc
                     << ",\"tv_verified_gen\":" << gen_tv_verified
                     << ",\"tv_verified_total\":" << summary.tv_verified_total
                     << ",\"tv_ring_fill\":" << gen_tv_ring_fill
                     << ",\"tv_calib_fill\":" << gen_tv_calib_fill
                     << ",\"tv_pend_overflow\":" << gen_tv_overflow
                     << ",\"tv_q_mse\":" << gen_tv_q_mse << ",\"tv_rk4_ce\":" << gen_tv_rk4_ce
                     << ",\"tv_unif_q_mse\":" << gen_tv_unif.q_mse
                     << ",\"tv_unif_rk4_ce\":" << gen_tv_unif.rk4_ce
                     << ",\"tv_unif_n\":" << gen_tv_unif.count
                     << ",\"tv_active\":" << (tv_active_this_gen ? 1 : 0)
                     << ",\"tv_opt_steps\":" << tv_opt_steps_total
                     << ",\"actor_opt_steps\":" << a_step << ",\"critic_opt_steps\":" << q_step
                     << ",\"hanchans_done\":" << hc_gen << ",\"kyokus_done\":" << ky_gen
                     << ",\"hanchans_total\":" << hc_total << ",\"kyokus_total\":" << ky_total
                     << ",\"call_rate\":" << call_r << ",\"riichi_rate\":" << riichi_r
                     << ",\"win_chosen_rate\":" << win_ch_r << ",\"win_legal_rate\":" << win_legal_r
                     << ",\"win_take_ratio\":" << win_take_r << ",\"dealin_per_kyoku\":" << dealin_k
                     << ",\"tsumo_per_kyoku\":" << tsumo_k << ",\"gen_ms\":" << gen_ms
                     << ",\"gen_ms_p95\":" << gen_ms_p95 << ",\"rollout_ms\":" << rollout_ms
                     << ",\"fork_ms\":" << fork_ms << ",\"ppo_ms\":" << ppo_ms
                     << ",\"critic_ms\":" << critic_ms
                     << ",\"decisions_per_sec\":" << summary.decisions_per_sec << "}\n";
                logf.flush();
            }
        }
        // All DDP ranks run inside one OS process sharing g_v72_ddp_preempt_requested; exit in
        // lockstep after rank 0 flushes latest + EMA + eval_ema + opt_state + checkpoint_meta.
        auto emit_ddp_preempt_flush = [&](int flush_gen) {
            if (last_saved_gen != flush_gen) {
                save_ddp_rl_checkpoints(flush_gen);
            }
            summary.preempted = true;
            std::printf(
                "[ppo-v72-ddp preempt] SIGUSR1 broadcast across %d ranks; flushed "
                "latest+ema+eval_ema+opt_state at gen=%d decisions=%llu, exiting cleanly.\n",
                W,
                flush_gen,
                static_cast<unsigned long long>(summary.total_decisions)
            );
            std::fflush(stdout);
            if (logf) {
                logf << "{\"event\":\"preempt_flush\",\"signal\":\"SIGUSR1\",\"gpus\":" << W
                     << ",\"gen\":" << flush_gen << ",\"decisions\":" << summary.total_decisions
                     << ",\"actor_opt_steps\":" << a_step << ",\"critic_opt_steps\":" << q_step
                     << "}\n";
                logf.flush();
            }
        };
        bool preempted = (g_v72_ddp_preempt_requested != 0);
        const bool periodic_save = (cfg.save_every > 0 && (gen % cfg.save_every) == 0);
        if (preempted) {
            run_ranks(devs, test_same_gpu, [&](int r) {
                ck(cudaStreamSynchronize(ranks[static_cast<Sz>(r)]->stream), "ddp preempt sync");
            });
        }
        if (periodic_save || preempted) {
            save_ddp_rl_checkpoints(gen);
        } else if (
            cfg.enable_edm2_ema && cfg.edm2_snap_every > 0 &&
            ((gen % cfg.edm2_snap_every) == 0 || gen == cfg.gens)
        ) {
            save_ddp_edm2_step_snaps(gen);
        }
        if (!preempted && g_v72_ddp_preempt_requested != 0) {
            preempted = true;
            run_ranks(devs, test_same_gpu, [&](int r) {
                ck(cudaStreamSynchronize(ranks[static_cast<Sz>(r)]->stream), "ddp preempt sync");
            });
        }
        if (preempted) {
            emit_ddp_preempt_flush(gen);
            break;
        }
        if (cfg.eval_every > 0 && (gen % cfg.eval_every) == 0 && gen < cfg.gens) {
            run_ranks(devs, test_same_gpu, [&](int r) {
                ck(cudaStreamSynchronize(ranks[static_cast<Sz>(r)]->stream), "ddp mid-eval sync");
            });
            ck(cudaSetDevice(ranks[0]->dev), "ddp mid-eval dev");
            const auto meta_act_eval = make_ddp_ckpt_meta(false, true, "ema", 0.0F, gen);
            const auto meta_act_eval_slow = make_ddp_ckpt_meta(false, true, "eval_ema", 0.0F, gen);
            const auto meta_prq_eval = make_ddp_ckpt_meta(true, true, "privq_ema", 0.0F, gen);
            const bool eval_ok = wait_for_ddp_mid_eval_handshake(
                cfg.out_dir,
                gen,
                ranks[0]->actor,
                ranks[0]->privq,
                ranks[0]->eval_ema_f32,
                meta_act_eval,
                meta_act_eval_slow,
                meta_prq_eval,
                ranks[0]->stream,
                t_start
            );
            if (!eval_ok) {
                emit_ddp_preempt_flush(gen);
                break;
            }
        }
    }

    summary.actor_opt_steps = static_cast<U64>(a_step);
    summary.critic_opt_steps = static_cast<U64>(q_step);
    run_ranks(devs, test_same_gpu, [&](int r) {
        ck(cudaStreamSynchronize(ranks[static_cast<Sz>(r)]->stream), "ddp rl end");
    });
    const double sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    summary.decisions_per_sec =
        (sec > 1.0e-6) ? (static_cast<double>(session_decisions) / sec) : 0.0;
    if (!summary.preempted && last_saved_gen != summary.gens_done) {
        save_ddp_rl_checkpoints(summary.gens_done);
    }
    return summary;
}

}  // namespace hydra3::v72
