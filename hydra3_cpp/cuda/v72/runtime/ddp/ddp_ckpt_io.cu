#include "ddp_internal.cuh"

namespace hydra3::v72::ddp {

void write_v72_ddp_checkpoint_meta_atomic(
    const std::string& path,
    int gen,
    U64 total_decisions,
    int actor_opt_step,
    int privq_opt_step,
    bool use_muon,
    bool from_scratch,
    int edm2_step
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

}  // namespace hydra3::v72::ddp
