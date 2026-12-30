#include "rl_internal.cuh"

namespace hydra3::v72::rl {

void RlAdamState::allocate(const V72ModelParams& model) {
    const Sz n = model.total_numel;
    numel = n;
    ck(cudaMalloc(&m, n * sizeof(float)), "rl adam m");
    ck(cudaMalloc(&v, n * sizeof(float)), "rl adam v");
    ck(cudaMalloc(&grad_norm_sq4, 8U * sizeof(float)), "rl adam gn");
    ck(cudaMalloc(&nonfinite, 2U * sizeof(U32)), "rl adam nf");
    ck(cudaMalloc(&wd_mask, n), "rl adam wd_mask");
    ck(cudaMemset(m, 0, n * sizeof(float)), "zero rl m");
    ck(cudaMemset(v, 0, n * sizeof(float)), "zero rl v");
    ck(cudaMemset(grad_norm_sq4, 0, 8U * sizeof(float)), "zero rl gn");
    ck(cudaMemset(nonfinite, 0, 2U * sizeof(U32)), "zero rl nf");
    const std::vector<std::uint8_t> h_mask = v72_build_adam_wd_mask(model);
    ck(cudaMemcpy(wd_mask, h_mask.data(), n, cudaMemcpyHostToDevice), "rl adam h2d wd_mask");
}

RlAdamState::~RlAdamState() {
    auto fr = [](auto*& p) {
        if (p != nullptr) {
            (void)cudaFree(p);
            p = nullptr;
        }
    };
    fr(m);
    fr(v);
    fr(grad_norm_sq4);
    fr(nonfinite);
    fr(wd_mask);
}

RlPosixFdGuard::~RlPosixFdGuard() {
    if (fd >= 0) {
        static_cast<void>(::close(fd));
        fd = -1;
    }
}

void rl_posix_write_all(int fd, const void* buf, Sz nbytes, const std::string& path) {
    const auto* ptr = static_cast<const std::uint8_t*>(buf);
    Sz rem = nbytes;
    while (rem > 0U) {
        const ssize_t w = ::write(fd, ptr, rem);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(
                "v72 opt_state: write error on " + path + ": " + std::strerror(errno)
            );
        }
        if (w == 0) {
            throw std::runtime_error("v72 opt_state: short write on " + path);
        }
        ptr += static_cast<Sz>(w);
        rem -= static_cast<Sz>(w);
    }
}

void save_v72_opt_state(
    const std::string& path,
    bool use_muon,
    int cur_gen,
    U64 total_decisions,
    int actor_opt_step,
    int privq_opt_step,
    const V72ModelParams& actor,
    const V72ModelParams& privq,
    const RlAdamState& opt_actor,
    const RlAdamState& opt_privq,
    const V72OptState& opt_actor_muon,
    const V72OptState& opt_privq_muon,
    const float* actor_gpa_z_f32
) {
    const bool has_gpa_z = (actor_gpa_z_f32 != nullptr && actor.total_numel > 0U);
    V72OptStateHeader hdr{};
    hdr.version = kV72OptStateVersion;
    hdr.use_muon = (use_muon ? kV72OptFlagMuon : 0U) | (has_gpa_z ? kV72OptFlagActorGpaZ : 0U);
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
    RlPosixFdGuard guard(::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644));
    if (guard.fd < 0) {
        throw std::runtime_error(
            "v72 save_opt_state: failed to open " + tmp_path + ": " + std::strerror(errno)
        );
    }
    auto write_dev_f32 = [&](const float* dev_ptr, Sz n, const char* tag) {
        if (n == 0U) {
            return;
        }
        ck(cudaMemcpy(h_buf.data(), dev_ptr, n * sizeof(float), cudaMemcpyDeviceToHost), tag);
        rl_posix_write_all(guard.fd, h_buf.data(), n * sizeof(float), tmp_path);
    };
    try {
        rl_posix_write_all(guard.fd, &hdr, sizeof(hdr), tmp_path);
        if (use_muon) {
            write_dev_f32(opt_actor_muon.muon_m_f32, actor.muon_numel, "opt save actor muon_m");
            write_dev_f32(opt_actor_muon.adam_m_f32, actor.adamw_numel, "opt save actor adam_m");
            write_dev_f32(opt_actor_muon.adam_v_f32, actor.adamw_numel, "opt save actor adam_v");
            write_dev_f32(opt_privq_muon.muon_m_f32, privq.muon_numel, "opt save privq muon_m");
            write_dev_f32(opt_privq_muon.adam_m_f32, privq.adamw_numel, "opt save privq adam_m");
            write_dev_f32(opt_privq_muon.adam_v_f32, privq.adamw_numel, "opt save privq adam_v");
        } else {
            write_dev_f32(opt_actor.m, actor.total_numel, "opt save actor m");
            write_dev_f32(opt_actor.v, actor.total_numel, "opt save actor v");
            write_dev_f32(opt_privq.m, privq.total_numel, "opt save privq m");
            write_dev_f32(opt_privq.v, privq.total_numel, "opt save privq v");
        }
        if (has_gpa_z) {
            write_dev_f32(actor_gpa_z_f32, actor.total_numel, "opt save actor gpa_z");
        }
        if (::fsync(guard.fd) != 0) {
            throw std::runtime_error(
                "v72 save_opt_state: fsync failed on " + tmp_path + ": " + std::strerror(errno)
            );
        }
        const int close_rc = ::close(guard.fd);
        guard.fd = -1;
        if (close_rc != 0) {
            throw std::runtime_error(
                "v72 save_opt_state: close failed on " + tmp_path + ": " + std::strerror(errno)
            );
        }
        if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
            throw std::runtime_error(
                "v72 save_opt_state: atomic rename failed " + tmp_path + " -> " + path + ": " +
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

void write_v72_checkpoint_meta_atomic(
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
        throw std::runtime_error("v72 write_checkpoint_meta: failed to format JSON payload");
    }
    const std::string tmp_path = path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
    RlPosixFdGuard guard(::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644));
    if (guard.fd < 0) {
        throw std::runtime_error(
            "v72 write_checkpoint_meta: failed to open " + tmp_path + ": " + std::strerror(errno)
        );
    }
    try {
        rl_posix_write_all(guard.fd, buf, static_cast<Sz>(n), tmp_path);
        if (::fsync(guard.fd) != 0) {
            throw std::runtime_error(
                "v72 write_checkpoint_meta: fsync failed on " + tmp_path + ": " +
                std::strerror(errno)
            );
        }
        const int close_rc = ::close(guard.fd);
        guard.fd = -1;
        if (close_rc != 0) {
            throw std::runtime_error(
                "v72 write_checkpoint_meta: close failed on " + tmp_path + ": " +
                std::strerror(errno)
            );
        }
        if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
            throw std::runtime_error(
                "v72 write_checkpoint_meta: atomic rename failed " + tmp_path + " -> " + path +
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

}  // namespace hydra3::v72::rl
