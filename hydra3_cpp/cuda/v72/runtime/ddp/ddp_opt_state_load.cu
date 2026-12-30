#include "ddp_internal.cuh"

namespace hydra3::v72::ddp {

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

}  // namespace hydra3::v72::ddp
