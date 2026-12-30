use super::*;

#[test]
fn c_abi_explicit_val_dirs_never_leaks_2026_into_train_when_val_games_zero() {
    let base = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("tmp")
        .join("hydra3_bc_cabi_val_leak_unit");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(base.join("tenhou-houou-2025")).unwrap();
    fs::create_dir_all(base.join("tenhou-houou-2026")).unwrap();
    File::create(base.join("tenhou-houou-2025/2025010100gm-00a9-0000-aaaaaaaa.mjai.json.zst"))
        .unwrap();
    File::create(base.join("tenhou-houou-2026/2026010100gm-00a9-0000-bbbbbbbb.mjai.json.zst"))
        .unwrap();

    let root_c = CString::new(base.to_str().unwrap()).unwrap();
    let man_path = base.join("val2026.manifest");
    let man_c = CString::new(man_path.to_str().unwrap()).unwrap();
    let allow_c = CString::new("tenhou-houou-2025").unwrap();
    let val_c = CString::new("tenhou-houou-2026").unwrap();

    let mut summary = H3BcManifestSummary {
        train_count: 0,
        val_count: 0,
        total_files: 0,
        skipped_non_mjai: 0,
        dupes_dropped: 0,
    };
    // SAFETY: All CString and out-summary pointers are valid for the duration of the FFI call.
    let m1 = unsafe {
        h3_bc_index_corpus_filtered(
            root_c.as_ptr(),
            17,
            0,
            man_c.as_ptr(),
            allow_c.as_ptr(),
            val_c.as_ptr(),
            1,
            &mut summary,
        )
    };
    assert!(!m1.is_null(), "initial manifest build must succeed");
    assert_eq!(summary.train_count, 1);
    assert_eq!(summary.val_count, 1);
    // SAFETY: `m1` is a live handle returned by `h3_bc_index_corpus_filtered`.
    unsafe {
        assert!((*m1).inner.train_paths.iter().all(|p| !p.contains("2026")));
        assert!((*m1).inner.val_paths.iter().all(|p| p.contains("2026")));
        h3_bc_manifest_free(m1);
    }

    // Reload with identical args (val_games == 0): 0 2026 files in train, 1 in val.
    // SAFETY: All CString and out-summary pointers are valid for the duration of the FFI call.
    let m2 = unsafe {
        h3_bc_index_corpus_filtered(
            root_c.as_ptr(),
            17,
            0,
            man_c.as_ptr(),
            allow_c.as_ptr(),
            val_c.as_ptr(),
            1,
            &mut summary,
        )
    };
    assert!(!m2.is_null(), "matching manifest reload must succeed");
    assert_eq!(summary.train_count, 1);
    assert_eq!(summary.val_count, 1);
    // SAFETY: `m2` is a live handle returned by `h3_bc_index_corpus_filtered`.
    unsafe {
        assert!((*m2).inner.train_paths.iter().all(|p| !p.contains("2026")));
        h3_bc_manifest_free(m2);
    }

    // Reloading with val_dirs omitted (null) MUST fail filter_sig mismatch (never leak 2026!).
    // SAFETY: All CString and out-summary pointers are valid for the duration of the FFI call.
    let m_bad = unsafe {
        h3_bc_index_corpus_filtered(
            root_c.as_ptr(),
            17,
            0,
            man_c.as_ptr(),
            allow_c.as_ptr(),
            ptr::null(),
            1,
            &mut summary,
        )
    };
    assert!(m_bad.is_null(), "mismatched val_dirs must be rejected");
    // SAFETY: `h3_bc_last_error` returns a valid NUL-terminated thread-local C string.
    let err = unsafe {
        CStr::from_ptr(h3_bc_last_error())
            .to_string_lossy()
            .into_owned()
    };
    assert!(err.contains("filter_sig mismatch"), "unexpected err: {err}");

    // Legacy v1 manifest with 2026 in val + val_games == 0 + val_dirs == null MUST NOT leak 2026.
    let v1_path = base.join("v1.manifest");
    fs::write(
        &v1_path,
        "#hydra3.mjai.manifest.v1 2 0 0 1 1\n/x/tenhou-houou-2026/a.mjai.json\n/x/tenhou-houou-2025/b.mjai.json\n",
    )
    .unwrap();
    let v1_c = CString::new(v1_path.to_str().unwrap()).unwrap();
    // SAFETY: All CString and out-summary pointers are valid for the duration of the FFI call.
    let mv1 = unsafe {
        h3_bc_index_corpus_filtered(
            root_c.as_ptr(),
            17,
            0,
            v1_c.as_ptr(),
            ptr::null(),
            ptr::null(),
            0,
            &mut summary,
        )
    };
    assert!(!mv1.is_null(), "v1 manifest reload must succeed");
    assert_eq!(summary.val_count, 1);
    assert_eq!(summary.train_count, 1);
    // SAFETY: `mv1` is a live handle returned by `h3_bc_index_corpus_filtered`.
    unsafe {
        assert!((*mv1).inner.train_paths.iter().all(|p| !p.contains("2026")));
        h3_bc_manifest_free(mv1);
    }

    let _ = fs::remove_dir_all(&base);
}
