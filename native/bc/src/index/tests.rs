use std::fs::{self, File};
use std::path::PathBuf;

use super::manifest::load_manifest;
use super::*;

#[test]
fn filtered_manifest_enforces_allowlist_00a9_and_temporal_split() {
    let base = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("tmp")
        .join("hydra3_bc_index_unit");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(base.join("tenhou-houou-2024")).unwrap();
    fs::create_dir_all(base.join("tenhou-houou-2025")).unwrap();
    fs::create_dir_all(base.join("majsoul-jade-2024")).unwrap();
    File::create(base.join("tenhou-houou-2024/2024010100gm-00a9-0000-aaaaaaaa.mjai.json.zst"))
        .unwrap();
    File::create(base.join("tenhou-houou-2024/2024010100gm-00e9-0000-bbbbbbbb.mjai.json.zst"))
        .unwrap();
    File::create(base.join("tenhou-houou-2025/2025010100gm-00a9-0000-cccccccc.mjai.json.zst"))
        .unwrap();
    File::create(
        base.join("majsoul-jade-2024/240101_00000000-0000-0000-0000-000000000001.mjai.json.zst"),
    )
    .unwrap();

    let allow = vec!["tenhou-houou-2024".to_owned()];
    let val = vec!["tenhou-houou-2025".to_owned()];
    let m = build_manifest_filtered(&base, 7, 0, Some(&allow), Some(&val), true).unwrap();
    assert_eq!(m.train_paths.len(), 1);
    assert!(m.train_paths[0].contains("gm-00a9-0000-aaaaaaaa"));
    assert_eq!(m.val_paths.len(), 1);
    assert!(m.val_paths[0].contains("gm-00a9-0000-cccccccc"));
    assert_eq!(m.skipped_non_mjai, 1);

    let all_unfiltered = build_manifest_filtered(&base, 7, 1, None, None, false).unwrap();
    assert_eq!(
        all_unfiltered.train_paths.len() + all_unfiltered.val_paths.len(),
        4
    );

    #[cfg(unix)]
    {
        let sym_src = base.with_extension("sym_src");
        let _ = fs::remove_dir_all(&sym_src);
        fs::create_dir_all(&sym_src).unwrap();
        let target = sym_src.join("2023010100gm-00a9-0000-dddddddd.mjai.json.zst");
        File::create(&target).unwrap();
        fs::create_dir_all(base.join("tenhou-houou-2023")).unwrap();
        let link = base.join("tenhou-houou-2023/2023010100gm-00a9-0000-dddddddd.mjai.json.zst");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let sym_allow = vec!["tenhou-houou-2023".to_owned()];
        let sym_m = build_manifest_filtered(&base, 7, 0, Some(&sym_allow), None, true).unwrap();
        assert_eq!(sym_m.train_paths.len(), 1);
        assert!(sym_m.train_paths[0].contains("gm-00a9-0000-dddddddd"));
        let _ = fs::remove_dir_all(&sym_src);
    }

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn manifest_v2_roundtrip_filter_mismatch_and_zero_val_leak() {
    let base = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("tmp")
        .join("hydra3_bc_manifest_v2_unit");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(base.join("tenhou-houou-2024")).unwrap();
    fs::create_dir_all(base.join("tenhou-houou-2026")).unwrap();
    File::create(base.join("tenhou-houou-2024/2024010100gm-00a9-0000-11111111.mjai.json.zst"))
        .unwrap();
    File::create(base.join("tenhou-houou-2026/2026010100gm-00a9-0000-22222222.mjai.json.zst"))
        .unwrap();

    let allow = vec!["tenhou-houou-2024".to_owned()];
    let val = vec!["tenhou-houou-2026".to_owned()];
    let m = build_manifest_filtered(&base, 42, 0, Some(&allow), Some(&val), true).unwrap();
    assert!(m.explicit_val_dirs);
    let sig = m.filter_sig.clone().expect("v2 filter_sig present");
    assert!(sig.starts_with("evd1-"));

    let man_path = base.join("corpus.manifest");
    save_manifest(&man_path, &m).unwrap();
    let raw = fs::read_to_string(&man_path).unwrap();
    let lines: Vec<&str> = raw.lines().collect();
    assert!(lines[0].starts_with("#hydra3.mjai.manifest.v2 "));
    assert_eq!(lines[1], format!("# filter_sig={sig}"));

    // Matching signature loads cleanly and resplit(0) never leaks 2026 into train.
    let mut loaded = load_manifest_checked(&man_path, Some(&sig)).unwrap();
    assert!(loaded.explicit_val_dirs);
    loaded.resplit(0);
    assert_eq!(loaded.val_paths.len(), 1);
    assert_eq!(loaded.train_paths.len(), 1);
    assert!(
        loaded
            .train_paths
            .iter()
            .all(|p| !p.contains("tenhou-houou-2026"))
    );
    assert!(
        loaded
            .val_paths
            .iter()
            .all(|p| p.contains("tenhou-houou-2026"))
    );

    // Mismatched filter args MUST fail explicitly.
    let wrong_seed_sig = compute_filter_sig(Some(&allow), Some(&val), true, 99, 0);
    let err = load_manifest_checked(&man_path, Some(&wrong_seed_sig))
        .err()
        .expect("wrong seed must be rejected");
    assert!(err.contains("filter_sig mismatch"));

    let wrong_val_sig = compute_filter_sig(Some(&allow), None, true, 42, 0);
    assert!(load_manifest_checked(&man_path, Some(&wrong_val_sig)).is_err());

    let wrong_00a9_sig = compute_filter_sig(Some(&allow), Some(&val), false, 42, 0);
    assert!(load_manifest_checked(&man_path, Some(&wrong_00a9_sig)).is_err());

    // Legacy v1 manifest stays readable and resplit(0) never merges its val into train.
    let v1_path = base.join("legacy_v1.manifest");
    fs::write(
        &v1_path,
        "#hydra3.mjai.manifest.v1 2 0 0 1 1\n/data/tenhou-houou-2026/a.mjai.json\n/data/tenhou-houou-2024/b.mjai.json\n",
    )
    .unwrap();
    let mut v1 = load_manifest(&v1_path).unwrap();
    v1.resplit(0);
    assert_eq!(v1.val_paths.len(), 1);
    assert_eq!(v1.train_paths.len(), 1);
    assert!(v1.train_paths.iter().all(|p| !p.contains("2026")));

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn save_manifest_concurrent_writers_use_unique_tmp_paths() {
    let base = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("tmp")
        .join("hydra3_bc_manifest_concurrent_unit");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let man_path = base.join("shared.manifest");
    let sig = compute_filter_sig(None, None, false, 7, 1);

    std::thread::scope(|scope| {
        for t in 0..8usize {
            let mp = man_path.clone();
            let s = sig.clone();
            scope.spawn(move || {
                let m = CorpusManifest {
                    train_paths: vec![format!("/data/train_{t}.mjai.json")],
                    val_paths: vec![format!("/data/val_{t}.mjai.json")],
                    total_files: 2,
                    skipped_non_mjai: 0,
                    dupes_dropped: 0,
                    explicit_val_dirs: false,
                    filter_sig: Some(s),
                };
                for _ in 0..16 {
                    save_manifest(&mp, &m).expect("concurrent save_manifest must succeed");
                }
            });
        }
    });

    let loaded = load_manifest_checked(&man_path, Some(&sig)).unwrap();
    assert_eq!(loaded.train_paths.len(), 1);
    assert_eq!(loaded.val_paths.len(), 1);
    let leftovers: Vec<_> = fs::read_dir(&base)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
        .collect();
    assert!(leftovers.is_empty(), "leftover tmp files: {leftovers:?}");
    let _ = fs::remove_dir_all(&base);
}
