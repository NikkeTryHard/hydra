use super::*;

#[test]
fn c_abi_mjai_session_roundtrip() {
    let sess = h3_mjai_session_new();
    assert!(!sess.is_null(), "session allocation must succeed");
    // SAFETY: `sess` is a live handle and all stack output buffers meet required capacities.
    unsafe {
        assert_eq!(h3_mjai_session_reset_game(sess, 2, 0), 0);
        let evs = concat!(
            r#"[{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"#,
            r#""scores":[25000,25000,25000,25000],"dora_marker":"1m","#,
            r#""tehais":[["1m","2m","3m","4m","5mr","6m","1p","2p","3p","7s","8s","9s","E"],"#,
            r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"],"#,
            r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"],"#,
            r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"]]},"#,
            r#"{"type":"tsumo","actor":0,"pai":"E"}]"#
        );
        let mut toks = [0u16; TOKEN_ELEMS];
        let mut acts = [0i8; 64 * ACTION_WIDTH];
        let mut lc = 0u8;
        let mut ids = [0u8; 64];
        let rc = h3_mjai_session_encode(
            sess,
            2,
            evs.as_ptr().cast::<c_char>(),
            evs.len(),
            toks.as_mut_ptr(),
            acts.as_mut_ptr(),
            64,
            &mut lc,
            ids.as_mut_ptr(),
        );
        assert_eq!(
            rc,
            0,
            "encode failed: {:?}",
            CStr::from_ptr(h3_bc_last_error())
        );
        assert!(lc > 0);
        let mut buf = [0u8; 256];
        let mut jlen = 0usize;
        assert_eq!(
            h3_mjai_session_format_action(
                sess,
                2,
                ids[0],
                buf.as_mut_ptr().cast::<c_char>(),
                buf.len(),
                &mut jlen,
            ),
            0
        );
        let out = std::str::from_utf8(&buf[..jlen]).unwrap();
        assert!(out.contains("\"type\""), "unexpected reaction: {out}");
        // Illegal action ID 84 (PASS) on a draw turn must fail with -1.
        assert_eq!(
            h3_mjai_session_format_action(
                sess,
                2,
                84,
                buf.as_mut_ptr().cast::<c_char>(),
                buf.len(),
                &mut jlen,
            ),
            -1
        );
        h3_mjai_session_free(sess);
    }
}
