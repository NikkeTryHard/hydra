//! Thread-local FFI error storage, raw C-string parsers, and leaked-buffer transfer helpers.

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::path::PathBuf;
use std::ptr;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

pub(super) fn set_last_error(msg: String) {
    let raw = msg.replace('\0', " ");
    let cstr = CString::new(raw).unwrap_or_default();
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = cstr;
    });
}

pub(super) fn clear_last_error() {
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = CString::default();
    });
}

/// Converts a non-null NUL-terminated UTF-8 C string pointer into a borrowed `&str`.
///
/// # Safety
/// When `ptr` is non-null, it must point to a valid NUL-terminated C string that outlives `'a`.
pub(super) unsafe fn cstr_to_str<'a>(ptr: *const c_char, label: &str) -> Result<&'a str, String> {
    if ptr.is_null() {
        return Err(format!("{label} must not be null"));
    }
    // SAFETY: Caller passed a valid NUL-terminated C string living for at least `'a`.
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|e| format!("{label} is not valid UTF-8: {e}"))
}

/// Parses an optional comma-separated UTF-8 C string into trimmed non-empty items.
///
/// # Safety
/// `ptr_val` must be null or point to a valid NUL-terminated C string readable for the duration
/// of this call.
pub(super) unsafe fn parse_csv_opt(
    ptr_val: *const c_char,
    label: &str,
) -> Result<Option<Vec<String>>, String> {
    if ptr_val.is_null() {
        return Ok(None);
    }
    // SAFETY: Caller guarantees `ptr_val` is a valid NUL-terminated C string when non-null.
    let raw = unsafe { cstr_to_str(ptr_val, label) }?;
    let items: Vec<String> = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    if items.is_empty() {
        Ok(None)
    } else {
        Ok(Some(items))
    }
}

/// Parses an optional UTF-8 C string path into `Option<PathBuf>`, treating null and empty strings
/// as `None`.
///
/// # Safety
/// `ptr_val` must be null or point to a valid NUL-terminated C string readable for the duration
/// of this call.
pub(super) unsafe fn parse_opt_path(
    ptr_val: *const c_char,
    label: &str,
) -> Result<Option<PathBuf>, String> {
    if ptr_val.is_null() {
        return Ok(None);
    }
    // SAFETY: Caller guarantees `ptr_val` is a valid NUL-terminated C string when non-null.
    let s = unsafe { cstr_to_str(ptr_val, label) }?;
    if s.is_empty() {
        Ok(None)
    } else {
        Ok(Some(PathBuf::from(s)))
    }
}

pub(super) fn leak_vec<T>(v: Vec<T>) -> *mut T {
    if v.is_empty() {
        ptr::null_mut()
    } else {
        Box::into_raw(v.into_boxed_slice()).cast::<T>()
    }
}

/// Reclaims a slice pointer previously allocated by [`leak_vec`].
///
/// # Safety
/// When `ptr_val` is non-null and `len > 0`, `ptr_val` must have been returned by `leak_vec`
/// with exact element count `len` and must not have been freed already.
pub(super) unsafe fn free_leaked<T>(ptr_val: *mut T, len: usize) {
    if !ptr_val.is_null() && len > 0 {
        // SAFETY: `ptr_val` came from `Box::into_raw(v.into_boxed_slice())` with exact `len`.
        unsafe {
            let _ = Box::from_raw(ptr::slice_from_raw_parts_mut(ptr_val, len));
        }
    }
}

pub(super) fn pack_actions_i32_to_i8(src: &[i32], dst: &mut Vec<i8>) {
    dst.reserve(src.len());
    for &v in src {
        debug_assert!(
            (-128..=127).contains(&v),
            "action descriptor value out of i8 range: {v}"
        );
        dst.push(v as i8);
    }
}

/// Returns a thread-local NUL-terminated error message from the last failed FFI call.
///
/// # Safety
/// The returned pointer remains valid only until the next `h3_bc_*` call on the same thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_bc_last_error() -> *const c_char {
    LAST_ERROR.with(|cell| cell.borrow().as_ptr())
}
