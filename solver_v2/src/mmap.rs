//! Zero-dependency cross-platform read-only memory-mapped file wrapper (`MmapFile`).
//!
//! Used by `InferenceBlueprint` so 9–15 GB quantized `.bp` policy arrays are demand-paged
//! straight from SSD by the OS instead of copied upfront into physical heap RAM.
//! - Windows: `CreateFileMappingW(PAGE_READONLY)` + `MapViewOfFile(FILE_MAP_READ)` via `kernel32`.
//! - Unix (macOS/Linux): `mmap(PROT_READ, MAP_PRIVATE)` via libc.

use std::fs::File;
use std::io;
use std::path::Path;

#[cfg(windows)]
mod imp {
    use std::ffi::c_void;
    use std::fs::{File, OpenOptions};
    use std::io;
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;
    use std::path::Path;
    use std::ptr;

    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x04;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileMappingW(
            h_file: *mut c_void,
            lp_attributes: *const c_void,
            fl_protect: u32,
            dw_maximum_size_high: u32,
            dw_maximum_size_low: u32,
            lp_name: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFile(
            h_file_mapping_object: *mut c_void,
            dw_desired_access: u32,
            dw_file_offset_high: u32,
            dw_file_offset_low: u32,
            dw_number_of_bytes_to_map: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(lp_base_address: *const c_void) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    pub struct MmapFile {
        _file: File,
        mapping: *mut c_void,
        ptr: *const u8,
        len: usize,
    }

    // Read-only immutable file mapping; safe to share across threads.
    unsafe impl Send for MmapFile {}
    unsafe impl Sync for MmapFile {}

    impl MmapFile {
        pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
            // Share read-only so other readers can open the .bp concurrently while writers
            // cannot truncate or overwrite it underneath our active mapping.
            let file = OpenOptions::new()
                .read(true)
                .share_mode(FILE_SHARE_READ)
                .open(path)?;
            let meta_len = file.metadata()?.len();
            let len = usize::try_from(meta_len)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "file exceeds address space"))?;
            if len == 0 {
                return Ok(Self {
                    _file: file,
                    mapping: ptr::null_mut(),
                    ptr: ptr::NonNull::<u8>::dangling().as_ptr(),
                    len: 0,
                });
            }
            unsafe {
                let mapping = CreateFileMappingW(
                    file.as_raw_handle() as *mut c_void,
                    ptr::null(),
                    PAGE_READONLY,
                    0,
                    0,
                    ptr::null(),
                );
                if mapping.is_null() {
                    return Err(io::Error::last_os_error());
                }
                let ptr = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
                if ptr.is_null() {
                    let err = io::Error::last_os_error();
                    CloseHandle(mapping);
                    return Err(err);
                }
                Ok(Self {
                    _file: file,
                    mapping,
                    ptr: ptr as *const u8,
                    len,
                })
            }
        }

        #[inline(always)]
        pub fn as_slice(&self) -> &[u8] {
            if self.len == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
            }
        }

        #[inline(always)]
        pub fn len(&self) -> usize {
            self.len
        }
    }

    impl Drop for MmapFile {
        fn drop(&mut self) {
            unsafe {
                if self.len > 0 && !self.ptr.is_null() {
                    UnmapViewOfFile(self.ptr as *const c_void);
                }
                if !self.mapping.is_null() {
                    CloseHandle(self.mapping);
                }
            }
        }
    }
}

#[cfg(unix)]
mod imp {
    use std::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::os::unix::io::AsRawFd;
    use std::path::Path;
    use std::ptr;

    const PROT_READ: i32 = 1;
    const MAP_PRIVATE: i32 = 2;

    extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
    }

    pub struct MmapFile {
        _file: File,
        ptr: *const u8,
        len: usize,
    }

    unsafe impl Send for MmapFile {}
    unsafe impl Sync for MmapFile {}

    impl MmapFile {
        pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
            let file = File::open(path)?;
            let meta_len = file.metadata()?.len();
            let len = usize::try_from(meta_len)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "file exceeds address space"))?;
            if len == 0 {
                return Ok(Self {
                    _file: file,
                    ptr: ptr::NonNull::<u8>::dangling().as_ptr(),
                    len: 0,
                });
            }
            unsafe {
                let ptr = mmap(ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0);
                if ptr as usize == usize::MAX {
                    return Err(io::Error::last_os_error());
                }
                Ok(Self {
                    _file: file,
                    ptr: ptr as *const u8,
                    len,
                })
            }
        }

        #[inline(always)]
        pub fn as_slice(&self) -> &[u8] {
            if self.len == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
            }
        }

        #[inline(always)]
        pub fn len(&self) -> usize {
            self.len
        }
    }

    impl Drop for MmapFile {
        fn drop(&mut self) {
            if self.len > 0 && !self.ptr.is_null() {
                unsafe {
                    munmap(self.ptr as *mut c_void, self.len);
                }
            }
        }
    }
}

#[cfg(not(any(windows, unix)))]
mod imp {
    use std::io;
    use std::path::Path;

    pub struct MmapFile;

    impl MmapFile {
        pub fn open<P: AsRef<Path>>(_path: P) -> io::Result<Self> {
            Err(io::Error::new(io::ErrorKind::Unsupported, "mmap unsupported on this platform"))
        }

        pub fn as_slice(&self) -> &[u8] {
            &[]
        }

        pub fn len(&self) -> usize {
            0
        }
    }
}

pub use imp::MmapFile;

/// Check whether `mmap` should be used by default (disabled when `SOLVER_V2_NO_MMAP=1`).
pub fn default_use_mmap() -> bool {
    match std::env::var("SOLVER_V2_NO_MMAP") {
        Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"),
        Err(_) => true,
    }
}

#[allow(dead_code)]
fn _touch_imports(_: &File, _: &Path) -> io::Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn mmap_reads_exact_bytes() {
        let mut p = std::env::temp_dir();
        p.push(format!("sv2_mmap_test_{}.bin", std::process::id()));
        let data: Vec<u8> = (0..10_000).map(|i| (i % 251) as u8).collect();
        {
            let mut f = File::create(&p).unwrap();
            f.write_all(&data).unwrap();
        }
        {
            let mm = MmapFile::open(&p).unwrap();
            assert_eq!(mm.len(), data.len());
            assert_eq!(mm.as_slice(), &data[..]);
        }
        let _ = std::fs::remove_file(&p);
    }
}
