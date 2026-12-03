#![allow(non_camel_case_types, non_snake_case, dead_code, unused_imports, unused_variables, unused_unsafe)]

// strata8gb — Single-file Rust + NVRTC/CUDA + AVX2 engine for Inkling 2 Mini
// Target host: NVIDIA RTX 3070 Ti Laptop GPU (8 GiB VRAM, sm_86) + AMD Ryzen 7 6800H (8C/16T AVX2+FMA) + 32 GiB RAM
// Strict rule: NEVER use CUDA graphs on this machine (system hang/reboot risk on HP OMEN 16 WDDM/sm_86).

use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::cmp::{Ordering, Reverse};
use std::ffi::{CStr, CString};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::raw::{c_char, c_int, c_uint, c_void};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering as AtomicOrd};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

// =====================================================================================================================
// SECTION 1: Win32 Native Primitives, High-Resolution Clock, Memory-Mapped File IO
// =====================================================================================================================
mod win {
    use super::*;

    pub const GENERIC_READ: u32 = 0x8000_0000;
    pub const FILE_SHARE_READ: u32 = 1;
    pub const OPEN_EXISTING: u32 = 3;
    pub const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
    pub const PAGE_READONLY: u32 = 0x02;
    pub const FILE_MAP_READ: u32 = 0x04;
    pub const INVALID_HANDLE_VALUE: isize = -1;

    #[repr(C)]
    pub struct MemoryStatusEx {
        pub dwLength: u32,
        pub dwMemoryLoad: u32,
        pub ullTotalPhys: u64,
        pub ullAvailPhys: u64,
        pub ullTotalPageFile: u64,
        pub ullAvailPageFile: u64,
        pub ullTotalVirtual: u64,
        pub ullAvailVirtual: u64,
        pub ullAvailExtendedVirtual: u64,
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub fn LoadLibraryA(lpLibFileName: *const c_char) -> *mut c_void;
        pub fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
        pub fn CreateFileA(
            lpFileName: *const c_char,
            dwDesiredAccess: u32,
            dwShareMode: u32,
            lpSecurityAttributes: *mut c_void,
            dwCreationDisposition: u32,
            dwFlagsAndAttributes: u32,
            hTemplateFile: *mut c_void,
        ) -> *mut c_void;
        pub fn GetFileSizeEx(hFile: *mut c_void, lpFileSize: *mut i64) -> c_int;
        pub fn CreateFileMappingA(
            hFile: *mut c_void,
            lpAttributes: *mut c_void,
            flProtect: u32,
            dwMaximumSizeHigh: u32,
            dwMaximumSizeLow: u32,
            lpName: *const c_char,
        ) -> *mut c_void;
        pub fn MapViewOfFile(
            hFileMappingObject: *mut c_void,
            dwDesiredAccess: u32,
            dwFileOffsetHigh: u32,
            dwFileOffsetLow: u32,
            dwNumberOfBytesToMap: usize,
        ) -> *mut c_void;
        pub fn UnmapViewOfFile(lpBaseAddress: *const c_void) -> c_int;
        pub fn CloseHandle(hObject: *mut c_void) -> c_int;
        pub fn GlobalMemoryStatusEx(lpBuffer: *mut MemoryStatusEx) -> c_int;
        pub fn GetLastError() -> u32;
    }

    pub unsafe fn load_dll(candidates: &[&str]) -> Result<*mut c_void, String> {
        for &name in candidates {
            if let Ok(c) = CString::new(name) {
                let h = LoadLibraryA(c.as_ptr());
                if !h.is_null() {
                    return Ok(h);
                }
            }
        }
        Err(format!("Failed to load any of {:?}", candidates))
    }

    pub unsafe fn load_sym(h: *mut c_void, name: &str) -> Result<*mut c_void, String> {
        let c = CString::new(name).map_err(|_| name.to_string())?;
        let p = GetProcAddress(h, c.as_ptr());
        if p.is_null() {
            Err(format!("Missing DLL symbol: {}", name))
        } else {
            Ok(p)
        }
    }

    pub fn available_ram_bytes() -> u64 {
        unsafe {
            let mut ms: MemoryStatusEx = std::mem::zeroed();
            ms.dwLength = std::mem::size_of::<MemoryStatusEx>() as u32;
            if GlobalMemoryStatusEx(&mut ms) != 0 {
                ms.ullAvailPhys
            } else {
                16u64 << 30
            }
        }
    }

    pub fn total_ram_bytes() -> u64 {
        unsafe {
            let mut ms: MemoryStatusEx = std::mem::zeroed();
            ms.dwLength = std::mem::size_of::<MemoryStatusEx>() as u32;
            if GlobalMemoryStatusEx(&mut ms) != 0 {
                ms.ullTotalPhys
            } else {
                32u64 << 30
            }
        }
    }

    pub struct MmapFile {
        file_handle: *mut c_void,
        map_handle: *mut c_void,
        base: *const u8,
        len: usize,
    }

    unsafe impl Send for MmapFile {}
    unsafe impl Sync for MmapFile {}

    impl MmapFile {
        pub fn open(path: &Path) -> Result<Self, String> {
            let s = path.to_str().ok_or_else(|| "Non-UTF8 file path".to_string())?;
            let cpath = CString::new(s).map_err(|e| e.to_string())?;
            unsafe {
                let fh = CreateFileA(
                    cpath.as_ptr(),
                    GENERIC_READ,
                    FILE_SHARE_READ,
                    ptr::null_mut(),
                    OPEN_EXISTING,
                    FILE_FLAG_RANDOM_ACCESS,
                    ptr::null_mut(),
                );
                if fh as isize == INVALID_HANDLE_VALUE || fh.is_null() {
                    return Err(format!("CreateFileA failed for {} (err={})", s, GetLastError()));
                }
                let mut fsize = 0i64;
                if GetFileSizeEx(fh, &mut fsize) == 0 || fsize <= 0 {
                    CloseHandle(fh);
                    return Err(format!("GetFileSizeEx failed for {} (size={})", s, fsize));
                }
                let mh = CreateFileMappingA(fh, ptr::null_mut(), PAGE_READONLY, 0, 0, ptr::null());
                if mh.is_null() {
                    let e = GetLastError();
                    CloseHandle(fh);
                    return Err(format!("CreateFileMappingA failed for {} (err={})", s, e));
                }
                let base = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
                if base.is_null() {
                    let e = GetLastError();
                    CloseHandle(mh);
                    CloseHandle(fh);
                    return Err(format!("MapViewOfFile failed for {} (err={})", s, e));
                }
                Ok(Self {
                    file_handle: fh,
                    map_handle: mh,
                    base: base as *const u8,
                    len: fsize as usize,
                })
            }
        }

        #[inline]
        pub fn as_bytes(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.base, self.len) }
        }

        #[inline]
        pub fn base_ptr(&self) -> *const u8 {
            self.base
        }

        #[inline]
        pub fn len(&self) -> usize {
            self.len
        }
    }

    impl Drop for MmapFile {
        fn drop(&mut self) {
            unsafe {
                if !self.base.is_null() {
                    UnmapViewOfFile(self.base as *const c_void);
                }
                if !self.map_handle.is_null() {
                    CloseHandle(self.map_handle);
                }
                if !self.file_handle.is_null() && self.file_handle as isize != INVALID_HANDLE_VALUE {
                    CloseHandle(self.file_handle);
                }
            }
        }
    }

    pub struct NvmeStore {
        file: File,
        block_bytes: usize,
    }
    impl NvmeStore {
        pub fn create(path: &Path, block_bytes: usize) -> Result<Self, String> {
            let file = fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(path)
                .map_err(|e| format!("NVMe store open {}: {}", path.display(), e))?;
            Ok(Self { file, block_bytes })
        }
        pub fn write_block(&mut self, idx: usize, data: &[u8]) -> Result<(), String> {
            use std::io::{Seek, SeekFrom};
            let off = (idx as u64) * (self.block_bytes as u64);
            self.file.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
            self.file.write_all(data).map_err(|e| e.to_string())
        }
        pub fn read_block(&mut self, idx: usize, dst: &mut [u8]) -> Result<(), String> {
            use std::io::{Seek, SeekFrom};
            let off = (idx as u64) * (self.block_bytes as u64);
            self.file.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
            self.file.read_exact(dst).map_err(|e| e.to_string())
        }
    }
}

// =====================================================================================================================
// SECTION 2: CUDA Driver API + NVRTC + cuBLAS Dynamic Loader + Disk PTX Cache (NO CUDA GRAPHS)
// =====================================================================================================================
mod cu {
    use super::*;

    pub type CuResult = c_int;
    pub type CuDevice = c_int;
    pub type CuContext = *mut c_void;
    pub type CuModule = *mut c_void;
    pub type CuFunction = *mut c_void;
    pub type CuStream = *mut c_void;
    pub type CuEvent = *mut c_void;
    pub type CuDevPtr = u64;
    pub type CublasHandle = *mut c_void;

    pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x01;
    pub const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 0x02;
    pub const CU_EVENT_DISABLE_TIMING: c_uint = 0x02;
    pub const CU_STREAM_NON_BLOCKING: c_uint = 0x01;
    pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;

    // cuBLAS constants
    pub const CUBLAS_OP_N: c_int = 0;
    pub const CUBLAS_OP_T: c_int = 1;
    pub const CUDA_R_16F: c_int = 2;
    pub const CUDA_R_16BF: c_int = 14;
    pub const CUDA_R_32F: c_int = 0;
    pub const CUBLAS_COMPUTE_32F: c_int = 68;
    pub const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;

    pub struct CudaApi {
        _nvcuda: *mut c_void,
        _nvrtc: *mut c_void,
        _cublas: *mut c_void,
        pub cu_init: extern "system" fn(c_uint) -> CuResult,
        pub cu_device_get: extern "system" fn(*mut CuDevice, c_int) -> CuResult,
        pub cu_device_get_name: extern "system" fn(*mut c_char, c_int, CuDevice) -> CuResult,
        pub cu_device_total_mem: extern "system" fn(*mut usize, CuDevice) -> CuResult,
        pub cu_device_get_attr: extern "system" fn(*mut c_int, c_int, CuDevice) -> CuResult,
        pub cu_ctx_create: extern "system" fn(*mut CuContext, c_uint, CuDevice) -> CuResult,
        pub cu_ctx_set_current: extern "system" fn(CuContext) -> CuResult,
        pub cu_ctx_sync: extern "system" fn() -> CuResult,
        pub cu_stream_create: extern "system" fn(*mut CuStream, c_uint) -> CuResult,
        pub cu_stream_destroy: extern "system" fn(CuStream) -> CuResult,
        pub cu_stream_sync: extern "system" fn(CuStream) -> CuResult,
        pub cu_stream_query: extern "system" fn(CuStream) -> CuResult,
        pub cu_stream_wait_event: extern "system" fn(CuStream, CuEvent, c_uint) -> CuResult,
        pub cu_event_create: extern "system" fn(*mut CuEvent, c_uint) -> CuResult,
        pub cu_event_record: extern "system" fn(CuEvent, CuStream) -> CuResult,
        pub cu_event_sync: extern "system" fn(CuEvent) -> CuResult,
        pub cu_event_elapsed_time: extern "system" fn(*mut f32, CuEvent, CuEvent) -> CuResult,
        pub cu_event_destroy: extern "system" fn(CuEvent) -> CuResult,
        pub cu_mem_alloc: extern "system" fn(*mut CuDevPtr, usize) -> CuResult,
        pub cu_mem_free: extern "system" fn(CuDevPtr) -> CuResult,
        pub cu_mem_get_info: extern "system" fn(*mut usize, *mut usize) -> CuResult,
        pub cu_memset_d8_async: extern "system" fn(CuDevPtr, u8, usize, CuStream) -> CuResult,
        pub cu_memset_d32_async: extern "system" fn(CuDevPtr, u32, usize, CuStream) -> CuResult,
        pub cu_memcpy_htod: extern "system" fn(CuDevPtr, *const c_void, usize) -> CuResult,
        pub cu_memcpy_dtoh: extern "system" fn(*mut c_void, CuDevPtr, usize) -> CuResult,
        pub cu_memcpy_htod_async: extern "system" fn(CuDevPtr, *const c_void, usize, CuStream) -> CuResult,
        pub cu_memcpy_dtoh_async: extern "system" fn(*mut c_void, CuDevPtr, usize, CuStream) -> CuResult,
        pub cu_memcpy_dtod_async: extern "system" fn(CuDevPtr, CuDevPtr, usize, CuStream) -> CuResult,
        pub cu_mem_host_alloc: extern "system" fn(*mut *mut c_void, usize, c_uint) -> CuResult,
        pub cu_mem_free_host: extern "system" fn(*mut c_void) -> CuResult,
        pub cu_mem_host_get_dev_ptr: extern "system" fn(*mut CuDevPtr, *mut c_void, c_uint) -> CuResult,
        pub cu_module_load_data: extern "system" fn(*mut CuModule, *const c_void) -> CuResult,
        pub cu_module_unload: extern "system" fn(CuModule) -> CuResult,
        pub cu_module_get_function: extern "system" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
        pub cu_module_get_global: extern "system" fn(*mut CuDevPtr, *mut usize, CuModule, *const c_char) -> CuResult,
        pub cu_func_set_attribute: extern "system" fn(CuFunction, c_int, c_int) -> CuResult,
        pub cu_launch_kernel: extern "system" fn(
            CuFunction,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            CuStream,
            *mut *mut c_void,
            *mut *mut c_void,
        ) -> CuResult,
        pub nvrtc_create: extern "system" fn(
            *mut *mut c_void,
            *const c_char,
            *const c_char,
            c_int,
            *const *const c_char,
            *const *const c_char,
        ) -> c_int,
        pub nvrtc_compile: extern "system" fn(*mut c_void, c_int, *const *const c_char) -> c_int,
        pub nvrtc_ptx_size: extern "system" fn(*mut c_void, *mut usize) -> c_int,
        pub nvrtc_ptx: extern "system" fn(*mut c_void, *mut c_char) -> c_int,
        pub nvrtc_log_size: extern "system" fn(*mut c_void, *mut usize) -> c_int,
        pub nvrtc_log: extern "system" fn(*mut c_void, *mut c_char) -> c_int,
        pub nvrtc_destroy: extern "system" fn(*mut *mut c_void) -> c_int,
        pub cublas_create: Option<extern "system" fn(*mut CublasHandle) -> c_int>,
        pub cublas_destroy: Option<extern "system" fn(CublasHandle) -> c_int>,
        pub cublas_set_stream: Option<extern "system" fn(CublasHandle, CuStream) -> c_int>,
        pub cublas_gemm_ex: Option<
            extern "system" fn(
                CublasHandle,
                c_int,
                c_int,
                c_int,
                c_int,
                c_int,
                *const c_void,
                *const c_void,
                c_int,
                c_int,
                *const c_void,
                c_int,
                c_int,
                *const c_void,
                *mut c_void,
                c_int,
                c_int,
                c_int,
                c_int,
            ) -> c_int,
        >,
        pub cublas_gemm_strided_batched_ex: Option<
            extern "system" fn(
                CublasHandle,
                c_int,
                c_int,
                c_int,
                c_int,
                c_int,
                *const c_void,
                *const c_void,
                c_int,
                c_int,
                i64,
                *const c_void,
                c_int,
                c_int,
                i64,
                *const c_void,
                *mut c_void,
                c_int,
                c_int,
                i64,
                c_int,
                c_int,
                c_int,
            ) -> c_int,
        >,
    }

    unsafe impl Send for CudaApi {}
    unsafe impl Sync for CudaApi {}

    impl CudaApi {
        pub fn load() -> Result<Self, String> {
            unsafe {
                let cuda_bin = std::env::var("CUDA_PATH")
                    .map(|p| format!("{}\\bin", p))
                    .unwrap_or_else(|_| r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin".to_string());
                let nvcuda = win::load_dll(&["nvcuda.dll"])?;
                let nvrtc_alt = format!("{}\\nvrtc64_120_0.dll", cuda_bin);
                let nvrtc = win::load_dll(&[
                    "nvrtc64_120_0.dll",
                    &nvrtc_alt,
                    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvrtc64_120_0.dll",
                ])?;
                let cublas_alt = format!("{}\\cublas64_12.dll", cuda_bin);
                let cublas = win::load_dll(&[
                    "cublas64_12.dll",
                    &cublas_alt,
                    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\cublas64_12.dll",
                ])
                .unwrap_or(ptr::null_mut());

                let (cublas_create, cublas_destroy, cublas_set_stream, cublas_gemm_ex, cublas_gemm_strided_batched_ex) =
                    if !cublas.is_null() {
                        (
                            win::load_sym(cublas, "cublasCreate_v2").ok().map(|p| std::mem::transmute(p)),
                            win::load_sym(cublas, "cublasDestroy_v2").ok().map(|p| std::mem::transmute(p)),
                            win::load_sym(cublas, "cublasSetStream_v2").ok().map(|p| std::mem::transmute(p)),
                            win::load_sym(cublas, "cublasGemmEx").ok().map(|p| std::mem::transmute(p)),
                            win::load_sym(cublas, "cublasGemmStridedBatchedEx").ok().map(|p| std::mem::transmute(p)),
                        )
                    } else {
                        (None, None, None, None, None)
                    };

                Ok(Self {
                    _nvcuda: nvcuda,
                    _nvrtc: nvrtc,
                    _cublas: cublas,
                    cu_init: std::mem::transmute(win::load_sym(nvcuda, "cuInit")?),
                    cu_device_get: std::mem::transmute(win::load_sym(nvcuda, "cuDeviceGet")?),
                    cu_device_get_name: std::mem::transmute(win::load_sym(nvcuda, "cuDeviceGetName")?),
                    cu_device_total_mem: std::mem::transmute(win::load_sym(nvcuda, "cuDeviceTotalMem_v2")?),
                    cu_device_get_attr: std::mem::transmute(win::load_sym(nvcuda, "cuDeviceGetAttribute")?),
                    cu_ctx_create: std::mem::transmute(win::load_sym(nvcuda, "cuCtxCreate_v2")?),
                    cu_ctx_set_current: std::mem::transmute(win::load_sym(nvcuda, "cuCtxSetCurrent")?),
                    cu_ctx_sync: std::mem::transmute(win::load_sym(nvcuda, "cuCtxSynchronize")?),
                    cu_stream_create: std::mem::transmute(win::load_sym(nvcuda, "cuStreamCreate")?),
                    cu_stream_destroy: std::mem::transmute(win::load_sym(nvcuda, "cuStreamDestroy_v2")?),
                    cu_stream_sync: std::mem::transmute(win::load_sym(nvcuda, "cuStreamSynchronize")?),
                    cu_stream_query: std::mem::transmute(win::load_sym(nvcuda, "cuStreamQuery")?),
                    cu_stream_wait_event: std::mem::transmute(win::load_sym(nvcuda, "cuStreamWaitEvent")?),
                    cu_event_create: std::mem::transmute(win::load_sym(nvcuda, "cuEventCreate")?),
                    cu_event_record: std::mem::transmute(win::load_sym(nvcuda, "cuEventRecord")?),
                    cu_event_sync: std::mem::transmute(win::load_sym(nvcuda, "cuEventSynchronize")?),
                    cu_event_elapsed_time: std::mem::transmute(win::load_sym(nvcuda, "cuEventElapsedTime")?),
                    cu_event_destroy: std::mem::transmute(win::load_sym(nvcuda, "cuEventDestroy_v2")?),
                    cu_mem_alloc: std::mem::transmute(win::load_sym(nvcuda, "cuMemAlloc_v2")?),
                    cu_mem_free: std::mem::transmute(win::load_sym(nvcuda, "cuMemFree_v2")?),
                    cu_mem_get_info: std::mem::transmute(win::load_sym(nvcuda, "cuMemGetInfo_v2")?),
                    cu_memset_d8_async: std::mem::transmute(win::load_sym(nvcuda, "cuMemsetD8Async")?),
                    cu_memset_d32_async: std::mem::transmute(win::load_sym(nvcuda, "cuMemsetD32Async")?),
                    cu_memcpy_htod: std::mem::transmute(win::load_sym(nvcuda, "cuMemcpyHtoD_v2")?),
                    cu_memcpy_dtoh: std::mem::transmute(win::load_sym(nvcuda, "cuMemcpyDtoH_v2")?),
                    cu_memcpy_htod_async: std::mem::transmute(win::load_sym(nvcuda, "cuMemcpyHtoDAsync_v2")?),
                    cu_memcpy_dtoh_async: std::mem::transmute(win::load_sym(nvcuda, "cuMemcpyDtoHAsync_v2")?),
                    cu_memcpy_dtod_async: std::mem::transmute(win::load_sym(nvcuda, "cuMemcpyDtoDAsync_v2")?),
                    cu_mem_host_alloc: std::mem::transmute(win::load_sym(nvcuda, "cuMemHostAlloc")?),
                    cu_mem_free_host: std::mem::transmute(win::load_sym(nvcuda, "cuMemFreeHost")?),
                    cu_mem_host_get_dev_ptr: std::mem::transmute(win::load_sym(nvcuda, "cuMemHostGetDevicePointer_v2")?),
                    cu_module_load_data: std::mem::transmute(win::load_sym(nvcuda, "cuModuleLoadData")?),
                    cu_module_unload: std::mem::transmute(win::load_sym(nvcuda, "cuModuleUnload")?),
                    cu_module_get_function: std::mem::transmute(win::load_sym(nvcuda, "cuModuleGetFunction")?),
                    cu_module_get_global: std::mem::transmute(win::load_sym(nvcuda, "cuModuleGetGlobal_v2")?),
                    cu_func_set_attribute: std::mem::transmute(win::load_sym(nvcuda, "cuFuncSetAttribute")?),
                    cu_launch_kernel: std::mem::transmute(win::load_sym(nvcuda, "cuLaunchKernel")?),
                    nvrtc_create: std::mem::transmute(win::load_sym(nvrtc, "nvrtcCreateProgram")?),
                    nvrtc_compile: std::mem::transmute(win::load_sym(nvrtc, "nvrtcCompileProgram")?),
                    nvrtc_ptx_size: std::mem::transmute(win::load_sym(nvrtc, "nvrtcGetPTXSize")?),
                    nvrtc_ptx: std::mem::transmute(win::load_sym(nvrtc, "nvrtcGetPTX")?),
                    nvrtc_log_size: std::mem::transmute(win::load_sym(nvrtc, "nvrtcGetProgramLogSize")?),
                    nvrtc_log: std::mem::transmute(win::load_sym(nvrtc, "nvrtcGetProgramLog")?),
                    nvrtc_destroy: std::mem::transmute(win::load_sym(nvrtc, "nvrtcDestroyProgram")?),
                    cublas_create,
                    cublas_destroy,
                    cublas_set_stream,
                    cublas_gemm_ex,
                    cublas_gemm_strided_batched_ex,
                })
            }
        }

        #[inline]
        pub fn ck(&self, rc: CuResult, what: &str) -> Result<(), String> {
            if rc == 0 {
                Ok(())
            } else {
                Err(format!("CUDA error {} in {}", rc, what))
            }
        }

        pub fn compile_or_load_ptx(&self, src: &str, arch: &str, name: &str) -> Result<Vec<u8>, String> {
            let mut h: u64 = 0xcbf29ce484222325;
            for &b in src.as_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            for &b in arch.as_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            let cache_dir = std::env::temp_dir().join("strata8gb_ptx_cache");
            let _ = fs::create_dir_all(&cache_dir);
            let cache_path = cache_dir.join(format!("{}_{}_{:016x}.ptx", name, arch, h));
            if let Ok(bytes) = fs::read(&cache_path) {
                if bytes.last() == Some(&0) && bytes.len() > 16 {
                    return Ok(bytes);
                }
            }

            let c_src = CString::new(src).map_err(|e| e.to_string())?;
            let c_name = CString::new(format!("{}.cu", name)).map_err(|e| e.to_string())?;
            let opt_arch = CString::new(format!("--gpu-architecture={}", arch)).unwrap();
            let opt_fmad = CString::new("--fmad=true").unwrap();
            let opts = [opt_arch.as_ptr(), opt_fmad.as_ptr()];
            unsafe {
                let mut prog = ptr::null_mut();
                let rc0 = (self.nvrtc_create)(&mut prog, c_src.as_ptr(), c_name.as_ptr(), 0, ptr::null(), ptr::null());
                if rc0 != 0 {
                    return Err(format!("nvrtcCreateProgram failed: {}", rc0));
                }
                let rc = (self.nvrtc_compile)(prog, opts.len() as c_int, opts.as_ptr());
                if rc != 0 {
                    let mut lsz = 0usize;
                    (self.nvrtc_log_size)(prog, &mut lsz);
                    let mut log = vec![0u8; lsz.max(1)];
                    (self.nvrtc_log)(prog, log.as_mut_ptr() as *mut c_char);
                    (self.nvrtc_destroy)(&mut prog);
                    return Err(format!("NVRTC compile failed ({}):\n{}", rc, String::from_utf8_lossy(&log)));
                }
                let mut ptx_sz = 0usize;
                (self.nvrtc_ptx_size)(prog, &mut ptx_sz);
                let mut ptx = vec![0u8; ptx_sz];
                (self.nvrtc_ptx)(prog, ptx.as_mut_ptr() as *mut c_char);
                (self.nvrtc_destroy)(&mut prog);
                let _ = fs::write(&cache_path, &ptx);
                Ok(ptx)
            }
        }
    }

    pub struct CuContextState {
        pub api: Arc<CudaApi>,
        pub dev: CuDevice,
        pub ctx: CuContext,
        pub st_main: CuStream,
        pub st_swap: CuStream,
        pub ev_swap: CuEvent,
        pub cublas: CublasHandle,
        pub total_vram: usize,
        pub sm_major: i32,
        pub sm_minor: i32,
        pub sm_count: i32,
    }

    unsafe impl Send for CuContextState {}
    unsafe impl Sync for CuContextState {}

    impl CuContextState {
        pub fn new(device_ordinal: i32) -> Result<Self, String> {
            let api = Arc::new(CudaApi::load()?);
            unsafe {
                api.ck((api.cu_init)(0), "cuInit")?;
                let mut dev = 0;
                api.ck((api.cu_device_get)(&mut dev, device_ordinal), "cuDeviceGet")?;
                let mut total_vram = 0usize;
                api.ck((api.cu_device_total_mem)(&mut total_vram, dev), "cuDeviceTotalMem")?;
                let mut sm_major = 0;
                let mut sm_minor = 0;
                let mut sm_count = 0;
                api.ck((api.cu_device_get_attr)(&mut sm_major, 75, dev), "sm_major")?;
                api.ck((api.cu_device_get_attr)(&mut sm_minor, 76, dev), "sm_minor")?;
                api.ck((api.cu_device_get_attr)(&mut sm_count, 16, dev), "sm_count")?;
                let mut ctx = ptr::null_mut();
                api.ck((api.cu_ctx_create)(&mut ctx, 0, dev), "cuCtxCreate")?;
                let mut st_main = ptr::null_mut();
                let mut st_swap = ptr::null_mut();
                api.ck((api.cu_stream_create)(&mut st_main, CU_STREAM_NON_BLOCKING), "st_main")?;
                api.ck((api.cu_stream_create)(&mut st_swap, CU_STREAM_NON_BLOCKING), "st_swap")?;
                let mut ev_swap = ptr::null_mut();
                api.ck((api.cu_event_create)(&mut ev_swap, CU_EVENT_DISABLE_TIMING), "ev_swap")?;
                let mut cublas = ptr::null_mut();
                if let (Some(c_create), Some(c_set)) = (api.cublas_create, api.cublas_set_stream) {
                    if c_create(&mut cublas) == 0 {
                        let _ = c_set(cublas, st_main);
                    } else {
                        cublas = ptr::null_mut();
                    }
                }
                Ok(Self {
                    api,
                    dev,
                    ctx,
                    st_main,
                    st_swap,
                    ev_swap,
                    cublas,
                    total_vram,
                    sm_major,
                    sm_minor,
                    sm_count,
                })
            }
        }

        #[inline]
        pub fn bind(&self) -> Result<(), String> {
            unsafe { self.api.ck((self.api.cu_ctx_set_current)(self.ctx), "cuCtxSetCurrent") }
        }

        pub fn free_vram(&self) -> usize {
            let _ = self.bind();
            unsafe {
                let mut free = 0usize;
                let mut total = 0usize;
                if (self.api.cu_mem_get_info)(&mut free, &mut total) == 0 {
                    free
                } else {
                    0
                }
            }
        }

        pub fn alloc(&self, bytes: usize) -> Result<CuDevPtr, String> {
            let sz = bytes.max(16);
            let mut ptr = 0u64;
            unsafe { self.api.ck((self.api.cu_mem_alloc)(&mut ptr, sz), "cuMemAlloc")? };
            Ok(ptr)
        }

        pub fn alloc_zero(&self, bytes: usize) -> Result<CuDevPtr, String> {
            let p = self.alloc(bytes)?;
            if bytes > 0 {
                unsafe {
                    self.api.ck((self.api.cu_memset_d8_async)(p, 0, bytes, self.st_main), "memset0")?;
                    self.api.ck((self.api.cu_stream_sync)(self.st_main), "memset0_sync")?;
                }
            }
            Ok(p)
        }

        pub fn free(&self, ptr: CuDevPtr) {
            if ptr != 0 {
                unsafe {
                    let _ = (self.api.cu_mem_free)(ptr);
                }
            }
        }

        pub fn htod(&self, dst: CuDevPtr, src: &[u8]) -> Result<(), String> {
            if src.is_empty() {
                return Ok(());
            }
            unsafe {
                self.api.ck((self.api.cu_memcpy_htod_async)(dst, src.as_ptr() as *const c_void, src.len(), self.st_main), "htod")?;
            }
            self.sync()
        }

        pub fn dtoh(&self, dst: &mut [u8], src: CuDevPtr) -> Result<(), String> {
            if dst.is_empty() {
                return Ok(());
            }
            unsafe {
                self.api.ck((self.api.cu_memcpy_dtoh_async)(dst.as_mut_ptr() as *mut c_void, src, dst.len(), self.st_main), "dtoh")?;
            }
            self.sync()
        }

        pub fn alloc_pinned(&self, bytes: usize) -> Result<(*mut c_void, CuDevPtr), String> {
            let sz = bytes.max(64);
            let mut host = ptr::null_mut();
            let mut devp = 0u64;
            unsafe {
                self.api.ck(
                    (self.api.cu_mem_host_alloc)(&mut host, sz, CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP),
                    "cuMemHostAlloc",
                )?;
                self.api.ck((self.api.cu_mem_host_get_dev_ptr)(&mut devp, host, 0), "cuMemHostGetDevicePointer")?;
                ptr::write_bytes(host as *mut u8, 0, sz);
            }
            Ok((host, devp))
        }

        pub fn free_pinned(&self, host: *mut c_void) {
            if !host.is_null() {
                unsafe {
                    let _ = (self.api.cu_mem_free_host)(host);
                }
            }
        }

        pub fn sync(&self) -> Result<(), String> {
            unsafe { self.api.ck((self.api.cu_stream_sync)(self.st_main), "cuStreamSynchronize") }
        }

        pub fn sync_swap(&self) -> Result<(), String> {
            unsafe { self.api.ck((self.api.cu_stream_sync)(self.st_swap), "cuStreamSynchronize(swap)") }
        }

        #[inline]
        pub fn kick(&self) {
            unsafe {
                let _ = (self.api.cu_stream_query)(self.st_main);
            }
        }

        pub fn create_timing_event(&self) -> Result<CuEvent, String> {
            let mut ev = ptr::null_mut();
            unsafe { self.api.ck((self.api.cu_event_create)(&mut ev, 0), "cuEventCreate(timing)")? };
            Ok(ev)
        }

        #[inline]
        pub fn record_event(&self, ev: CuEvent) -> Result<(), String> {
            unsafe { self.api.ck((self.api.cu_event_record)(ev, self.st_main), "cuEventRecord") }
        }

        #[inline]
        pub fn elapsed_ms(&self, start: CuEvent, end: CuEvent) -> f32 {
            let mut ms = 0.0f32;
            unsafe {
                if (self.api.cu_event_elapsed_time)(&mut ms, start, end) == 0 { ms } else { 0.0 }
            }
        }

        pub fn memset_zero_async(&self, ptr: CuDevPtr, bytes: usize, st: CuStream) -> Result<(), String> {
            if bytes == 0 {
                return Ok(());
            }
            unsafe { self.api.ck((self.api.cu_memset_d8_async)(ptr, 0, bytes, st), "memset0_async") }
        }

        pub fn htod_async(&self, dst: CuDevPtr, src: &[u8], st: CuStream) -> Result<(), String> {
            if src.is_empty() {
                return Ok(());
            }
            unsafe { self.api.ck((self.api.cu_memcpy_htod_async)(dst, src.as_ptr() as *const c_void, src.len(), st), "htod_async") }
        }

        pub fn dtoh_async(&self, dst: &mut [u8], src: CuDevPtr, st: CuStream) -> Result<(), String> {
            if dst.is_empty() {
                return Ok(());
            }
            unsafe { self.api.ck((self.api.cu_memcpy_dtoh_async)(dst.as_mut_ptr() as *mut c_void, src, dst.len(), st), "dtoh_async") }
        }

        pub fn dtod_async(&self, dst: CuDevPtr, src: CuDevPtr, bytes: usize, st: CuStream) -> Result<(), String> {
            if bytes == 0 {
                return Ok(());
            }
            unsafe { self.api.ck((self.api.cu_memcpy_dtod_async)(dst, src, bytes, st), "dtod_async") }
        }

        pub fn gemm_f16_f32(
            &self,
            n_out: i32,
            ncols: i32,
            n_in: i32,
            w_f16: CuDevPtr,
            x_f16: CuDevPtr,
            y_f32: CuDevPtr,
        ) -> Result<(), String> {
            let gemm = self.api.cublas_gemm_ex.ok_or("cublasGemmEx unavailable")?;
            if self.cublas.is_null() {
                return Err("cuBLAS handle unavailable".to_string());
            }
            let alpha: f32 = 1.0;
            let beta: f32 = 0.0;
            let rc = unsafe {
                gemm(
                    self.cublas,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    n_out,
                    ncols,
                    n_in,
                    &alpha as *const f32 as *const c_void,
                    w_f16 as *const c_void,
                    CUDA_R_16F,
                    n_in,
                    x_f16 as *const c_void,
                    CUDA_R_16F,
                    n_in,
                    &beta as *const f32 as *const c_void,
                    y_f32 as *mut c_void,
                    CUDA_R_32F,
                    n_out,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                )
            };
            if rc != 0 {
                return Err(format!("cublasGemmEx error {}", rc));
            }
            Ok(())
        }
    }
}

// =====================================================================================================================
// SECTION 3: Zero-Dependency JSON Parser & Writer
// =====================================================================================================================
mod json {
    use super::*;

    #[derive(Clone, Debug, PartialEq)]
    pub enum Val {
        Null,
        Bool(bool),
        Num(f64),
        Str(String),
        Arr(Vec<Val>),
        Obj(Vec<(String, Val)>),
    }

    impl Val {
        pub fn as_str(&self) -> Option<&str> {
            match self {
                Val::Str(s) => Some(s.as_str()),
                _ => None,
            }
        }
        pub fn as_f64(&self) -> Option<f64> {
            match self {
                Val::Num(n) => Some(*n),
                _ => None,
            }
        }
        pub fn as_i64(&self) -> Option<i64> {
            match self {
                Val::Num(n) => Some(*n as i64),
                _ => None,
            }
        }
        pub fn as_bool(&self) -> Option<bool> {
            match self {
                Val::Bool(b) => Some(*b),
                _ => None,
            }
        }
        pub fn as_arr(&self) -> Option<&[Val]> {
            match self {
                Val::Arr(v) => Some(v.as_slice()),
                _ => None,
            }
        }
        pub fn as_obj(&self) -> Option<&[(String, Val)]> {
            match self {
                Val::Obj(v) => Some(v.as_slice()),
                _ => None,
            }
        }
        pub fn get(&self, key: &str) -> Option<&Val> {
            if let Val::Obj(entries) = self {
                entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
            } else {
                None
            }
        }
    }

    pub fn escape_str(s: &str, out: &mut String) {
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    out.push_str(&format!("\\u{:04x}", c as u32));
                }
                c => out.push(c),
            }
        }
        out.push('"');
    }

    pub fn write_compact(v: &Val, sort_keys: bool, out: &mut String) {
        match v {
            Val::Null => out.push_str("null"),
            Val::Bool(true) => out.push_str("true"),
            Val::Bool(false) => out.push_str("false"),
            Val::Num(n) => {
                if n.is_finite() {
                    if *n == (*n as i64) as f64 && n.abs() < 1e15 && !n.to_string().contains('.') {
                        out.push_str(&format!("{}", *n as i64));
                    } else {
                        out.push_str(&format!("{}", n));
                    }
                } else {
                    out.push_str("null");
                }
            }
            Val::Str(s) => escape_str(s, out),
            Val::Arr(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_compact(item, sort_keys, out);
                }
                out.push(']');
            }
            Val::Obj(entries) => {
                out.push('{');
                let mut refs: Vec<&(String, Val)> = entries.iter().collect();
                if sort_keys {
                    refs.sort_by(|a, b| a.0.cmp(&b.0));
                }
                for (i, (k, val)) in refs.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    escape_str(k, out);
                    out.push(':');
                    write_compact(val, sort_keys, out);
                }
                out.push('}');
            }
        }
    }

    struct Parser<'a> {
        b: &'a [u8],
        p: usize,
    }

    impl<'a> Parser<'a> {
        fn skip_ws(&mut self) {
            while self.p < self.b.len() && matches!(self.b[self.p], b' ' | b'\t' | b'\r' | b'\n') {
                self.p += 1;
            }
        }
        fn peek(&mut self) -> Option<u8> {
            self.skip_ws();
            self.b.get(self.p).copied()
        }
        fn parse_str(&mut self) -> Result<String, String> {
            if self.b.get(self.p) != Some(&b'"') {
                return Err("Expected string quote".to_string());
            }
            self.p += 1;
            let mut out = String::new();
            while self.p < self.b.len() {
                let c = self.b[self.p];
                self.p += 1;
                if c == b'"' {
                    return Ok(out);
                }
                if c == b'\\' {
                    let esc = *self.b.get(self.p).ok_or("EOF in escape")?;
                    self.p += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            if self.p + 4 > self.b.len() {
                                return Err("Bad \\u escape".to_string());
                            }
                            let hex = std::str::from_utf8(&self.b[self.p..self.p + 4]).map_err(|e| e.to_string())?;
                            let u1 = u16::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                            self.p += 4;
                            if (0xD800..=0xDBFF).contains(&u1)
                                && self.p + 6 <= self.b.len()
                                && self.b[self.p] == b'\\'
                                && self.b[self.p + 1] == b'u'
                            {
                                let hex2 =
                                    std::str::from_utf8(&self.b[self.p + 2..self.p + 6]).map_err(|e| e.to_string())?;
                                let u2 = u16::from_str_radix(hex2, 16).map_err(|e| e.to_string())?;
                                self.p += 6;
                                let cp = 0x10000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                                out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                            } else {
                                out.push(char::from_u32(u1 as u32).unwrap_or('\u{FFFD}'));
                            }
                        }
                        other => out.push(other as char),
                    }
                } else {
                    // Decode UTF-8 sequence starting at c
                    let start = self.p - 1;
                    while self.p < self.b.len() && (self.b[self.p] & 0xC0) == 0x80 {
                        self.p += 1;
                    }
                    let s = std::str::from_utf8(&self.b[start..self.p]).map_err(|e| e.to_string())?;
                    out.push_str(s);
                }
            }
            Err("Unterminated string".to_string())
        }

        fn parse_val(&mut self) -> Result<Val, String> {
            match self.peek().ok_or("Unexpected EOF")? {
                b'n' => {
                    if self.b[self.p..].starts_with(b"null") {
                        self.p += 4;
                        Ok(Val::Null)
                    } else {
                        Err("Bad null".to_string())
                    }
                }
                b't' => {
                    if self.b[self.p..].starts_with(b"true") {
                        self.p += 4;
                        Ok(Val::Bool(true))
                    } else {
                        Err("Bad true".to_string())
                    }
                }
                b'f' => {
                    if self.b[self.p..].starts_with(b"false") {
                        self.p += 5;
                        Ok(Val::Bool(false))
                    } else {
                        Err("Bad false".to_string())
                    }
                }
                b'"' => Ok(Val::Str(self.parse_str()?)),
                b'[' => {
                    self.p += 1;
                    let mut v = Vec::new();
                    if self.peek() == Some(b']') {
                        self.p += 1;
                        return Ok(Val::Arr(v));
                    }
                    loop {
                        v.push(self.parse_val()?);
                        match self.peek() {
                            Some(b',') => self.p += 1,
                            Some(b']') => {
                                self.p += 1;
                                break;
                            }
                            _ => return Err("Expected ',' or ']'".to_string()),
                        }
                    }
                    Ok(Val::Arr(v))
                }
                b'{' => {
                    self.p += 1;
                    let mut v = Vec::new();
                    if self.peek() == Some(b'}') {
                        self.p += 1;
                        return Ok(Val::Obj(v));
                    }
                    loop {
                        if self.peek() != Some(b'"') {
                            return Err("Expected object key".to_string());
                        }
                        let k = self.parse_str()?;
                        if self.peek() != Some(b':') {
                            return Err("Expected ':'".to_string());
                        }
                        self.p += 1;
                        let val = self.parse_val()?;
                        v.push((k, val));
                        match self.peek() {
                            Some(b',') => self.p += 1,
                            Some(b'}') => {
                                self.p += 1;
                                break;
                            }
                            _ => return Err("Expected ',' or '}'".to_string()),
                        }
                    }
                    Ok(Val::Obj(v))
                }
                b'-' | b'0'..=b'9' => {
                    let s = self.p;
                    if self.b[self.p] == b'-' {
                        self.p += 1;
                    }
                    while self.p < self.b.len()
                        && matches!(self.b[self.p], b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-')
                    {
                        self.p += 1;
                    }
                    let txt = std::str::from_utf8(&self.b[s..self.p]).map_err(|e| e.to_string())?;
                    let n: f64 = txt.parse().map_err(|_| format!("Bad number {}", txt))?;
                    Ok(Val::Num(n))
                }
                c => Err(format!("Unexpected byte 0x{:02x}", c)),
            }
        }
    }

    pub fn parse(src: &str) -> Result<Val, String> {
        let mut p = Parser { b: src.as_bytes(), p: 0 };
        p.parse_val()
    }
}

// =====================================================================================================================
// SECTION 4: Quantization Codecs, Lookup Tables, AVX2/FMA Kernels & CPU MoE Thread Pool
// =====================================================================================================================
mod quant {
    use super::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(i32)]
    pub enum GgmlType {
        F32 = 0,
        F16 = 1,
        Q4_0 = 2,
        Q4_1 = 3,
        Q5_0 = 6,
        Q5_1 = 7,
        Q8_0 = 8,
        Q8_1 = 9,
        Q2_K = 10,
        Q3_K = 11,
        Q4_K = 12,
        Q5_K = 13,
        Q6_K = 14,
        Q8_K = 15,
        IQ2_XXS = 16,
        IQ2_XS = 17,
        IQ3_XXS = 18,
        IQ1_S = 19,
        IQ4_NL = 20,
        IQ3_S = 21,
        IQ2_S = 22,
        IQ4_XS = 23,
        IQ1_M = 29,
        BF16 = 30,
        MXFP4 = 39,
    }

    impl GgmlType {
        pub fn from_i32(v: i32) -> Result<Self, String> {
            match v {
                0 => Ok(Self::F32),
                1 => Ok(Self::F16),
                2 => Ok(Self::Q4_0),
                3 => Ok(Self::Q4_1),
                6 => Ok(Self::Q5_0),
                7 => Ok(Self::Q5_1),
                8 => Ok(Self::Q8_0),
                9 => Ok(Self::Q8_1),
                10 => Ok(Self::Q2_K),
                11 => Ok(Self::Q3_K),
                12 => Ok(Self::Q4_K),
                13 => Ok(Self::Q5_K),
                14 => Ok(Self::Q6_K),
                15 => Ok(Self::Q8_K),
                16 => Ok(Self::IQ2_XXS),
                17 => Ok(Self::IQ2_XS),
                18 => Ok(Self::IQ3_XXS),
                19 => Ok(Self::IQ1_S),
                20 => Ok(Self::IQ4_NL),
                21 => Ok(Self::IQ3_S),
                22 => Ok(Self::IQ2_S),
                23 => Ok(Self::IQ4_XS),
                29 => Ok(Self::IQ1_M),
                30 => Ok(Self::BF16),
                39 => Ok(Self::MXFP4),
                _ => Err(format!("Unsupported ggml_type {}", v)),
            }
        }

        pub fn blck(self) -> usize {
            match self {
                Self::F32 | Self::F16 | Self::BF16 => 1,
                Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::Q8_1 | Self::IQ4_NL | Self::MXFP4 => 32,
                _ => 256,
            }
        }

        pub fn block_bytes(self) -> usize {
            match self {
                Self::F32 => 4,
                Self::F16 | Self::BF16 => 2,
                Self::Q4_0 | Self::IQ4_NL => 18,
                Self::Q4_1 => 20,
                Self::Q5_0 => 22,
                Self::Q5_1 => 24,
                Self::Q8_0 => 34,
                Self::Q8_1 => 36,
                Self::MXFP4 => 17,
                Self::Q2_K => 84,
                Self::Q3_K => 110,
                Self::Q4_K => 144,
                Self::Q5_K => 176,
                Self::Q6_K => 210,
                Self::Q8_K => 292,
                Self::IQ2_XXS => 66,
                Self::IQ2_XS => 74,
                Self::IQ2_S => 82,
                Self::IQ3_XXS => 98,
                Self::IQ3_S => 110,
                Self::IQ4_XS => 136,
                Self::IQ1_S => 50,
                Self::IQ1_M => 56,
            }
        }

        pub fn row_bytes(self, n_in: usize) -> usize {
            let b = self.blck();
            assert!(n_in % b == 0, "n_in {} not divisible by block size {} for {:?}", n_in, b, self);
            (n_in / b) * self.block_bytes()
        }

        pub fn q8_act_type(self) -> Self {
            match self {
                Self::F32 | Self::F16 | Self::BF16 => Self::F32,
                Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::Q8_1 | Self::IQ4_NL | Self::MXFP4 => Self::Q8_0,
                _ => Self::Q8_K,
            }
        }

        pub fn name(self) -> &'static str {
            match self {
                Self::F32 => "F32",
                Self::F16 => "F16",
                Self::Q4_0 => "Q4_0",
                Self::Q4_1 => "Q4_1",
                Self::Q5_0 => "Q5_0",
                Self::Q5_1 => "Q5_1",
                Self::Q8_0 => "Q8_0",
                Self::Q8_1 => "Q8_1",
                Self::Q2_K => "Q2_K",
                Self::Q3_K => "Q3_K",
                Self::Q4_K => "Q4_K",
                Self::Q5_K => "Q5_K",
                Self::Q6_K => "Q6_K",
                Self::Q8_K => "Q8_K",
                Self::IQ2_XXS => "IQ2_XXS",
                Self::IQ2_XS => "IQ2_XS",
                Self::IQ3_XXS => "IQ3_XXS",
                Self::IQ1_S => "IQ1_S",
                Self::IQ4_NL => "IQ4_NL",
                Self::IQ3_S => "IQ3_S",
                Self::IQ2_S => "IQ2_S",
                Self::IQ4_XS => "IQ4_XS",
                Self::IQ1_M => "IQ1_M",
                Self::BF16 => "BF16",
                Self::MXFP4 => "MXFP4",
            }
        }
    }

    #[inline(always)]
    pub fn f16_to_f32(h: u16) -> f32 {
        let sign = ((h as u32) & 0x8000) << 16;
        let exp = (h >> 10) & 0x1F;
        let mant = (h & 0x03FF) as u32;
        let bits = if exp == 0 {
            if mant == 0 {
                sign
            } else {
                let mut m = mant;
                let mut e = 113u32;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x03FF;
                sign | (e << 23) | (m << 13)
            }
        } else if exp == 31 {
            sign | 0x7F80_0000 | (mant << 13)
        } else {
            sign | (((exp as u32) + 112) << 23) | (mant << 13)
        };
        f32::from_bits(bits)
    }

    #[inline(always)]
    pub fn f32_to_f16(v: f32) -> u16 {
        let b = v.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp = ((b >> 23) & 0xFF) as i32;
        let mant = b & 0x7F_FFFF;
        if exp == 255 {
            if mant != 0 {
                return sign | 0x7E00;
            }
            return sign | 0x7C00;
        }
        let e = exp - 112;
        if e >= 31 {
            return sign | 0x7C00;
        }
        if e <= 0 {
            if e < -10 {
                return sign;
            }
            let m = (mant | 0x80_0000) >> (14 - e);
            return sign | (m as u16);
        }
        let round = (mant + 0x0FFF + ((mant >> 13) & 1)) >> 13;
        if round >= 0x0400 {
            let e2 = e + 1;
            if e2 >= 31 {
                sign | 0x7C00
            } else {
                sign | ((e2 as u16) << 10)
            }
        } else {
            sign | ((e as u16) << 10) | (round as u16)
        }
    }

    static F16_LUT_INIT: std::sync::Once = std::sync::Once::new();
    static mut F16_LUT: [f32; 65536] = [0.0; 65536];

    #[inline(always)]
    pub fn f16_lut_ptr() -> *const f32 {
        F16_LUT_INIT.call_once(|| unsafe {
            let p = ptr::addr_of_mut!(F16_LUT) as *mut f32;
            for i in 0..65536usize {
                *p.add(i) = f16_to_f32(i as u16);
            }
        });
        ptr::addr_of!(F16_LUT) as *const f32
    }

    static IQ3_LUT_INIT: std::sync::Once = std::sync::Once::new();
    static mut SIGN8_LUT: [u64; 256] = [0; 256];
    static mut SCALES_I16_YMM: [[i16; 16]; 16] = [[0; 16]; 16];

    #[inline(always)]
    pub fn iq3_luts() -> (*const u64, *const [i16; 16]) {
        IQ3_LUT_INIT.call_once(|| unsafe {
            let sp = ptr::addr_of_mut!(SIGN8_LUT) as *mut u64;
            for b in 0..256usize {
                let mut v = 0u64;
                for k in 0..8usize {
                    let byte: u8 = if ((b >> k) & 1) != 0 { 0xFF } else { 0x01 };
                    v |= (byte as u64) << (k * 8);
                }
                *sp.add(b) = v;
            }
            let scp = ptr::addr_of_mut!(SCALES_I16_YMM) as *mut [i16; 16];
            for ls in 0..16usize {
                let s = (2 * ls + 1) as i16;
                *scp.add(ls) = [s; 16];
            }
        });
        (ptr::addr_of!(SIGN8_LUT) as *const u64, ptr::addr_of!(SCALES_I16_YMM) as *const [i16; 16])
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    pub unsafe fn stream_copy_avx2(mut src: *const u8, mut dst: *mut u8, mut len: usize) {
        let align_rem = (32 - ((dst as usize) & 31)) & 31;
        let head = align_rem.min(len);
        if head > 0 {
            ptr::copy_nonoverlapping(src, dst, head);
            src = src.add(head);
            dst = dst.add(head);
            len -= head;
        }
        while len >= 128 {
            let v0 = _mm256_loadu_si256(src as *const __m256i);
            let v1 = _mm256_loadu_si256(src.add(32) as *const __m256i);
            let v2 = _mm256_loadu_si256(src.add(64) as *const __m256i);
            let v3 = _mm256_loadu_si256(src.add(96) as *const __m256i);
            _mm256_stream_si256(dst as *mut __m256i, v0);
            _mm256_stream_si256(dst.add(32) as *mut __m256i, v1);
            _mm256_stream_si256(dst.add(64) as *mut __m256i, v2);
            _mm256_stream_si256(dst.add(96) as *mut __m256i, v3);
            src = src.add(128);
            dst = dst.add(128);
            len -= 128;
        }
        while len >= 32 {
            let v0 = _mm256_loadu_si256(src as *const __m256i);
            _mm256_stream_si256(dst as *mut __m256i, v0);
            src = src.add(32);
            dst = dst.add(32);
            len -= 32;
        }
        if len > 0 {
            ptr::copy_nonoverlapping(src, dst, len);
        }
        _mm_sfence();
    }

    #[inline(always)]
    pub unsafe fn fast_stream_copy(src: *const u8, dst: *mut u8, len: usize) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            stream_copy_avx2(src, dst, len);
            return;
        }
        ptr::copy_nonoverlapping(src, dst, len);
    }

    #[inline(always)]
    pub fn bf16_to_f32(h: u16) -> f32 {
        f32::from_bits((h as u32) << 16)
    }

    #[inline(always)]
    pub fn f32_to_bf16(v: f32) -> u16 {
        let mut b = v.to_bits();
        if (b & 0x7FFF_FFFF) > 0x7F80_0000 {
            return ((b >> 16) | 0x0040) as u16;
        }
        b = b.wrapping_add(0x7FFF + ((b >> 16) & 1));
        (b >> 16) as u16
    }

    #[inline(always)]
    pub fn e8m0_to_f32_half(x: u8) -> f32 {
        let bits = if x < 2 { 0x0020_0000u32 << x } else { ((x as u32) - 1) << 23 };
        f32::from_bits(bits)
    }

    pub static KVALUES_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
    pub static KVALUES_FP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

    #[rustfmt::skip]
    pub static IQ3S_GRID: [u32; 512] = [
        0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
        0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
        0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
        0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
        0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
        0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
        0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
        0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
        0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
        0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
        0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
        0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
        0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
        0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
        0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
        0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
        0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
        0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
        0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
        0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
        0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
        0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
        0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
        0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
        0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
        0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
        0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
        0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
        0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
        0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
        0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
        0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
        0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
        0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
        0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
        0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
        0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
        0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
        0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
        0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
        0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
        0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
        0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
        0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
        0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
        0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
        0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
        0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
        0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
        0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
        0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
        0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
        0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
        0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
        0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
        0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
        0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
        0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
        0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
        0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
        0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
        0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
        0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
        0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
    ];

    #[rustfmt::skip]
    pub static IQ2S_GRID: [u64; 1024] = [
        0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
        0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x080808080819192b,
        0x0808080808192b19, 0x08080808082b0808, 0x08080808082b082b, 0x08080808082b1919,
        0x08080808082b2b08, 0x0808080819080819, 0x0808080819081908, 0x080808081908192b,
        0x0808080819082b19, 0x0808080819190808, 0x080808081919082b, 0x0808080819191919,
        0x0808080819192b08, 0x08080808192b0819, 0x08080808192b1908, 0x08080808192b192b,
        0x08080808192b2b19, 0x080808082b080808, 0x080808082b08082b, 0x080808082b081919,
        0x080808082b082b08, 0x080808082b190819, 0x080808082b191908, 0x080808082b2b0808,
        0x080808082b2b1919, 0x080808082b2b2b2b, 0x0808081908080819, 0x0808081908081908,
        0x080808190808192b, 0x0808081908082b19, 0x0808081908190808, 0x080808190819082b,
        0x0808081908191919, 0x0808081908192b08, 0x08080819082b0819, 0x08080819082b1908,
        0x0808081919080808, 0x080808191908082b, 0x0808081919081919, 0x0808081919082b08,
        0x0808081919190819, 0x0808081919191908, 0x080808191919192b, 0x0808081919192b19,
        0x08080819192b0808, 0x08080819192b1919, 0x08080819192b2b08, 0x080808192b080819,
        0x080808192b081908, 0x080808192b190808, 0x080808192b19082b, 0x080808192b191919,
        0x080808192b2b0819, 0x080808192b2b1908, 0x0808082b08080808, 0x0808082b0808082b,
        0x0808082b08081919, 0x0808082b08082b08, 0x0808082b08190819, 0x0808082b08191908,
        0x0808082b082b0808, 0x0808082b082b2b2b, 0x0808082b19080819, 0x0808082b19081908,
        0x0808082b1908192b, 0x0808082b19082b19, 0x0808082b19190808, 0x0808082b19191919,
        0x0808082b2b080808, 0x0808082b2b081919, 0x0808082b2b082b2b, 0x0808082b2b191908,
        0x0808082b2b2b082b, 0x0808190808080819, 0x0808190808081908, 0x080819080808192b,
        0x0808190808082b19, 0x0808190808190808, 0x080819080819082b, 0x0808190808191919,
        0x0808190808192b08, 0x08081908082b0819, 0x08081908082b1908, 0x08081908082b192b,
        0x08081908082b2b19, 0x0808190819080808, 0x080819081908082b, 0x0808190819081919,
        0x0808190819082b08, 0x0808190819082b2b, 0x0808190819190819, 0x0808190819191908,
        0x080819081919192b, 0x0808190819192b19, 0x08081908192b0808, 0x08081908192b082b,
        0x08081908192b1919, 0x080819082b080819, 0x080819082b081908, 0x080819082b08192b,
        0x080819082b082b19, 0x080819082b190808, 0x080819082b191919, 0x080819082b192b08,
        0x080819082b2b0819, 0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b,
        0x0808191908081919, 0x0808191908082b08, 0x0808191908082b2b, 0x0808191908190819,
        0x0808191908191908, 0x080819190819192b, 0x0808191908192b19, 0x08081919082b0808,
        0x08081919082b1919, 0x08081919082b2b08, 0x0808191919080819, 0x0808191919081908,
        0x080819191908192b, 0x0808191919082b19, 0x0808191919190808, 0x080819191919082b,
        0x0808191919191919, 0x0808191919192b08, 0x08081919192b0819, 0x08081919192b1908,
        0x080819192b080808, 0x080819192b08082b, 0x080819192b081919, 0x080819192b082b08,
        0x080819192b190819, 0x080819192b191908, 0x080819192b2b0808, 0x0808192b08080819,
        0x0808192b08081908, 0x0808192b0808192b, 0x0808192b08082b19, 0x0808192b08190808,
        0x0808192b08191919, 0x0808192b19080808, 0x0808192b19081919, 0x0808192b19082b08,
        0x0808192b19190819, 0x0808192b19191908, 0x0808192b192b0808, 0x0808192b2b080819,
        0x0808192b2b081908, 0x0808192b2b190808, 0x08082b0808080808, 0x08082b080808082b,
        0x08082b0808081919, 0x08082b0808082b08, 0x08082b0808190819, 0x08082b0808191908,
        0x08082b080819192b, 0x08082b0808192b19, 0x08082b08082b0808, 0x08082b08082b1919,
        0x08082b08082b2b2b, 0x08082b0819080819, 0x08082b0819081908, 0x08082b081908192b,
        0x08082b0819082b19, 0x08082b0819190808, 0x08082b081919082b, 0x08082b0819191919,
        0x08082b0819192b08, 0x08082b08192b0819, 0x08082b08192b1908, 0x08082b082b080808,
        0x08082b082b081919, 0x08082b082b191908, 0x08082b082b2b2b2b, 0x08082b1908080819,
        0x08082b1908081908, 0x08082b1908190808, 0x08082b190819082b, 0x08082b1908191919,
        0x08082b1908192b08, 0x08082b19082b0819, 0x08082b1919080808, 0x08082b1919081919,
        0x08082b1919082b08, 0x08082b1919190819, 0x08082b1919191908, 0x08082b19192b0808,
        0x08082b192b080819, 0x08082b192b190808, 0x08082b2b08080808, 0x08082b2b08190819,
        0x08082b2b08191908, 0x08082b2b082b082b, 0x08082b2b082b2b08, 0x08082b2b082b2b2b,
        0x08082b2b19190808, 0x08082b2b2b192b19, 0x0819080808080819, 0x0819080808081908,
        0x081908080808192b, 0x0819080808082b19, 0x0819080808190808, 0x081908080819082b,
        0x0819080808191919, 0x0819080808192b08, 0x08190808082b0819, 0x08190808082b1908,
        0x08190808082b192b, 0x0819080819080808, 0x081908081908082b, 0x0819080819081919,
        0x0819080819082b08, 0x0819080819190819, 0x0819080819191908, 0x081908081919192b,
        0x0819080819192b19, 0x08190808192b0808, 0x08190808192b082b, 0x08190808192b1919,
        0x08190808192b2b08, 0x081908082b080819, 0x081908082b081908, 0x081908082b08192b,
        0x081908082b190808, 0x081908082b191919, 0x081908082b192b08, 0x081908082b2b0819,
        0x081908082b2b1908, 0x0819081908080808, 0x081908190808082b, 0x0819081908081919,
        0x0819081908082b08, 0x0819081908082b2b, 0x0819081908190819, 0x0819081908191908,
        0x081908190819192b, 0x0819081908192b19, 0x08190819082b0808, 0x08190819082b082b,
        0x08190819082b1919, 0x08190819082b2b08, 0x0819081919080819, 0x0819081919081908,
        0x081908191908192b, 0x0819081919082b19, 0x0819081919190808, 0x081908191919082b,
        0x0819081919191919, 0x0819081919192b08, 0x08190819192b0819, 0x08190819192b1908,
        0x081908192b080808, 0x081908192b08082b, 0x081908192b081919, 0x081908192b082b08,
        0x081908192b190819, 0x081908192b191908, 0x0819082b08080819, 0x0819082b08081908,
        0x0819082b08082b19, 0x0819082b08190808, 0x0819082b08191919, 0x0819082b082b0819,
        0x0819082b082b1908, 0x0819082b19080808, 0x0819082b19081919, 0x0819082b19190819,
        0x0819082b19191908, 0x0819082b2b080819, 0x0819082b2b081908, 0x0819082b2b190808,
        0x0819190808080808, 0x081919080808082b, 0x0819190808081919, 0x0819190808082b08,
        0x0819190808190819, 0x0819190808191908, 0x081919080819192b, 0x0819190808192b19,
        0x08191908082b0808, 0x08191908082b1919, 0x08191908082b2b08, 0x0819190819080819,
        0x0819190819081908, 0x081919081908192b, 0x0819190819082b19, 0x0819190819190808,
        0x081919081919082b, 0x0819190819191919, 0x0819190819192b08, 0x08191908192b0819,
        0x08191908192b1908, 0x081919082b080808, 0x081919082b08082b, 0x081919082b081919,
        0x081919082b082b08, 0x081919082b190819, 0x081919082b191908, 0x081919082b2b0808,
        0x0819191908080819, 0x0819191908081908, 0x081919190808192b, 0x0819191908082b19,
        0x0819191908190808, 0x081919190819082b, 0x0819191908191919, 0x0819191908192b08,
        0x08191919082b0819, 0x08191919082b1908, 0x0819191919080808, 0x081919191908082b,
        0x0819191919081919, 0x0819191919082b08, 0x0819191919190819, 0x0819191919191908,
        0x08191919192b0808, 0x081919192b080819, 0x081919192b081908, 0x081919192b190808,
        0x0819192b08080808, 0x0819192b08081919, 0x0819192b08082b08, 0x0819192b08190819,
        0x0819192b08191908, 0x0819192b082b0808, 0x0819192b19080819, 0x0819192b19081908,
        0x0819192b19190808, 0x0819192b2b080808, 0x0819192b2b2b2b2b, 0x08192b0808080819,
        0x08192b0808081908, 0x08192b080808192b, 0x08192b0808082b19, 0x08192b0808190808,
        0x08192b0808191919, 0x08192b0808192b08, 0x08192b08082b0819, 0x08192b0819080808,
        0x08192b081908082b, 0x08192b0819081919, 0x08192b0819082b08, 0x08192b0819190819,
        0x08192b0819191908, 0x08192b08192b0808, 0x08192b082b080819, 0x08192b082b081908,
        0x08192b1908080808, 0x08192b190808082b, 0x08192b1908081919, 0x08192b1908082b08,
        0x08192b1908190819, 0x08192b1908191908, 0x08192b19082b0808, 0x08192b1919080819,
        0x08192b1919081908, 0x08192b1919190808, 0x08192b19192b2b19, 0x08192b192b2b082b,
        0x08192b2b08081908, 0x08192b2b08190808, 0x08192b2b19080808, 0x08192b2b1919192b,
        0x082b080808080808, 0x082b08080808082b, 0x082b080808081919, 0x082b080808082b08,
        0x082b080808190819, 0x082b080808191908, 0x082b08080819192b, 0x082b080808192b19,
        0x082b0808082b0808, 0x082b0808082b1919, 0x082b0808082b2b2b, 0x082b080819080819,
        0x082b080819081908, 0x082b080819190808, 0x082b08081919082b, 0x082b080819191919,
        0x082b0808192b1908, 0x082b08082b080808, 0x082b08082b082b2b, 0x082b08082b191908,
        0x082b08082b2b2b2b, 0x082b081908080819, 0x082b081908081908, 0x082b081908190808,
        0x082b08190819082b, 0x082b081908191919, 0x082b0819082b0819, 0x082b081919080808,
        0x082b08191908082b, 0x082b081919081919, 0x082b081919190819, 0x082b081919191908,
        0x082b0819192b0808, 0x082b08192b080819, 0x082b08192b081908, 0x082b08192b190808,
        0x082b082b08080808, 0x082b082b08082b2b, 0x082b082b082b082b, 0x082b082b082b2b08,
        0x082b082b082b2b2b, 0x082b082b19081908, 0x082b082b19190808, 0x082b082b2b082b08,
        0x082b082b2b082b2b, 0x082b082b2b2b2b08, 0x082b190808080819, 0x082b190808081908,
        0x082b19080808192b, 0x082b190808082b19, 0x082b190808190808, 0x082b190808191919,
        0x082b190808192b08, 0x082b1908082b0819, 0x082b1908082b1908, 0x082b190819080808,
        0x082b19081908082b, 0x082b190819081919, 0x082b190819082b08, 0x082b190819190819,
        0x082b190819191908, 0x082b1908192b0808, 0x082b19082b080819, 0x082b19082b081908,
        0x082b19082b190808, 0x082b191908080808, 0x082b191908081919, 0x082b191908082b08,
        0x082b191908190819, 0x082b191908191908, 0x082b1919082b0808, 0x082b191919080819,
        0x082b191919081908, 0x082b191919190808, 0x082b1919192b192b, 0x082b19192b080808,
        0x082b192b08080819, 0x082b192b08081908, 0x082b192b08190808, 0x082b192b19080808,
        0x082b192b19192b19, 0x082b2b0808080808, 0x082b2b0808081919, 0x082b2b0808190819,
        0x082b2b0808191908, 0x082b2b0819080819, 0x082b2b0819081908, 0x082b2b0819190808,
        0x082b2b082b082b2b, 0x082b2b082b2b2b2b, 0x082b2b1908080819, 0x082b2b1908081908,
        0x082b2b1908190808, 0x082b2b192b191919, 0x082b2b2b08082b2b, 0x082b2b2b082b082b,
        0x082b2b2b192b1908, 0x082b2b2b2b082b08, 0x082b2b2b2b082b2b, 0x1908080808080819,
        0x1908080808081908, 0x190808080808192b, 0x1908080808082b19, 0x1908080808190808,
        0x190808080819082b, 0x1908080808191919, 0x1908080808192b08, 0x1908080808192b2b,
        0x19080808082b0819, 0x19080808082b1908, 0x19080808082b192b, 0x1908080819080808,
        0x190808081908082b, 0x1908080819081919, 0x1908080819082b08, 0x1908080819082b2b,
        0x1908080819190819, 0x1908080819191908, 0x190808081919192b, 0x1908080819192b19,
        0x19080808192b0808, 0x19080808192b082b, 0x19080808192b1919, 0x190808082b080819,
        0x190808082b081908, 0x190808082b190808, 0x190808082b191919, 0x190808082b192b08,
        0x190808082b2b0819, 0x190808082b2b1908, 0x1908081908080808, 0x190808190808082b,
        0x1908081908081919, 0x1908081908082b08, 0x1908081908190819, 0x1908081908191908,
        0x190808190819192b, 0x1908081908192b19, 0x19080819082b0808, 0x19080819082b082b,
        0x19080819082b1919, 0x1908081919080819, 0x1908081919081908, 0x190808191908192b,
        0x1908081919082b19, 0x1908081919190808, 0x190808191919082b, 0x1908081919191919,
        0x1908081919192b08, 0x19080819192b0819, 0x19080819192b1908, 0x190808192b080808,
        0x190808192b08082b, 0x190808192b081919, 0x190808192b082b08, 0x190808192b190819,
        0x190808192b191908, 0x190808192b2b0808, 0x1908082b08080819, 0x1908082b08081908,
        0x1908082b08190808, 0x1908082b0819082b, 0x1908082b08191919, 0x1908082b08192b08,
        0x1908082b082b1908, 0x1908082b19080808, 0x1908082b19081919, 0x1908082b19082b08,
        0x1908082b19190819, 0x1908082b19191908, 0x1908082b192b0808, 0x1908082b2b080819,
        0x1908082b2b081908, 0x1908190808080808, 0x190819080808082b, 0x1908190808081919,
        0x1908190808082b08, 0x1908190808082b2b, 0x1908190808190819, 0x1908190808191908,
        0x190819080819192b, 0x1908190808192b19, 0x19081908082b0808, 0x19081908082b082b,
        0x19081908082b1919, 0x19081908082b2b08, 0x1908190819080819, 0x1908190819081908,
        0x190819081908192b, 0x1908190819082b19, 0x1908190819190808, 0x190819081919082b,
        0x1908190819191919, 0x1908190819192b08, 0x19081908192b0819, 0x19081908192b1908,
        0x190819082b080808, 0x190819082b08082b, 0x190819082b081919, 0x190819082b082b08,
        0x190819082b190819, 0x190819082b191908, 0x190819082b2b0808, 0x1908191908080819,
        0x1908191908081908, 0x190819190808192b, 0x1908191908082b19, 0x1908191908190808,
        0x190819190819082b, 0x1908191908191919, 0x1908191908192b08, 0x19081919082b0819,
        0x19081919082b1908, 0x1908191919080808, 0x190819191908082b, 0x1908191919081919,
        0x1908191919082b08, 0x1908191919190819, 0x1908191919191908, 0x19081919192b0808,
        0x19081919192b2b2b, 0x190819192b080819, 0x190819192b081908, 0x190819192b190808,
        0x1908192b08080808, 0x1908192b0808082b, 0x1908192b08081919, 0x1908192b08082b08,
        0x1908192b08190819, 0x1908192b08191908, 0x1908192b082b0808, 0x1908192b19080819,
        0x1908192b19081908, 0x1908192b19190808, 0x1908192b2b080808, 0x1908192b2b2b1919,
        0x19082b0808080819, 0x19082b0808081908, 0x19082b0808082b19, 0x19082b0808190808,
        0x19082b080819082b, 0x19082b0808191919, 0x19082b0808192b08, 0x19082b08082b0819,
        0x19082b08082b1908, 0x19082b0819080808, 0x19082b081908082b, 0x19082b0819081919,
        0x19082b0819082b08, 0x19082b0819190819, 0x19082b0819191908, 0x19082b08192b0808,
        0x19082b082b081908, 0x19082b082b190808, 0x19082b1908080808, 0x19082b190808082b,
        0x19082b1908081919, 0x19082b1908082b08, 0x19082b1908190819, 0x19082b1908191908,
        0x19082b19082b0808, 0x19082b1919080819, 0x19082b1919081908, 0x19082b1919190808,
        0x19082b192b080808, 0x19082b192b19192b, 0x19082b2b08080819, 0x19082b2b08081908,
        0x19082b2b08190808, 0x19082b2b19080808, 0x1919080808080808, 0x191908080808082b,
        0x1919080808081919, 0x1919080808082b08, 0x1919080808190819, 0x1919080808191908,
        0x191908080819192b, 0x1919080808192b19, 0x19190808082b0808, 0x19190808082b082b,
        0x19190808082b1919, 0x19190808082b2b08, 0x1919080819080819, 0x1919080819081908,
        0x191908081908192b, 0x1919080819082b19, 0x1919080819190808, 0x191908081919082b,
        0x1919080819191919, 0x1919080819192b08, 0x19190808192b0819, 0x19190808192b1908,
        0x191908082b080808, 0x191908082b08082b, 0x191908082b081919, 0x191908082b082b08,
        0x191908082b190819, 0x191908082b191908, 0x1919081908080819, 0x1919081908081908,
        0x191908190808192b, 0x1919081908082b19, 0x1919081908190808, 0x191908190819082b,
        0x1919081908191919, 0x1919081908192b08, 0x19190819082b0819, 0x19190819082b1908,
        0x1919081919080808, 0x191908191908082b, 0x1919081919081919, 0x1919081919082b08,
        0x1919081919190819, 0x1919081919191908, 0x19190819192b0808, 0x191908192b080819,
        0x191908192b081908, 0x191908192b190808, 0x1919082b08080808, 0x1919082b08081919,
        0x1919082b08082b08, 0x1919082b08190819, 0x1919082b08191908, 0x1919082b082b0808,
        0x1919082b19080819, 0x1919082b19081908, 0x1919082b19190808, 0x1919082b192b2b19,
        0x1919082b2b080808, 0x1919190808080819, 0x1919190808081908, 0x191919080808192b,
        0x1919190808082b19, 0x1919190808190808, 0x191919080819082b, 0x1919190808191919,
        0x1919190808192b08, 0x19191908082b0819, 0x19191908082b1908, 0x1919190819080808,
        0x191919081908082b, 0x1919190819081919, 0x1919190819082b08, 0x1919190819190819,
        0x1919190819191908, 0x19191908192b0808, 0x191919082b080819, 0x191919082b081908,
        0x191919082b190808, 0x1919191908080808, 0x191919190808082b, 0x1919191908081919,
        0x1919191908082b08, 0x1919191908190819, 0x1919191908191908, 0x19191919082b0808,
        0x1919191919080819, 0x1919191919081908, 0x1919191919190808, 0x191919192b080808,
        0x1919192b08080819, 0x1919192b08081908, 0x1919192b08190808, 0x1919192b082b192b,
        0x1919192b19080808, 0x19192b0808080808, 0x19192b080808082b, 0x19192b0808081919,
        0x19192b0808082b08, 0x19192b0808190819, 0x19192b0808191908, 0x19192b08082b0808,
        0x19192b0819080819, 0x19192b0819081908, 0x19192b0819190808, 0x19192b0819192b2b,
        0x19192b082b080808, 0x19192b1908080819, 0x19192b1908081908, 0x19192b1908190808,
        0x19192b1919080808, 0x19192b2b08080808, 0x19192b2b08192b19, 0x19192b2b2b081919,
        0x19192b2b2b2b2b08, 0x192b080808080819, 0x192b080808081908, 0x192b08080808192b,
        0x192b080808190808, 0x192b08080819082b, 0x192b080808191919, 0x192b080808192b08,
        0x192b0808082b0819, 0x192b0808082b1908, 0x192b080819080808, 0x192b080819081919,
        0x192b080819082b08, 0x192b080819190819, 0x192b080819191908, 0x192b0808192b0808,
        0x192b08082b081908, 0x192b08082b190808, 0x192b081908080808, 0x192b08190808082b,
        0x192b081908081919, 0x192b081908082b08, 0x192b081908190819, 0x192b081908191908,
        0x192b0819082b0808, 0x192b081919080819, 0x192b081919081908, 0x192b081919190808,
        0x192b08192b080808, 0x192b08192b192b19, 0x192b082b08081908, 0x192b082b08190808,
        0x192b082b19080808, 0x192b082b1919192b, 0x192b082b2b2b0819, 0x192b190808080808,
        0x192b190808081919, 0x192b190808082b08, 0x192b190808190819, 0x192b190808191908,
        0x192b1908082b0808, 0x192b190819080819, 0x192b190819081908, 0x192b190819190808,
        0x192b19082b080808, 0x192b191908080819, 0x192b191908081908, 0x192b191908190808,
        0x192b191919080808, 0x192b191919082b2b, 0x192b1919192b2b08, 0x192b19192b19082b,
        0x192b192b08080808, 0x192b192b2b191908, 0x192b2b0808080819, 0x192b2b0808081908,
        0x192b2b0808190808, 0x192b2b08192b1919, 0x192b2b082b192b08, 0x192b2b1908080808,
        0x192b2b19082b2b2b, 0x192b2b2b1908082b, 0x192b2b2b2b2b0819, 0x2b08080808080808,
        0x2b0808080808082b, 0x2b08080808081919, 0x2b08080808082b08, 0x2b08080808190819,
        0x2b08080808191908, 0x2b08080808192b19, 0x2b080808082b0808, 0x2b080808082b1919,
        0x2b08080819080819, 0x2b08080819081908, 0x2b08080819190808, 0x2b0808081919082b,
        0x2b08080819191919, 0x2b08080819192b08, 0x2b080808192b0819, 0x2b0808082b080808,
        0x2b0808082b081919, 0x2b0808082b190819, 0x2b0808082b191908, 0x2b08081908080819,
        0x2b08081908081908, 0x2b08081908082b19, 0x2b08081908190808, 0x2b0808190819082b,
        0x2b08081908191919, 0x2b08081908192b08, 0x2b080819082b0819, 0x2b080819082b1908,
        0x2b08081919080808, 0x2b0808191908082b, 0x2b08081919081919, 0x2b08081919082b08,
        0x2b08081919190819, 0x2b08081919191908, 0x2b0808192b080819, 0x2b0808192b081908,
        0x2b0808192b190808, 0x2b0808192b2b2b19, 0x2b08082b08080808, 0x2b08082b08081919,
        0x2b08082b08082b2b, 0x2b08082b08190819, 0x2b08082b08191908, 0x2b08082b19080819,
        0x2b08082b19081908, 0x2b08082b19190808, 0x2b08190808080819, 0x2b08190808081908,
        0x2b0819080808192b, 0x2b08190808082b19, 0x2b08190808190808, 0x2b0819080819082b,
        0x2b08190808191919, 0x2b08190808192b08, 0x2b081908082b0819, 0x2b08190819080808,
        0x2b0819081908082b, 0x2b08190819081919, 0x2b08190819082b08, 0x2b08190819190819,
        0x2b08190819191908, 0x2b081908192b0808, 0x2b0819082b080819, 0x2b0819082b081908,
        0x2b0819082b190808, 0x2b08191908080808, 0x2b0819190808082b, 0x2b08191908081919,
        0x2b08191908082b08, 0x2b08191908190819, 0x2b08191908191908, 0x2b081919082b0808,
        0x2b08191919080819, 0x2b08191919081908, 0x2b08191919190808, 0x2b0819192b080808,
        0x2b0819192b082b2b, 0x2b08192b08080819, 0x2b08192b08081908, 0x2b08192b08190808,
        0x2b08192b082b2b19, 0x2b08192b19080808, 0x2b082b0808080808, 0x2b082b0808081919,
        0x2b082b0808190819, 0x2b082b0808191908, 0x2b082b0819080819, 0x2b082b0819081908,
        0x2b082b0819190808, 0x2b082b082b2b082b, 0x2b082b1908080819, 0x2b082b1908081908,
        0x2b082b1919080808, 0x2b082b19192b1919, 0x2b082b2b082b082b, 0x2b082b2b19192b08,
        0x2b082b2b19192b2b, 0x2b082b2b2b08082b, 0x2b082b2b2b2b082b, 0x2b19080808080819,
        0x2b19080808081908, 0x2b19080808082b19, 0x2b19080808190808, 0x2b1908080819082b,
        0x2b19080808191919, 0x2b19080808192b08, 0x2b190808082b1908, 0x2b19080819080808,
        0x2b1908081908082b, 0x2b19080819081919, 0x2b19080819082b08, 0x2b19080819190819,
        0x2b19080819191908, 0x2b190808192b0808, 0x2b1908082b080819, 0x2b1908082b081908,
        0x2b1908082b190808, 0x2b19081908080808, 0x2b19081908081919, 0x2b19081908190819,
        0x2b19081908191908, 0x2b19081919080819, 0x2b19081919081908, 0x2b19081919190808,
        0x2b19081919192b2b, 0x2b19082b08080819, 0x2b19082b08081908, 0x2b19082b08190808,
        0x2b19082b19080808, 0x2b19082b2b2b192b, 0x2b19190808080808, 0x2b1919080808082b,
        0x2b19190808081919, 0x2b19190808082b08, 0x2b19190808190819, 0x2b19190808191908,
        0x2b191908082b0808, 0x2b19190819080819, 0x2b19190819081908, 0x2b19190819190808,
        0x2b1919082b080808, 0x2b1919082b19192b, 0x2b19191908080819, 0x2b19191908081908,
        0x2b19191908190808, 0x2b19191919080808, 0x2b1919192b192b08, 0x2b1919192b2b0819,
        0x2b19192b08080808, 0x2b19192b1908192b, 0x2b19192b192b1908, 0x2b192b0808080819,
        0x2b192b0808081908, 0x2b192b0808190808, 0x2b192b08082b192b, 0x2b192b0819080808,
        0x2b192b082b2b2b19, 0x2b192b1908080808, 0x2b192b1919082b19, 0x2b192b191919082b,
        0x2b192b2b2b190808, 0x2b2b080808080808, 0x2b2b080808081919, 0x2b2b080808082b2b,
        0x2b2b080808191908, 0x2b2b0808082b082b, 0x2b2b0808082b2b2b, 0x2b2b080819080819,
        0x2b2b080819081908, 0x2b2b080819190808, 0x2b2b08082b2b082b, 0x2b2b08082b2b2b2b,
        0x2b2b081919080808, 0x2b2b0819192b1919, 0x2b2b082b0808082b, 0x2b2b082b08082b2b,
        0x2b2b082b082b082b, 0x2b2b082b082b2b08, 0x2b2b082b082b2b2b, 0x2b2b082b2b08082b,
        0x2b2b082b2b082b08, 0x2b2b082b2b082b2b, 0x2b2b082b2b2b2b08, 0x2b2b190808080819,
        0x2b2b190808081908, 0x2b2b190808190808, 0x2b2b190819080808, 0x2b2b19082b082b19,
        0x2b2b19082b2b1908, 0x2b2b191908080808, 0x2b2b191908192b19, 0x2b2b192b19190819,
        0x2b2b2b0808082b2b, 0x2b2b2b08082b2b08, 0x2b2b2b082b2b082b, 0x2b2b2b1919191908,
        0x2b2b2b192b08192b, 0x2b2b2b2b08082b08, 0x2b2b2b2b08082b2b, 0x2b2b2b2b082b0808,
        0x2b2b2b2b082b082b, 0x2b2b2b2b082b2b08, 0x2b2b2b2b2b082b08, 0x2b2b2b2b2b2b2b2b,
    ];

    #[inline(always)]
    fn rd_u16(b: &[u8]) -> u16 {
        u16::from_le_bytes([b[0], b[1]])
    }
    #[inline(always)]
    fn rd_u32(b: &[u8]) -> u32 {
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }
    #[inline(always)]
    fn rd_f32(b: &[u8]) -> f32 {
        f32::from_bits(rd_u32(b))
    }

    pub fn dequant_row(ty: GgmlType, src: &[u8], dst: &mut [f32]) {
        let n = dst.len();
        match ty {
            GgmlType::F32 => {
                for i in 0..n {
                    dst[i] = rd_f32(&src[i * 4..]);
                }
            }
            GgmlType::F16 => {
                for i in 0..n {
                    dst[i] = f16_to_f32(rd_u16(&src[i * 2..]));
                }
            }
            GgmlType::BF16 => {
                for i in 0..n {
                    dst[i] = bf16_to_f32(rd_u16(&src[i * 2..]));
                }
            }
            GgmlType::Q4_0 => {
                for ib in 0..n / 32 {
                    let b = &src[ib * 18..ib * 18 + 18];
                    let d = f16_to_f32(rd_u16(b));
                    let o = &mut dst[ib * 32..ib * 32 + 32];
                    for j in 0..16 {
                        o[j] = ((b[2 + j] & 0x0F) as i32 - 8) as f32 * d;
                        o[j + 16] = ((b[2 + j] >> 4) as i32 - 8) as f32 * d;
                    }
                }
            }
            GgmlType::IQ4_NL => {
                for ib in 0..n / 32 {
                    let b = &src[ib * 18..ib * 18 + 18];
                    let d = f16_to_f32(rd_u16(b));
                    let o = &mut dst[ib * 32..ib * 32 + 32];
                    for j in 0..16 {
                        o[j] = KVALUES_IQ4NL[(b[2 + j] & 0x0F) as usize] as f32 * d;
                        o[j + 16] = KVALUES_IQ4NL[(b[2 + j] >> 4) as usize] as f32 * d;
                    }
                }
            }
            GgmlType::MXFP4 => {
                for ib in 0..n / 32 {
                    let b = &src[ib * 17..ib * 17 + 17];
                    let d = e8m0_to_f32_half(b[0]);
                    let o = &mut dst[ib * 32..ib * 32 + 32];
                    for j in 0..16 {
                        o[j] = KVALUES_FP4[(b[1 + j] & 0x0F) as usize] as f32 * d;
                        o[j + 16] = KVALUES_FP4[(b[1 + j] >> 4) as usize] as f32 * d;
                    }
                }
            }
            GgmlType::Q5_0 => {
                for ib in 0..n / 32 {
                    let b = &src[ib * 22..ib * 22 + 22];
                    let d = f16_to_f32(rd_u16(b));
                    let qh = rd_u32(&b[2..6]);
                    let o = &mut dst[ib * 32..ib * 32 + 32];
                    for j in 0..16 {
                        let xh0 = (((qh >> j) & 1) << 4) as i32;
                        let xh1 = (((qh >> (j + 16)) & 1) << 4) as i32;
                        o[j] = (((b[6 + j] & 0x0F) as i32 | xh0) - 16) as f32 * d;
                        o[j + 16] = (((b[6 + j] >> 4) as i32 | xh1) - 16) as f32 * d;
                    }
                }
            }
            GgmlType::Q8_0 => {
                for ib in 0..n / 32 {
                    let b = &src[ib * 34..ib * 34 + 34];
                    let d = f16_to_f32(rd_u16(b));
                    let o = &mut dst[ib * 32..ib * 32 + 32];
                    for j in 0..32 {
                        o[j] = (b[2 + j] as i8) as f32 * d;
                    }
                }
            }
            GgmlType::Q5_K => {
                for ib in 0..n / 256 {
                    let b = &src[ib * 176..ib * 176 + 176];
                    let d = f16_to_f32(rd_u16(b));
                    let dmin = f16_to_f32(rd_u16(&b[2..4]));
                    let mut utmp = [
                        rd_u32(&b[4..8]),
                        rd_u32(&b[8..12]),
                        rd_u32(&b[12..16]),
                        0u32,
                    ];
                    utmp[3] = ((utmp[2] >> 4) & 0x0f0f0f0f) | (((utmp[1] >> 6) & 0x03030303) << 4);
                    let uaux = utmp[1] & 0x3f3f3f3f;
                    utmp[1] = (utmp[2] & 0x0f0f0f0f) | (((utmp[0] >> 6) & 0x03030303) << 4);
                    utmp[2] = uaux;
                    utmp[0] &= 0x3f3f3f3f;
                    let mut scales = [0u8; 8];
                    let mut mins = [0u8; 8];
                    for k in 0..4 {
                        scales[k] = ((utmp[0] >> (8 * k)) & 0xFF) as u8;
                        scales[k + 4] = ((utmp[1] >> (8 * k)) & 0xFF) as u8;
                        mins[k] = ((utmp[2] >> (8 * k)) & 0xFF) as u8;
                        mins[k + 4] = ((utmp[3] >> (8 * k)) & 0xFF) as u8;
                    }
                    let qh = &b[16..48];
                    let qs = &b[48..176];
                    let o = &mut dst[ib * 256..ib * 256 + 256];
                    let mut m: u8 = 1;
                    let mut is = 0usize;
                    for j in 0..4 {
                        let d1 = d * (scales[is] as f32);
                        let m1 = dmin * (mins[is] as f32);
                        let d2 = d * (scales[is + 1] as f32);
                        let m2 = dmin * (mins[is + 1] as f32);
                        is += 2;
                        for l in 0..32 {
                            let ql = qs[j * 32 + l];
                            let v0 = (ql & 0x0F) + if (qh[l] & m) != 0 { 16 } else { 0 };
                            let v1 = (ql >> 4) + if (qh[l] & (m << 1)) != 0 { 16 } else { 0 };
                            o[j * 64 + l] = d1 * (v0 as f32) - m1;
                            o[j * 64 + 32 + l] = d2 * (v1 as f32) - m2;
                        }
                        m <<= 2;
                    }
                }
            }
            GgmlType::Q6_K => {
                for ib in 0..n / 256 {
                    let b = &src[ib * 210..ib * 210 + 210];
                    let ql = &b[0..128];
                    let qh = &b[128..192];
                    let scales = &b[192..208];
                    let d = f16_to_f32(rd_u16(&b[208..210]));
                    let o = &mut dst[ib * 256..ib * 256 + 256];
                    for j in 0..2 {
                        let q4 = &ql[j * 64..];
                        let qhm = &qh[j * 32..];
                        let sc = &scales[j * 8..];
                        let out = &mut o[j * 128..];
                        for l in 0..32 {
                            let is = l / 16;
                            let q1 = (((q4[l] & 0xF) | (((qhm[l] >> 0) & 3) << 4)) as i32) - 32;
                            let q2 = (((q4[l + 32] & 0xF) | (((qhm[l] >> 2) & 3) << 4)) as i32) - 32;
                            let q3 = (((q4[l] >> 4) | (((qhm[l] >> 4) & 3) << 4)) as i32) - 32;
                            let q4v = (((q4[l + 32] >> 4) | (((qhm[l] >> 6) & 3) << 4)) as i32) - 32;
                            out[l] = d * (sc[is] as i8 as f32) * (q1 as f32);
                            out[l + 32] = d * (sc[is + 2] as i8 as f32) * (q2 as f32);
                            out[l + 64] = d * (sc[is + 4] as i8 as f32) * (q3 as f32);
                            out[l + 96] = d * (sc[is + 6] as i8 as f32) * (q4v as f32);
                        }
                    }
                }
            }
            GgmlType::IQ3_S => {
                for ib in 0..n / 256 {
                    let b = &src[ib * 110..ib * 110 + 110];
                    let d = f16_to_f32(rd_u16(b));
                    let qs = &b[2..66];
                    let qh = &b[66..74];
                    let signs = &b[74..106];
                    let scales = &b[106..110];
                    let o = &mut dst[ib * 256..ib * 256 + 256];
                    for ib32 in 0..8 {
                        let ls = if (ib32 & 1) == 0 {
                            scales[ib32 / 2] & 0x0F
                        } else {
                            scales[ib32 / 2] >> 4
                        };
                        let db = d * (1 + 2 * (ls as i32)) as f32;
                        let qhv = qh[ib32] as usize;
                        for l in 0..4 {
                            let g1 = IQ3S_GRID[qs[8 * ib32 + 2 * l] as usize | ((qhv << (8 - 2 * l)) & 0x100)];
                            let g2 = IQ3S_GRID[qs[8 * ib32 + 2 * l + 1] as usize | ((qhv << (7 - 2 * l)) & 0x100)];
                            let sb = signs[4 * ib32 + l];
                            let gbytes = [
                                (g1 & 0xFF) as u8,
                                ((g1 >> 8) & 0xFF) as u8,
                                ((g1 >> 16) & 0xFF) as u8,
                                ((g1 >> 24) & 0xFF) as u8,
                                (g2 & 0xFF) as u8,
                                ((g2 >> 8) & 0xFF) as u8,
                                ((g2 >> 16) & 0xFF) as u8,
                                ((g2 >> 24) & 0xFF) as u8,
                            ];
                            for k in 0..8 {
                                let mag = gbytes[k] as f32;
                                o[ib32 * 32 + l * 8 + k] = db * if ((sb >> k) & 1) != 0 { -mag } else { mag };
                            }
                        }
                    }
                }
            }
            GgmlType::IQ2_S => {
                for ib in 0..n / 256 {
                    let b = &src[ib * 82..ib * 82 + 82];
                    let d = f16_to_f32(rd_u16(b));
                    let qs = &b[2..34];
                    let signs = &b[34..66];
                    let qh = &b[66..74];
                    let scales = &b[74..82];
                    let o = &mut dst[ib * 256..ib * 256 + 256];
                    for ib32 in 0..8 {
                        let ls0 = (scales[ib32] & 0x0F) as i32;
                        let ls1 = (scales[ib32] >> 4) as i32;
                        let db0 = d * (0.5 + ls0 as f32) * 0.25;
                        let db1 = d * (0.5 + ls1 as f32) * 0.25;
                        let qhv = qh[ib32] as usize;
                        for l in 0..4 {
                            let db = if l < 2 { db0 } else { db1 };
                            let grid = IQ2S_GRID[qs[4 * ib32 + l] as usize | ((qhv << (8 - 2 * l)) & 0x300)];
                            let sb = signs[4 * ib32 + l];
                            for k in 0..8 {
                                let mag = ((grid >> (8 * k)) & 0xFF) as u8 as f32;
                                o[ib32 * 32 + l * 8 + k] = db * if ((sb >> k) & 1) != 0 { -mag } else { mag };
                            }
                        }
                    }
                }
            }
            _ => panic!("dequant_row unsupported type {:?}", ty),
        }
    }

    pub fn quantize_row_q5_0(src: &[f32], dst: &mut [u8]) {
        for ib in 0..src.len() / 32 {
            let x = &src[ib * 32..ib * 32 + 32];
            let mut amax = 0.0f32;
            let mut max = 0.0f32;
            for &v in x {
                if v.abs() > amax {
                    amax = v.abs();
                    max = v;
                }
            }
            let d = max / -16.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let out = &mut dst[ib * 22..ib * 22 + 22];
            out[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
            let mut qh = 0u32;
            for j in 0..16 {
                let x0 = x[j] * id;
                let x1 = x[j + 16] * id;
                let xi0 = ((x0 + 16.5) as u8).min(31);
                let xi1 = ((x1 + 16.5) as u8).min(31);
                out[6 + j] = (xi0 & 0x0F) | ((xi1 & 0x0F) << 4);
                qh |= (((xi0 & 0x10) >> 4) as u32) << j;
                qh |= (((xi1 & 0x10) >> 4) as u32) << (j + 16);
            }
            out[2..6].copy_from_slice(&qh.to_le_bytes());
        }
    }

    pub fn quantize_row_q8_0(src: &[f32], dst: &mut [u8]) {
        for ib in 0..src.len() / 32 {
            let x = &src[ib * 32..ib * 32 + 32];
            let mut amax = 0.0f32;
            for &v in x {
                let av = v.abs();
                if av > amax {
                    amax = av;
                }
            }
            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let out = &mut dst[ib * 34..ib * 34 + 34];
            out[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
            for j in 0..32 {
                let q = (x[j] * id).round().clamp(-127.0, 127.0) as i8;
                out[2 + j] = q as u8;
            }
        }
    }

    pub fn quantize_row_q8_K(src: &[f32], dst: &mut [u8]) {
        for ib in 0..src.len() / 256 {
            let x = &src[ib * 256..ib * 256 + 256];
            let mut amax = 0.0f32;
            let mut max = 0.0f32;
            for &v in x {
                if v.abs() > amax {
                    amax = v.abs();
                    max = v;
                }
            }
            let out = &mut dst[ib * 292..ib * 292 + 292];
            if amax == 0.0 {
                out.fill(0);
                continue;
            }
            let iscale = -127.0 / max;
            let d = 1.0 / iscale;
            out[0..4].copy_from_slice(&d.to_le_bytes());
            for j in 0..16 {
                let mut bsum = 0i32;
                for l in 0..16 {
                    let q = (x[j * 16 + l] * iscale).round().clamp(-128.0, 127.0) as i32;
                    out[4 + j * 16 + l] = (q as i8) as u8;
                    bsum += q;
                }
                out[260 + j * 2..260 + j * 2 + 2].copy_from_slice(&(bsum as i16).to_le_bytes());
            }
        }
    }

    pub fn quantize_for_type(w_ty: GgmlType, src: &[f32], dst: &mut [u8]) {
        match w_ty.q8_act_type() {
            GgmlType::Q8_0 => quantize_row_q8_0(src, dst),
            GgmlType::Q8_K => quantize_row_q8_K(src, dst),
            _ => {
                let bytes = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * 4) };
                dst[..bytes.len()].copy_from_slice(bytes);
            }
        }
    }

    pub fn dot_scalar(ty: GgmlType, n: usize, w_row: &[u8], y_q: &[u8]) -> f32 {
        match ty {
            GgmlType::F32 => {
                // y_q holds F32 here if activation matches F32, or convert fallback
                let mut s = 0.0f32;
                for i in 0..n {
                    s += rd_f32(&w_row[i * 4..]) * rd_f32(&y_q[i * 4..]);
                }
                s
            }
            GgmlType::Q8_0 => {
                let mut sumf = 0.0f32;
                for ib in 0..n / 32 {
                    let x = &w_row[ib * 34..];
                    let y = &y_q[ib * 34..];
                    let mut sumi = 0i32;
                    for j in 0..32 {
                        sumi += (x[2 + j] as i8 as i32) * (y[2 + j] as i8 as i32);
                    }
                    sumf += (sumi as f32) * (f16_to_f32(rd_u16(x)) * f16_to_f32(rd_u16(y)));
                }
                sumf
            }
            GgmlType::Q5_0 => {
                let mut sumf = 0.0f32;
                for ib in 0..n / 32 {
                    let x = &w_row[ib * 22..];
                    let y = &y_q[ib * 34..];
                    let qh = rd_u32(&x[2..6]);
                    let mut sumi = 0i32;
                    for j in 0..16 {
                        let xh0 = (((qh >> j) & 1) << 4) as i32;
                        let xh1 = (((qh >> (j + 16)) & 1) << 4) as i32;
                        let x0 = ((x[6 + j] & 0x0F) as i32 | xh0) - 16;
                        let x1 = ((x[6 + j] >> 4) as i32 | xh1) - 16;
                        sumi += x0 * (y[2 + j] as i8 as i32) + x1 * (y[2 + j + 16] as i8 as i32);
                    }
                    sumf += (f16_to_f32(rd_u16(x)) * f16_to_f32(rd_u16(y))) * (sumi as f32);
                }
                sumf
            }
            GgmlType::IQ4_NL => {
                let mut sumf = 0.0f32;
                for ib in 0..n / 32 {
                    let x = &w_row[ib * 18..];
                    let y = &y_q[ib * 34..];
                    let mut sumi = 0i32;
                    for j in 0..16 {
                        sumi += (y[2 + j] as i8 as i32) * (KVALUES_IQ4NL[(x[2 + j] & 0xF) as usize] as i32);
                        sumi += (y[2 + j + 16] as i8 as i32) * (KVALUES_IQ4NL[(x[2 + j] >> 4) as usize] as i32);
                    }
                    sumf += (f16_to_f32(rd_u16(x)) * f16_to_f32(rd_u16(y))) * (sumi as f32);
                }
                sumf
            }
            GgmlType::MXFP4 => {
                let mut sumf = 0.0f32;
                for ib in 0..n / 32 {
                    let x = &w_row[ib * 17..];
                    let y = &y_q[ib * 34..];
                    let mut sumi = 0i32;
                    for j in 0..16 {
                        sumi += (y[2 + j] as i8 as i32) * (KVALUES_FP4[(x[1 + j] & 0xF) as usize] as i32);
                        sumi += (y[2 + j + 16] as i8 as i32) * (KVALUES_FP4[(x[1 + j] >> 4) as usize] as i32);
                    }
                    sumf += (e8m0_to_f32_half(x[0]) * f16_to_f32(rd_u16(y))) * (sumi as f32);
                }
                sumf
            }
            GgmlType::IQ3_S => {
                let mut sumf = 0.0f32;
                for ib in 0..n / 256 {
                    let b = &w_row[ib * 110..];
                    let y = &y_q[ib * 292..];
                    let d = f16_to_f32(rd_u16(b)) * rd_f32(y);
                    let qs = &b[2..66];
                    let qh = &b[66..74];
                    let signs = &b[74..106];
                    let scales = &b[106..110];
                    let q8 = &y[4..260];
                    let mut block_sumi = 0i32;
                    for ib32 in 0..8 {
                        let ls = if (ib32 & 1) == 0 {
                            scales[ib32 / 2] & 0xF
                        } else {
                            scales[ib32 / 2] >> 4
                        };
                        let qhv = qh[ib32] as usize;
                        let mut sub = 0i32;
                        for l in 0..4 {
                            let g1 = IQ3S_GRID[qs[8 * ib32 + 2 * l] as usize | ((qhv << (8 - 2 * l)) & 0x100)];
                            let g2 = IQ3S_GRID[qs[8 * ib32 + 2 * l + 1] as usize | ((qhv << (7 - 2 * l)) & 0x100)];
                            let sb = signs[4 * ib32 + l];
                            let gbytes = [
                                (g1 & 0xFF) as u8,
                                ((g1 >> 8) & 0xFF) as u8,
                                ((g1 >> 16) & 0xFF) as u8,
                                ((g1 >> 24) & 0xFF) as u8,
                                (g2 & 0xFF) as u8,
                                ((g2 >> 8) & 0xFF) as u8,
                                ((g2 >> 16) & 0xFF) as u8,
                                ((g2 >> 24) & 0xFF) as u8,
                            ];
                            for k in 0..8 {
                                let w = gbytes[k] as i32;
                                let q = q8[ib32 * 32 + l * 8 + k] as i8 as i32;
                                sub += if ((sb >> k) & 1) != 0 { -w * q } else { w * q };
                            }
                        }
                        block_sumi += sub * (1 + 2 * (ls as i32));
                    }
                    sumf += d * (block_sumi as f32);
                }
                sumf
            }
            GgmlType::IQ2_S => {
                let mut sumf = 0.0f32;
                for ib in 0..n / 256 {
                    let b = &w_row[ib * 82..];
                    let y = &y_q[ib * 292..];
                    let d = f16_to_f32(rd_u16(b)) * rd_f32(y);
                    let qs = &b[2..34];
                    let signs = &b[34..66];
                    let qh = &b[66..74];
                    let scales = &b[74..82];
                    let q8 = &y[4..260];
                    let mut block_sumi = 0i32;
                    for ib32 in 0..8 {
                        let ls0 = (scales[ib32] & 0xF) as i32;
                        let ls1 = (scales[ib32] >> 4) as i32;
                        let qhv = qh[ib32] as usize;
                        let mut s0 = 0i32;
                        let mut s1 = 0i32;
                        for l in 0..4 {
                            let grid = IQ2S_GRID[qs[4 * ib32 + l] as usize | ((qhv << (8 - 2 * l)) & 0x300)];
                            let sb = signs[4 * ib32 + l];
                            let mut acc = 0i32;
                            for k in 0..8 {
                                let w = ((grid >> (8 * k)) & 0xFF) as u8 as i32;
                                let q = q8[ib32 * 32 + l * 8 + k] as i8 as i32;
                                acc += if ((sb >> k) & 1) != 0 { -w * q } else { w * q };
                            }
                            if l < 2 {
                                s0 += acc;
                            } else {
                                s1 += acc;
                            }
                        }
                        block_sumi += s0 * (2 * ls0 + 1) + s1 * (2 * ls1 + 1);
                    }
                    sumf += 0.125 * d * (block_sumi as f32);
                }
                sumf
            }
            GgmlType::Q5_K => {
                let mut sumf = 0.0f32;
                for ib in 0..n / 256 {
                    let x = &w_row[ib * 176..];
                    let y = &y_q[ib * 292..];
                    let d = f16_to_f32(rd_u16(x)) * rd_f32(y);
                    let dmin = f16_to_f32(rd_u16(&x[2..4])) * rd_f32(y);
                    let mut utmp = [rd_u32(&x[4..8]), rd_u32(&x[8..12]), rd_u32(&x[12..16]), 0u32];
                    utmp[3] = ((utmp[2] >> 4) & 0x0f0f0f0f) | (((utmp[1] >> 6) & 0x03030303) << 4);
                    let uaux = utmp[1] & 0x3f3f3f3f;
                    utmp[1] = (utmp[2] & 0x0f0f0f0f) | (((utmp[0] >> 6) & 0x03030303) << 4);
                    utmp[2] = uaux;
                    utmp[0] &= 0x3f3f3f3f;
                    let mut sc = [0i32; 8];
                    let mut mn = [0i32; 8];
                    for k in 0..4 {
                        sc[k] = ((utmp[0] >> (8 * k)) & 0xFF) as i32;
                        sc[k + 4] = ((utmp[1] >> (8 * k)) & 0xFF) as i32;
                        mn[k] = ((utmp[2] >> (8 * k)) & 0xFF) as i32;
                        mn[k + 4] = ((utmp[3] >> (8 * k)) & 0xFF) as i32;
                    }
                    let mut sum_m = 0i32;
                    for j in 0..16 {
                        let bs = rd_u16(&y[260 + j * 2..]) as i16 as i32;
                        sum_m += bs * mn[j / 2];
                    }
                    let qh = &x[16..48];
                    let qs = &x[48..176];
                    let q8 = &y[4..260];
                    let mut sum_d = 0i32;
                    let mut m: u8 = 1;
                    for j in 0..4 {
                        let s0 = sc[2 * j];
                        let s1 = sc[2 * j + 1];
                        let mut a0 = 0i32;
                        let mut a1 = 0i32;
                        for l in 0..32 {
                            let ql = qs[j * 32 + l];
                            let w0 = (ql & 0xF) as i32 + if (qh[l] & m) != 0 { 16 } else { 0 };
                            let w1 = (ql >> 4) as i32 + if (qh[l] & (m << 1)) != 0 { 16 } else { 0 };
                            a0 += w0 * (q8[j * 64 + l] as i8 as i32);
                            a1 += w1 * (q8[j * 64 + 32 + l] as i8 as i32);
                        }
                        sum_d += a0 * s0 + a1 * s1;
                        m <<= 2;
                    }
                    sumf += d * (sum_d as f32) - dmin * (sum_m as f32);
                }
                sumf
            }
            GgmlType::Q6_K => {
                let mut sumf = 0.0f32;
                for ib in 0..n / 256 {
                    let x = &w_row[ib * 210..];
                    let y = &y_q[ib * 292..];
                    let d = f16_to_f32(rd_u16(&x[208..210])) * rd_f32(y);
                    let ql = &x[0..128];
                    let qh = &x[128..192];
                    let scales = &x[192..208];
                    let q8 = &y[4..260];
                    let mut block_sum = 0i32;
                    for j in 0..2 {
                        let q4 = &ql[j * 64..];
                        let qhm = &qh[j * 32..];
                        let sc = &scales[j * 8..];
                        let q8j = &q8[j * 128..];
                        for l in 0..32 {
                            let is = l / 16;
                            let q1 = (((q4[l] & 0xF) | (((qhm[l] >> 0) & 3) << 4)) as i32) - 32;
                            let q2 = (((q4[l + 32] & 0xF) | (((qhm[l] >> 2) & 3) << 4)) as i32) - 32;
                            let q3 = (((q4[l] >> 4) | (((qhm[l] >> 4) & 3) << 4)) as i32) - 32;
                            let q4v = (((q4[l + 32] >> 4) | (((qhm[l] >> 6) & 3) << 4)) as i32) - 32;
                            block_sum += (q1 * (q8j[l] as i8 as i32)) * (sc[is] as i8 as i32)
                                + (q2 * (q8j[l + 32] as i8 as i32)) * (sc[is + 2] as i8 as i32)
                                + (q3 * (q8j[l + 64] as i8 as i32)) * (sc[is + 4] as i8 as i32)
                                + (q4v * (q8j[l + 96] as i8 as i32)) * (sc[is + 6] as i8 as i32);
                        }
                    }
                    sumf += d * (block_sum as f32);
                }
                sumf
            }
            _ => panic!("dot_scalar unsupported {:?}", ty),
        }
    }

    // ---- AVX2 + FMA High-Throughput CPU Kernels (Ryzen 7 6800H) ----
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum256_ps(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let sum = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum);
        let sums = _mm_add_ps(sum, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn mul_sum_i8_quads_avx2(x: __m256i, y: __m256i) -> __m256i {
        let ax = _mm256_sign_epi8(x, x);
        let sy = _mm256_sign_epi8(y, x);
        let dot = _mm256_maddubs_epi16(ax, sy);
        _mm256_madd_epi16(dot, _mm256_set1_epi16(1))
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_iq4_nl_q8_0_x4_avx2(n: usize, out: &mut [f32; 4], w_base: *const u8, row_bytes: usize, y_q: *const u8) {
        let nb = n / 32;
        let lut = f16_lut_ptr();
        let kvals = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let m4 = _mm_set1_epi8(0x0F);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let w0 = w_base;
        let w1 = w_base.add(row_bytes);
        let w2 = w_base.add(row_bytes * 2);
        let w3 = w_base.add(row_bytes * 3);

        for ib in 0..nb {
            let off = ib * 18;
            let yoff = ib * 34;
            let dy = *lut.add(ptr::read_unaligned(y_q.add(yoff) as *const u16).to_le() as usize);
            let qy = _mm256_loadu_si256(y_q.add(yoff + 2) as *const __m256i);

            macro_rules! step_row {
                ($wp:expr, $acc:expr) => {{
                    let p = $wp.add(off);
                    let d = *lut.add(ptr::read_unaligned(p as *const u16).to_le() as usize) * dy;
                    let q4 = _mm_loadu_si128(p.add(2) as *const __m128i);
                    let lo = _mm_shuffle_epi8(kvals, _mm_and_si128(q4, m4));
                    let hi = _mm_shuffle_epi8(kvals, _mm_and_si128(_mm_srli_epi16(q4, 4), m4));
                    let qx = _mm256_set_m128i(hi, lo);
                    let pr = mul_sum_i8_quads_avx2(qx, qy);
                    $acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(pr), $acc);
                }};
            }
            step_row!(w0, acc0);
            step_row!(w1, acc1);
            step_row!(w2, acc2);
            step_row!(w3, acc3);
        }
        out[0] = hsum256_ps(acc0);
        out[1] = hsum256_ps(acc1);
        out[2] = hsum256_ps(acc2);
        out[3] = hsum256_ps(acc3);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q5_0_q8_0_x4_avx2(n: usize, out: &mut [f32; 4], w_base: *const u8, row_bytes: usize, y_q: *const u8) {
        let nb = n / 32;
        let lut = f16_lut_ptr();
        let m4 = _mm_set1_epi8(0x0F);
        let bias16 = _mm256_set1_epi8(16);
        let bit_mask = _mm_setr_epi8(
            0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, -128i8,
            0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, -128i8,
        );
        let bm = _mm256_set_m128i(bit_mask, bit_mask);
        let shuf0 = _mm256_setr_epi8(
            0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
            2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3,
        );
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let w0 = w_base;
        let w1 = w_base.add(row_bytes);
        let w2 = w_base.add(row_bytes * 2);
        let w3 = w_base.add(row_bytes * 3);

        for ib in 0..nb {
            let off = ib * 22;
            let yoff = ib * 34;
            let dy = *lut.add(ptr::read_unaligned(y_q.add(yoff) as *const u16).to_le() as usize);
            let qy = _mm256_loadu_si256(y_q.add(yoff + 2) as *const __m256i);

            macro_rules! step_row {
                ($wp:expr, $acc:expr) => {{
                    let p = $wp.add(off);
                    let d = *lut.add(ptr::read_unaligned(p as *const u16).to_le() as usize) * dy;
                    let qh_u32 = ptr::read_unaligned(p.add(2) as *const i32);
                    let q4 = _mm_loadu_si128(p.add(6) as *const __m128i);
                    let lo = _mm_and_si128(q4, m4);
                    let hi = _mm_and_si128(_mm_srli_epi16(q4, 4), m4);
                    let bx = _mm256_set_m128i(hi, lo);
                    let qh_v = _mm256_shuffle_epi8(_mm256_set1_epi32(qh_u32), shuf0);
                    let hb = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_v, bm), bm), bias16);
                    let qx = _mm256_sub_epi8(_mm256_or_si256(bx, hb), bias16);
                    let pr = mul_sum_i8_quads_avx2(qx, qy);
                    $acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(pr), $acc);
                }};
            }
            step_row!(w0, acc0);
            step_row!(w1, acc1);
            step_row!(w2, acc2);
            step_row!(w3, acc3);
        }
        out[0] = hsum256_ps(acc0);
        out[1] = hsum256_ps(acc1);
        out[2] = hsum256_ps(acc2);
        out[3] = hsum256_ps(acc3);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_iq3_s_q8_K_x4_avx2(n: usize, out: &mut [f32; 4], w_base: *const u8, row_bytes: usize, y_q: *const u8) {
        let nb = n / 256;
        let lut = f16_lut_ptr();
        let mask1 = _mm256_setr_epi8(
            0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
            2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3,
        );
        let mask2 = _mm256_setr_epi8(
            1,2,4,8,16,32,64,-128i8, 1,2,4,8,16,32,64,-128i8,
            1,2,4,8,16,32,64,-128i8, 1,2,4,8,16,32,64,-128i8,
        );
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let w0 = w_base;
        let w1 = w_base.add(row_bytes);
        let w2 = w_base.add(row_bytes * 2);
        let w3 = w_base.add(row_bytes * 3);

        for i in 0..nb {
            let boff = i * 110;
            let yoff = i * 292;
            let dy = ptr::read_unaligned(y_q.add(yoff) as *const f32);
            let q8_base = y_q.add(yoff + 4);
            let mut si = [_mm256_setzero_si256(); 4];
            let ws = [w0.add(boff), w1.add(boff), w2.add(boff), w3.add(boff)];
            for ib32 in (0..8).step_by(2) {
                let q8_a = _mm256_loadu_si256(q8_base.add(ib32 * 32) as *const __m256i);
                let q8_b = _mm256_loadu_si256(q8_base.add((ib32 + 1) * 32) as *const __m256i);
                for r in 0..4 {
                    let wp = ws[r];
                    let qs = wp.add(2 + ib32 * 8);
                    let qh0 = *wp.add(66 + ib32) as usize;
                    let qh1 = *wp.add(66 + ib32 + 1) as usize;
                    let signs_p = wp.add(74 + ib32 * 4) as *const i32;
                    let sc_b = *wp.add(106 + ib32 / 2);

                    let q2_a = _mm256_set_epi32(
                        IQ3S_GRID[*qs.add(7) as usize | ((qh0 << 1) & 256)] as i32,
                        IQ3S_GRID[*qs.add(6) as usize | ((qh0 << 2) & 256)] as i32,
                        IQ3S_GRID[*qs.add(5) as usize | ((qh0 << 3) & 256)] as i32,
                        IQ3S_GRID[*qs.add(4) as usize | ((qh0 << 4) & 256)] as i32,
                        IQ3S_GRID[*qs.add(3) as usize | ((qh0 << 5) & 256)] as i32,
                        IQ3S_GRID[*qs.add(2) as usize | ((qh0 << 6) & 256)] as i32,
                        IQ3S_GRID[*qs.add(1) as usize | ((qh0 << 7) & 256)] as i32,
                        IQ3S_GRID[*qs.add(0) as usize | ((qh0 << 8) & 256)] as i32,
                    );
                    let q2_b = _mm256_set_epi32(
                        IQ3S_GRID[*qs.add(15) as usize | ((qh1 << 1) & 256)] as i32,
                        IQ3S_GRID[*qs.add(14) as usize | ((qh1 << 2) & 256)] as i32,
                        IQ3S_GRID[*qs.add(13) as usize | ((qh1 << 3) & 256)] as i32,
                        IQ3S_GRID[*qs.add(12) as usize | ((qh1 << 4) & 256)] as i32,
                        IQ3S_GRID[*qs.add(11) as usize | ((qh1 << 5) & 256)] as i32,
                        IQ3S_GRID[*qs.add(10) as usize | ((qh1 << 6) & 256)] as i32,
                        IQ3S_GRID[*qs.add(9) as usize | ((qh1 << 7) & 256)] as i32,
                        IQ3S_GRID[*qs.add(8) as usize | ((qh1 << 8) & 256)] as i32,
                    );
                    let sa = _mm256_cmpeq_epi8(
                        _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(ptr::read_unaligned(signs_p)), mask1), mask2),
                        mask2,
                    );
                    let sb = _mm256_cmpeq_epi8(
                        _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(ptr::read_unaligned(signs_p.add(1))), mask1), mask2),
                        mask2,
                    );
                    let q8sa = _mm256_sub_epi8(_mm256_xor_si256(sa, q8_a), sa);
                    let q8sb = _mm256_sub_epi8(_mm256_xor_si256(sb, q8_b), sb);
                    let d_a = _mm256_maddubs_epi16(q2_a, q8sa);
                    let d_b = _mm256_maddubs_epi16(q2_b, q8sb);
                    let ls0 = (sc_b & 0xF) as i16;
                    let ls1 = (sc_b >> 4) as i16;
                    let p_a = _mm256_madd_epi16(d_a, _mm256_set1_epi16(2 * ls0 + 1));
                    let p_b = _mm256_madd_epi16(d_b, _mm256_set1_epi16(2 * ls1 + 1));
                    si[r] = _mm256_add_epi32(si[r], _mm256_add_epi32(p_a, p_b));
                }
            }
            for r in 0..4 {
                let d = *lut.add(ptr::read_unaligned(ws[r] as *const u16).to_le() as usize) * dy;
                let a = match r {
                    0 => &mut acc0,
                    1 => &mut acc1,
                    2 => &mut acc2,
                    _ => &mut acc3,
                };
                *a = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(si[r]), *a);
            }
        }
        out[0] = hsum256_ps(acc0);
        out[1] = hsum256_ps(acc1);
        out[2] = hsum256_ps(acc2);
        out[3] = hsum256_ps(acc3);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn iq3s_load_q2_sign(
        wp: *const u8,
        ib32: usize,
        grid: *const u32,
        sign8: *const u64,
        scales_ymm: *const [i16; 16],
    ) -> (__m256i, __m256i, __m256i) {
        let qs = wp.add(2 + ib32 * 8);
        let qh = *wp.add(66 + ib32) as usize;
        let p0 = _mm_castps_si128(_mm_load_ss(grid.add(*qs.add(0) as usize | ((qh << 8) & 256)) as *const f32));
        let p1 = _mm_castps_si128(_mm_load_ss(grid.add(*qs.add(1) as usize | ((qh << 7) & 256)) as *const f32));
        let p2 = _mm_castps_si128(_mm_load_ss(grid.add(*qs.add(2) as usize | ((qh << 6) & 256)) as *const f32));
        let p3 = _mm_castps_si128(_mm_load_ss(grid.add(*qs.add(3) as usize | ((qh << 5) & 256)) as *const f32));
        let lo = _mm_unpacklo_epi64(_mm_unpacklo_epi32(p0, p1), _mm_unpacklo_epi32(p2, p3));
        let p4 = _mm_castps_si128(_mm_load_ss(grid.add(*qs.add(4) as usize | ((qh << 4) & 256)) as *const f32));
        let p5 = _mm_castps_si128(_mm_load_ss(grid.add(*qs.add(5) as usize | ((qh << 3) & 256)) as *const f32));
        let p6 = _mm_castps_si128(_mm_load_ss(grid.add(*qs.add(6) as usize | ((qh << 2) & 256)) as *const f32));
        let p7 = _mm_castps_si128(_mm_load_ss(grid.add(*qs.add(7) as usize | ((qh << 1) & 256)) as *const f32));
        let hi = _mm_unpacklo_epi64(_mm_unpacklo_epi32(p4, p5), _mm_unpacklo_epi32(p6, p7));
        let q2 = _mm256_set_m128i(hi, lo);

        let sg = wp.add(74 + ib32 * 4);
        let s0 = _mm_loadl_epi64(sign8.add(*sg.add(0) as usize) as *const __m128i);
        let s1 = _mm_loadl_epi64(sign8.add(*sg.add(1) as usize) as *const __m128i);
        let s2 = _mm_loadl_epi64(sign8.add(*sg.add(2) as usize) as *const __m128i);
        let s3 = _mm_loadl_epi64(sign8.add(*sg.add(3) as usize) as *const __m128i);
        let s_sign = _mm256_set_m128i(_mm_unpacklo_epi64(s2, s3), _mm_unpacklo_epi64(s0, s1));

        let sc_b = *wp.add(106 + (ib32 >> 1));
        let ls = if (ib32 & 1) == 0 { sc_b & 0xF } else { sc_b >> 4 } as usize;
        let sc_v = _mm256_loadu_si256((*scales_ymm.add(ls)).as_ptr() as *const __m256i);
        (q2, s_sign, sc_v)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_iq3_s_q8_K_1row_c<const COLS: usize>(
        n: usize,
        w_row: *const u8,
        ys: &[*const u8; 5],
        out: &mut [f32; 5],
    ) {
        let nb = n / 256;
        let lut = f16_lut_ptr();
        let (sign8, scales_ymm) = iq3_luts();
        let grid = IQ3S_GRID.as_ptr();
        let mut acc = [_mm256_setzero_ps(); 5];
        for i in 0..nb {
            let wp = w_row.add(i * 110);
            if i + 1 < nb {
                _mm_prefetch(wp.add(110) as *const i8, _MM_HINT_T0);
                _mm_prefetch(wp.add(174) as *const i8, _MM_HINT_T0);
            }
            let dw = *lut.add(ptr::read_unaligned(wp as *const u16).to_le() as usize);
            let yoff = i * 292;
            let mut si = [_mm256_setzero_si256(); 5];
            for ib32 in 0..8 {
                let (q2, s_sign, sc_v) = iq3s_load_q2_sign(wp, ib32, grid, sign8, scales_ymm);
                let q8_off = yoff + 4 + ib32 * 32;
                for m in 0..COLS {
                    let q8 = _mm256_loadu_si256(ys[m].add(q8_off) as *const __m256i);
                    let prod = _mm256_maddubs_epi16(q2, _mm256_sign_epi8(q8, s_sign));
                    si[m] = _mm256_add_epi32(si[m], _mm256_madd_epi16(prod, sc_v));
                }
            }
            for m in 0..COLS {
                let dy = ptr::read_unaligned(ys[m].add(yoff) as *const f32);
                acc[m] = _mm256_fmadd_ps(_mm256_set1_ps(dw * dy), _mm256_cvtepi32_ps(si[m]), acc[m]);
            }
        }
        for m in 0..COLS { out[m] = hsum256_ps(acc[m]); }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_iq3_s_q8_K_2row_c1(n: usize, w_base: *const u8, row_bytes: usize, y_q: *const u8, out: &mut [f32; 2]) {
        let nb = n / 256;
        let lut = f16_lut_ptr();
        let (sign8, scales_ymm) = iq3_luts();
        let grid = IQ3S_GRID.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let (w0, w1) = (w_base, w_base.add(row_bytes));
        for i in 0..nb {
            let (boff, yoff) = (i * 110, i * 292);
            let dy = ptr::read_unaligned(y_q.add(yoff) as *const f32);
            let q8_base = y_q.add(yoff + 4);
            let (wp0, wp1) = (w0.add(boff), w1.add(boff));
            if i + 1 < nb {
                _mm_prefetch(wp0.add(110) as *const i8, _MM_HINT_T0);
                _mm_prefetch(wp1.add(110) as *const i8, _MM_HINT_T0);
            }
            let (mut si0, mut si1) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            for ib32 in 0..8 {
                let q8 = _mm256_loadu_si256(q8_base.add(ib32 * 32) as *const __m256i);
                let (q2_0, s0, sc0) = iq3s_load_q2_sign(wp0, ib32, grid, sign8, scales_ymm);
                si0 = _mm256_add_epi32(si0, _mm256_madd_epi16(_mm256_maddubs_epi16(q2_0, _mm256_sign_epi8(q8, s0)), sc0));
                let (q2_1, s1, sc1) = iq3s_load_q2_sign(wp1, ib32, grid, sign8, scales_ymm);
                si1 = _mm256_add_epi32(si1, _mm256_madd_epi16(_mm256_maddubs_epi16(q2_1, _mm256_sign_epi8(q8, s1)), sc1));
            }
            let d0 = *lut.add(ptr::read_unaligned(wp0 as *const u16).to_le() as usize) * dy;
            let d1 = *lut.add(ptr::read_unaligned(wp1 as *const u16).to_le() as usize) * dy;
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(si0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(si1), acc1);
        }
        out[0] = hsum256_ps(acc0);
        out[1] = hsum256_ps(acc1);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_iq4_nl_q8_0_1row_c<const COLS: usize>(
        n: usize,
        w_row: *const u8,
        ys: &[*const u8; 5],
        out: &mut [f32; 5],
    ) {
        let nb = n / 32;
        let lut = f16_lut_ptr();
        let kvals = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let m4 = _mm_set1_epi8(0x0F);
        let ones16 = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(); 5];
        for ib in 0..nb {
            let p = w_row.add(ib * 18);
            let dw = *lut.add(ptr::read_unaligned(p as *const u16).to_le() as usize);
            let q4 = _mm_loadu_si128(p.add(2) as *const __m128i);
            let lo = _mm_shuffle_epi8(kvals, _mm_and_si128(q4, m4));
            let hi = _mm_shuffle_epi8(kvals, _mm_and_si128(_mm_srli_epi16(q4, 4), m4));
            let qx = _mm256_set_m128i(hi, lo);
            let ax = _mm256_sign_epi8(qx, qx);
            let yoff = ib * 34;
            for m in 0..COLS {
                let yp = ys[m].add(yoff);
                let dy = *lut.add(ptr::read_unaligned(yp as *const u16).to_le() as usize);
                let qy = _mm256_loadu_si256(yp.add(2) as *const __m256i);
                let pr = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(qy, qx)), ones16);
                acc[m] = _mm256_fmadd_ps(_mm256_set1_ps(dw * dy), _mm256_cvtepi32_ps(pr), acc[m]);
            }
        }
        for m in 0..COLS { out[m] = hsum256_ps(acc[m]); }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_q5_0_q8_0_1row_c<const COLS: usize>(
        n: usize,
        w_row: *const u8,
        ys: &[*const u8; 5],
        out: &mut [f32; 5],
    ) {
        let nb = n / 32;
        let lut = f16_lut_ptr();
        let m4 = _mm_set1_epi8(0x0F);
        let bias16 = _mm256_set1_epi8(16);
        let ones16 = _mm256_set1_epi16(1);
        let bit_mask = _mm_setr_epi8(
            0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, -128i8,
            0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, -128i8,
        );
        let bm = _mm256_set_m128i(bit_mask, bit_mask);
        let shuf0 = _mm256_setr_epi8(
            0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
            2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3,
        );
        let mut acc = [_mm256_setzero_ps(); 5];
        for ib in 0..nb {
            let p = w_row.add(ib * 22);
            let dw = *lut.add(ptr::read_unaligned(p as *const u16).to_le() as usize);
            let qh_u32 = ptr::read_unaligned(p.add(2) as *const i32);
            let q4 = _mm_loadu_si128(p.add(6) as *const __m128i);
            let bx = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q4, 4), m4), _mm_and_si128(q4, m4));
            let qh_v = _mm256_shuffle_epi8(_mm256_set1_epi32(qh_u32), shuf0);
            let hb = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_v, bm), bm), bias16);
            let qx = _mm256_sub_epi8(_mm256_or_si256(bx, hb), bias16);
            let ax = _mm256_sign_epi8(qx, qx);
            let yoff = ib * 34;
            for m in 0..COLS {
                let yp = ys[m].add(yoff);
                let dy = *lut.add(ptr::read_unaligned(yp as *const u16).to_le() as usize);
                let qy = _mm256_loadu_si256(yp.add(2) as *const __m256i);
                let pr = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(qy, qx)), ones16);
                acc[m] = _mm256_fmadd_ps(_mm256_set1_ps(dw * dy), _mm256_cvtepi32_ps(pr), acc[m]);
            }
        }
        for m in 0..COLS { out[m] = hsum256_ps(acc[m]); }
    }

    #[inline(always)]
    pub fn gemv_1row_cols_cpu(
        ty: GgmlType,
        n_in: usize,
        w_row: &[u8],
        ys: &[*const u8],
        qrb: usize,
        out: &mut [f32],
        use_avx2: bool,
    ) {
        let mut off = 0usize;
        while off < ys.len() {
            let take = (ys.len() - off).min(5);
            #[cfg(target_arch = "x86_64")]
            if use_avx2 && matches!(ty, GgmlType::IQ3_S | GgmlType::IQ4_NL | GgmlType::Q5_0) {
                let mut yp = [ptr::null::<u8>(); 5];
                for m in 0..take { yp[m] = ys[off + m]; }
                let mut o5 = [0.0f32; 5];
                unsafe {
                    match (ty, take) {
                        (GgmlType::IQ3_S, 1) => dot_iq3_s_q8_K_1row_c::<1>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::IQ3_S, 2) => dot_iq3_s_q8_K_1row_c::<2>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::IQ3_S, 3) => dot_iq3_s_q8_K_1row_c::<3>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::IQ3_S, 4) => dot_iq3_s_q8_K_1row_c::<4>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::IQ3_S, _) => dot_iq3_s_q8_K_1row_c::<5>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::IQ4_NL, 1) => dot_iq4_nl_q8_0_1row_c::<1>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::IQ4_NL, 2) => dot_iq4_nl_q8_0_1row_c::<2>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::IQ4_NL, 3) => dot_iq4_nl_q8_0_1row_c::<3>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::IQ4_NL, 4) => dot_iq4_nl_q8_0_1row_c::<4>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::IQ4_NL, _) => dot_iq4_nl_q8_0_1row_c::<5>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::Q5_0, 1) => dot_q5_0_q8_0_1row_c::<1>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::Q5_0, 2) => dot_q5_0_q8_0_1row_c::<2>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::Q5_0, 3) => dot_q5_0_q8_0_1row_c::<3>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::Q5_0, 4) => dot_q5_0_q8_0_1row_c::<4>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::Q5_0, _) => dot_q5_0_q8_0_1row_c::<5>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        _ => unreachable!(),
                    }
                }
                for m in 0..take { out[off + m] = o5[m]; }
                off += take;
                continue;
            }
            for m in 0..take {
                let ysl = unsafe { std::slice::from_raw_parts(ys[off + m], qrb) };
                out[off + m] = dot_scalar(ty, n_in, w_row, ysl);
            }
            off += take;
        }
    }

    #[inline(always)]
    pub fn gemv_2rows_col1_cpu(ty: GgmlType, n_in: usize, w2: &[u8], rb: usize, y_q: &[u8], out2: &mut [f32; 2], use_avx2: bool) {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 && ty == GgmlType::IQ3_S {
            unsafe { dot_iq3_s_q8_K_2row_c1(n_in, w2.as_ptr(), rb, y_q.as_ptr(), out2); }
            return;
        }
        let _ = use_avx2;
        out2[0] = dot_scalar(ty, n_in, &w2[..rb], y_q);
        out2[1] = dot_scalar(ty, n_in, &w2[rb..2 * rb], y_q);
    }

    #[inline(always)]
    pub fn gemv_4rows_cpu(ty: GgmlType, n_in: usize, w4: &[u8], rb: usize, y_q: &[u8], out4: &mut [f32; 4], use_avx2: bool) {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe {
                match ty {
                    GgmlType::IQ3_S => { dot_iq3_s_q8_K_x4_avx2(n_in, out4, w4.as_ptr(), rb, y_q.as_ptr()); return; }
                    GgmlType::IQ4_NL => { dot_iq4_nl_q8_0_x4_avx2(n_in, out4, w4.as_ptr(), rb, y_q.as_ptr()); return; }
                    GgmlType::Q5_0 => { dot_q5_0_q8_0_x4_avx2(n_in, out4, w4.as_ptr(), rb, y_q.as_ptr()); return; }
                    _ => {}
                }
            }
        }
        let _ = use_avx2;
        for k in 0..4 {
            out4[k] = dot_scalar(ty, n_in, &w4[k * rb..(k + 1) * rb], y_q);
        }
    }

    pub fn gemv_rows_cpu(ty: GgmlType, n_in: usize, n_out: usize, w: &[u8], y_q: &[u8], out: &mut [f32]) {
        let rb = ty.row_bytes(n_in);
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        let mut r = 0usize;
        if use_avx2 {
            while r + 4 <= n_out {
                let mut o4 = [0.0f32; 4];
                unsafe {
                    match ty {
                        GgmlType::IQ3_S => {
                            dot_iq3_s_q8_K_x4_avx2(n_in, &mut o4, w[r * rb..].as_ptr(), rb, y_q.as_ptr());
                            out[r..r + 4].copy_from_slice(&o4);
                            r += 4;
                            continue;
                        }
                        GgmlType::IQ4_NL => {
                            dot_iq4_nl_q8_0_x4_avx2(n_in, &mut o4, w[r * rb..].as_ptr(), rb, y_q.as_ptr());
                            out[r..r + 4].copy_from_slice(&o4);
                            r += 4;
                            continue;
                        }
                        GgmlType::Q5_0 => {
                            dot_q5_0_q8_0_x4_avx2(n_in, &mut o4, w[r * rb..].as_ptr(), rb, y_q.as_ptr());
                            out[r..r + 4].copy_from_slice(&o4);
                            r += 4;
                            continue;
                        }
                        _ => {}
                    }
                }
                break;
            }
        }
        while r < n_out {
            out[r] = dot_scalar(ty, n_in, &w[r * rb..r * rb + rb], y_q);
            r += 1;
        }
    }

    pub fn gemv_slice_cpu(ty: GgmlType, n_in: usize, r0: usize, r1: usize, w: &[u8], y_q: &[u8], out: &mut [f32]) {
        let rb = ty.row_bytes(n_in);
        gemv_rows_cpu(ty, n_in, r1 - r0, &w[r0 * rb..r1 * rb], y_q, &mut out[r0..r1]);
    }

    // ---- Lock-free Thread Pool + Inkling 2 CPU MoE Workers ----
    pub struct WorkerPool {
        threads: Vec<std::thread::JoinHandle<()>>,
        shared: Arc<PoolShared>,
    }

    struct PoolShared {
        n_threads: usize,
        seq: AtomicU64,
        stop: AtomicBool,
        done: AtomicUsize,
        sleepers: AtomicUsize,
        task_ptr: std::sync::atomic::AtomicPtr<()>,
        task_fn: AtomicUsize,
        bg_finished: AtomicUsize,
        bg_mark: AtomicU64,
        bg_done_gen: AtomicU64,
        cv: Condvar,
        mu: Mutex<()>,
    }

    impl WorkerPool {
        pub fn new(n_threads: usize) -> Self {
            let nt = n_threads.max(1);
            let shared = Arc::new(PoolShared {
                n_threads: nt,
                seq: AtomicU64::new(0),
                stop: AtomicBool::new(false),
                done: AtomicUsize::new(0),
                sleepers: AtomicUsize::new(0),
                task_ptr: std::sync::atomic::AtomicPtr::new(ptr::null_mut()),
                task_fn: AtomicUsize::new(0),
                bg_finished: AtomicUsize::new(0),
                bg_mark: AtomicU64::new(0),
                bg_done_gen: AtomicU64::new(0),
                cv: Condvar::new(),
                mu: Mutex::new(()),
            });
            let mut threads = Vec::with_capacity(nt.saturating_sub(1));
            for tid in 1..nt {
                let s = Arc::clone(&shared);
                threads.push(std::thread::spawn(move || {
                    let mut last_seq = 0u64;
                    while !s.stop.load(AtomicOrd::Acquire) {
                        let mut cur = s.seq.load(AtomicOrd::Acquire);
                        if cur == last_seq {
                            for _ in 0..250_000 {
                                std::hint::spin_loop();
                                cur = s.seq.load(AtomicOrd::Acquire);
                                if cur != last_seq || s.stop.load(AtomicOrd::Acquire) {
                                    break;
                                }
                            }
                        }
                        if cur == last_seq {
                            let g = s.mu.lock().unwrap();
                            s.sleepers.fetch_add(1, AtomicOrd::Release);
                            drop(s.cv.wait_while(g, |_| {
                                s.seq.load(AtomicOrd::Acquire) == last_seq && !s.stop.load(AtomicOrd::Acquire)
                            }));
                            s.sleepers.fetch_sub(1, AtomicOrd::Release);
                            continue;
                        }
                        last_seq = cur;
                        let fp = s.task_ptr.load(AtomicOrd::Acquire) as *const ();
                        let faddr = s.task_fn.load(AtomicOrd::Acquire);
                        // A bg task is marked by its own seq generation: it runs on the workers only,
                        // so worker tid 1..n_threads-1 maps to logical 0..n_threads-2 with nt-1 shards.
                        let bg = cur == s.bg_mark.load(AtomicOrd::Acquire);
                        if faddr != 0 {
                            let call: unsafe fn(*const (), usize, usize) = unsafe { std::mem::transmute(faddr) };
                            if bg {
                                unsafe { call(fp, tid - 1, s.n_threads - 1) };
                            } else {
                                unsafe { call(fp, tid, s.n_threads) };
                            }
                        }
                        s.done.fetch_add(1, AtomicOrd::Release);
                        if bg && s.bg_finished.fetch_add(1, AtomicOrd::AcqRel) + 1 >= s.n_threads - 1 {
                            s.bg_done_gen.store(cur, AtomicOrd::Release);
                        }
                    }
                }));
            }
            Self { threads, shared }
        }

        pub fn n_threads(&self) -> usize {
            self.shared.n_threads
        }

        pub fn run<F>(&self, f: F)
        where
            F: Fn(usize, usize) + Send + Sync,
        {
            if self.shared.n_threads <= 1 {
                f(0, 1);
                return;
            }
            unsafe fn call_f<F: Fn(usize, usize) + Send + Sync>(p: *const (), tid: usize, nt: usize) {
                unsafe { (&*(p as *const F))(tid, nt) };
            }
            let fn_ptr: unsafe fn(*const (), usize, usize) = call_f::<F>;
            self.shared.task_fn.store(fn_ptr as usize, AtomicOrd::Release);
            self.shared.task_ptr.store(&f as *const F as *mut (), AtomicOrd::Release);
            self.shared.done.store(0, AtomicOrd::Release);
            self.shared.seq.fetch_add(1, AtomicOrd::Release);
            if self.shared.sleepers.load(AtomicOrd::Acquire) > 0 {
                let _g = self.shared.mu.lock().unwrap();
                self.shared.cv.notify_all();
            }
            f(0, self.shared.n_threads);
            while self.shared.done.load(AtomicOrd::Acquire) < self.shared.n_threads - 1 {
                std::hint::spin_loop();
            }
            self.shared.task_fn.store(0, AtomicOrd::Release);
            self.shared.task_ptr.store(ptr::null_mut(), AtomicOrd::Release);
        }

        /// Dispatch `f` to the worker threads ONLY (never the calling thread) and return at once
        /// with a token; poll `bg_done(tok)` for completion. `run` is untouched: its dispatch seq
        /// never matches `bg_mark`, so workers keep tid 0..n_threads-1 there.
        /// The caller must keep `f` (and everything it borrows) alive until `bg_done(tok)` is true,
        /// and must not call `run` or `run_bg` again on this pool before that.
        pub fn run_bg<F>(&self, f: &F) -> u64
        where
            F: Fn(usize, usize) + Send + Sync,
        {
            if self.shared.n_threads <= 1 {
                f(0, 1);
                return self.shared.bg_done_gen.load(AtomicOrd::Acquire);
            }
            unsafe fn call_f<F: Fn(usize, usize) + Send + Sync>(p: *const (), tid: usize, nt: usize) {
                unsafe { (&*(p as *const F))(tid, nt) };
            }
            let fn_ptr: unsafe fn(*const (), usize, usize) = call_f::<F>;
            let seq = self.shared.seq.load(AtomicOrd::Acquire) + 1;
            self.shared.bg_finished.store(0, AtomicOrd::Release);
            self.shared.bg_mark.store(seq, AtomicOrd::Release);
            self.shared.task_fn.store(fn_ptr as usize, AtomicOrd::Release);
            self.shared.task_ptr.store(f as *const F as *mut (), AtomicOrd::Release);
            self.shared.seq.store(seq, AtomicOrd::Release);
            if self.shared.sleepers.load(AtomicOrd::Acquire) > 0 {
                let _g = self.shared.mu.lock().unwrap();
                self.shared.cv.notify_all();
            }
            seq
        }

        /// True once every worker finished the bg task that returned `seq`.
        #[inline]
        pub fn bg_done(&self, seq: u64) -> bool {
            self.shared.bg_done_gen.load(AtomicOrd::Acquire) >= seq
        }
    }

    impl Drop for WorkerPool {
        fn drop(&mut self) {
            self.shared.stop.store(true, AtomicOrd::Release);
            {
                let _g = self.shared.mu.lock().unwrap();
                self.shared.cv.notify_all();
            }
            while let Some(h) = self.threads.pop() {
                let _ = h.join();
            }
        }
    }

    #[inline(always)]
    pub fn situ(g: f32, u: f32, beta: f32, lb: f32) -> f32 {
        let sig = 1.0 / (1.0 + (-g).exp());
        let g_act = beta * (g / beta).tanh() * sig;
        let u_act = lb * (u / lb).tanh();
        g_act * u_act
    }
}

// =====================================================================================================================
// SECTION 5: GGUF v2/v3, DF2P v1, ZHAR Parsers
// =====================================================================================================================
mod gguf {
    use super::*;
    use crate::quant::GgmlType;

    #[derive(Clone, Debug)]
    pub enum MetaVal {
        U8(u8),
        I8(i8),
        U16(u16),
        I16(i16),
        U32(u32),
        I32(i32),
        F32(f32),
        Bool(bool),
        Str(String),
        Arr(Vec<MetaVal>),
        U64(u64),
        I64(i64),
        F64(f64),
    }

    impl MetaVal {
        pub fn as_str(&self) -> Option<&str> {
            match self {
                MetaVal::Str(s) => Some(s.as_str()),
                _ => None,
            }
        }
        pub fn as_i64(&self) -> Option<i64> {
            match self {
                MetaVal::U8(v) => Some(*v as i64),
                MetaVal::I8(v) => Some(*v as i64),
                MetaVal::U16(v) => Some(*v as i64),
                MetaVal::I16(v) => Some(*v as i64),
                MetaVal::U32(v) => Some(*v as i64),
                MetaVal::I32(v) => Some(*v as i64),
                MetaVal::U64(v) => Some(*v as i64),
                MetaVal::I64(v) => Some(*v),
                MetaVal::Bool(b) => Some(if *b { 1 } else { 0 }),
                _ => None,
            }
        }
        pub fn as_f64(&self) -> Option<f64> {
            match self {
                MetaVal::F32(v) => Some(*v as f64),
                MetaVal::F64(v) => Some(*v),
                other => other.as_i64().map(|x| x as f64),
            }
        }
        pub fn as_bool(&self) -> Option<bool> {
            match self {
                MetaVal::Bool(b) => Some(*b),
                _ => None,
            }
        }
        pub fn as_arr(&self) -> Option<&[MetaVal]> {
            match self {
                MetaVal::Arr(a) => Some(a.as_slice()),
                _ => None,
            }
        }
    }

    #[derive(Clone, Debug)]
    pub struct TensorInfo {
        pub name: String,
        pub dims: Vec<usize>,
        pub ty: GgmlType,
        pub offset: usize,
        pub nbytes: usize,
    }

    pub struct GgufFile {
        pub mmap: win::MmapFile,
        pub version: u32,
        pub alignment: usize,
        pub data_start: usize,
        pub meta: HashMap<String, MetaVal>,
        pub tensors: Vec<TensorInfo>,
        pub by_name: HashMap<String, usize>,
    }

    struct Cursor<'a> {
        b: &'a [u8],
        p: usize,
    }
    impl<'a> Cursor<'a> {
        fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
            if self.p + n > self.b.len() {
                return Err("GGUF unexpected EOF".to_string());
            }
            let s = &self.b[self.p..self.p + n];
            self.p += n;
            Ok(s)
        }
        fn u8(&mut self) -> Result<u8, String> {
            Ok(self.take(1)?[0])
        }
        fn i8(&mut self) -> Result<i8, String> {
            Ok(self.u8()? as i8)
        }
        fn u16(&mut self) -> Result<u16, String> {
            let s = self.take(2)?;
            Ok(u16::from_le_bytes([s[0], s[1]]))
        }
        fn i16(&mut self) -> Result<i16, String> {
            Ok(self.u16()? as i16)
        }
        fn u32(&mut self) -> Result<u32, String> {
            let s = self.take(4)?;
            Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        }
        fn i32(&mut self) -> Result<i32, String> {
            Ok(self.u32()? as i32)
        }
        fn u64(&mut self) -> Result<u64, String> {
            let s = self.take(8)?;
            Ok(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
        }
        fn i64(&mut self) -> Result<i64, String> {
            Ok(self.u64()? as i64)
        }
        fn f32(&mut self) -> Result<f32, String> {
            Ok(f32::from_bits(self.u32()?))
        }
        fn f64(&mut self) -> Result<f64, String> {
            Ok(f64::from_bits(self.u64()?))
        }
        fn str(&mut self) -> Result<String, String> {
            let len = self.u64()? as usize;
            let bytes = self.take(len)?;
            Ok(String::from_utf8_lossy(bytes).into_owned())
        }
        fn meta_val(&mut self, vtype: u32) -> Result<MetaVal, String> {
            match vtype {
                0 => Ok(MetaVal::U8(self.u8()?)),
                1 => Ok(MetaVal::I8(self.i8()?)),
                2 => Ok(MetaVal::U16(self.u16()?)),
                3 => Ok(MetaVal::I16(self.i16()?)),
                4 => Ok(MetaVal::U32(self.u32()?)),
                5 => Ok(MetaVal::I32(self.i32()?)),
                6 => Ok(MetaVal::F32(self.f32()?)),
                7 => Ok(MetaVal::Bool(self.u8()? != 0)),
                8 => Ok(MetaVal::Str(self.str()?)),
                9 => {
                    let etype = self.u32()?;
                    let count = self.u64()? as usize;
                    let mut out = Vec::with_capacity(count.min(4096));
                    for _ in 0..count {
                        out.push(self.meta_val(etype)?);
                    }
                    Ok(MetaVal::Arr(out))
                }
                10 => Ok(MetaVal::U64(self.u64()?)),
                11 => Ok(MetaVal::I64(self.i64()?)),
                12 => Ok(MetaVal::F64(self.f64()?)),
                _ => Err(format!("Unknown GGUF value type {}", vtype)),
            }
        }
    }

    impl GgufFile {
        pub fn open(path: &Path) -> Result<Self, String> {
            let mmap = win::MmapFile::open(path)?;
            let b = mmap.as_bytes();
            let mut c = Cursor { b, p: 0 };
            let magic = c.u32()?;
            if magic != 0x4655_4747 {
                return Err(format!("Bad GGUF magic 0x{:08x}", magic));
            }
            let version = c.u32()?;
            if version != 2 && version != 3 {
                return Err(format!("Unsupported GGUF version {}", version));
            }
            let n_tensors = c.u64()? as usize;
            let n_kv = c.u64()? as usize;
            let mut meta = HashMap::with_capacity(n_kv);
            for _ in 0..n_kv {
                let k = c.str()?;
                let ty = c.u32()?;
                let v = c.meta_val(ty)?;
                meta.insert(k, v);
            }
            let alignment = meta
                .get("general.alignment")
                .and_then(|v| v.as_i64())
                .unwrap_or(32)
                .max(1) as usize;
            let mut tensors = Vec::with_capacity(n_tensors);
            let mut by_name = HashMap::with_capacity(n_tensors);
            for idx in 0..n_tensors {
                let name = c.str()?;
                let ndim = c.u32()? as usize;
                let mut dims = Vec::with_capacity(ndim);
                for _ in 0..ndim {
                    dims.push(c.u64()? as usize);
                }
                let ty = GgmlType::from_i32(c.i32()?)?;
                let offset = c.u64()? as usize;
                let n_rows: usize = dims.iter().skip(1).product();
                let nbytes = ty.row_bytes(dims[0]) * n_rows.max(1);
                by_name.insert(name.clone(), idx);
                tensors.push(TensorInfo { name, dims, ty, offset, nbytes });
            }
            let data_start = (c.p + alignment - 1) / alignment * alignment;
            Ok(Self { mmap, version, alignment, data_start, meta, tensors, by_name })
        }

        pub fn tensor_bytes(&self, name: &str) -> Option<(&TensorInfo, &[u8])> {
            let &idx = self.by_name.get(name)?;
            let t = &self.tensors[idx];
            let start = self.data_start + t.offset;
            Some((t, &self.mmap.as_bytes()[start..start + t.nbytes]))
        }

        pub fn tensor_f32(&self, name: &str) -> Result<Vec<f32>, String> {
            let (t, bytes) = self.tensor_bytes(name).ok_or_else(|| format!("Missing tensor {}", name))?;
            let nel: usize = t.dims.iter().product();
            let mut out = vec![0.0f32; nel];
            let row_b = t.ty.row_bytes(t.dims[0]);
            let nrows = nel / t.dims[0];
            for r in 0..nrows {
                quant::dequant_row(
                    t.ty,
                    &bytes[r * row_b..(r + 1) * row_b],
                    &mut out[r * t.dims[0]..(r + 1) * t.dims[0]],
                );
            }
            Ok(out)
        }
    }

    pub struct ZhaRefsFile {
        pub chunk_size: usize,
        pub refs_per_head: usize,
        pub slots: Vec<(i32, i32)>,
        pub refs: Vec<Vec<f32>>, // per slot: n_kv * R * hd
    }

    impl ZhaRefsFile {
        pub fn load(path: &Path, n_kv: usize, head_dim: usize) -> Result<Self, String> {
            let data = fs::read(path).map_err(|e| format!("ZHAR open {}: {}", path.display(), e))?;
            if data.len() < 16 {
                return Err("ZHAR file too short".to_string());
            }
            let magic = i32::from_le_bytes([data[0], data[1], data[2], data[3]]);
            if magic != 0x5A48_4152 {
                return Err(format!("Bad ZHAR magic 0x{:08x}", magic));
            }
            let c = i32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
            let r = i32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize;
            let nslots = i32::from_le_bytes([data[12], data[13], data[14], data[15]]) as usize;
            let mut off = 16usize;
            let per_slot_f = n_kv * r * head_dim;
            let mut slots = Vec::with_capacity(nslots);
            let mut refs = Vec::with_capacity(nslots);
            for _ in 0..nslots {
                if off + 8 + per_slot_f * 4 > data.len() {
                    return Err("ZHAR truncated".to_string());
                }
                let layer = i32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
                let pass = i32::from_le_bytes([data[off + 4], data[off + 5], data[off + 6], data[off + 7]]);
                off += 8;
                slots.push((layer, pass));
                let mut v = vec![0.0f32; per_slot_f];
                for x in v.iter_mut() {
                    *x = f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
                    off += 4;
                }
                refs.push(v);
            }
            Ok(Self { chunk_size: c, refs_per_head: r, slots, refs })
        }
    }

    pub struct Df2Tensor {
        pub name: String,
        pub dtype: String,
        pub rows: usize,
        pub cols: usize,
        pub offset: usize,
        pub bytes: usize,
    }

    pub struct Df2Pack {
        pub mmap: win::MmapFile,
        pub cfg: HashMap<String, String>,
        pub tensors: HashMap<String, Df2Tensor>,
        pub blob_start: usize,
    }

    impl Df2Pack {
        pub fn open(path: &Path) -> Result<Self, String> {
            let mmap = win::MmapFile::open(path)?;
            let b = mmap.as_bytes();
            if b.len() < 12 || &b[0..4] != b"DF2P" {
                return Err("Bad DF2P magic".to_string());
            }
            let ver = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
            if ver != 1 {
                return Err(format!("Unsupported DF2P version {}", ver));
            }
            let idx_len = u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize;
            if 12 + idx_len > b.len() {
                return Err("DF2P header past EOF".to_string());
            }
            let idx_str = std::str::from_utf8(&b[12..12 + idx_len]).map_err(|e| e.to_string())?;
            let mut cfg = HashMap::new();
            let mut tensors = HashMap::new();
            for raw_line in idx_str.lines() {
                let line = raw_line.trim();
                if line.is_empty() || line == "end" {
                    continue;
                }
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts[0] == "cfg" && parts.len() >= 3 {
                    cfg.insert(parts[1].to_string(), parts[2..].join(" "));
                } else if parts[0] == "t" && parts.len() >= 7 {
                    let name = parts[1].to_string();
                    let dtype = parts[2].to_string();
                    let rows: usize = parts[3].parse().map_err(|_| line.to_string())?;
                    let cols: usize = parts[4].parse().map_err(|_| line.to_string())?;
                    let offset: usize = parts[5].parse().map_err(|_| line.to_string())?;
                    let bytes: usize = parts[6].parse().map_err(|_| line.to_string())?;
                    tensors.insert(name.clone(), Df2Tensor { name, dtype, rows, cols, offset, bytes });
                }
            }
            let blob_start = 12 + idx_len;
            Ok(Self { mmap, cfg, tensors, blob_start })
        }

        pub fn cfg_usize(&self, k: &str, default: usize) -> usize {
            self.cfg.get(k).and_then(|v| v.parse().ok()).unwrap_or(default)
        }

        pub fn cfg_f32(&self, k: &str, default: f32) -> f32 {
            self.cfg.get(k).and_then(|v| v.parse().ok()).unwrap_or(default)
        }

        pub fn tensor_slice(&self, name: &str) -> Result<(&Df2Tensor, &[u8]), String> {
            let t = self.tensors.get(name).ok_or_else(|| format!("DF2P missing {}", name))?;
            let s = self.blob_start + t.offset;
            Ok((t, &self.mmap.as_bytes()[s..s + t.bytes]))
        }
    }
}

// =====================================================================================================================
// SECTION 6: Inkling 2 Tokenizer (GPT-2 Byte-Level BPE, GPT4O Unicode DFA, Ignore-Merges) & Chat Template/Parser
// =====================================================================================================================
mod tok {
    use super::*;
    use crate::gguf::GgufFile;

    // Exact Python `regex` GPT4O_PATTERN Unicode class lookup:
    // bit0(1)=L, bit1(2)=N, bit2(4)=M, bit3(8)=Lu|Lt|Lm|Lo|M, bit4(16)=Ll|Lm|Lo|M, bit5(32)=\s
    const F_L: u8 = 1;
    const F_N: u8 = 2;
    const F_M: u8 = 4;
    const F_U: u8 = 8;
    const F_LO: u8 = 16;
    const F_S: u8 = 32;

    static ASCII_LUT: [u8; 128] = [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 32, 32, 32, 32, 32, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0,
        0, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9,
        9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 0, 0, 0, 0, 0,
        0, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
        17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 0, 0, 0, 0, 0,
    ];

    // Packed (start | (end << 21) | (flags << 42)) generated directly from Python `unicodedata` + `regex`
    #[rustfmt::skip]
    static UCD_PACKED: [u64; 2288] = [
        0x800010a00085,0x8000140000a0,0x6400154000aa,0x800166000b2,0x440016a000b5,0x800172000b9,0x6400174000ba,0x80017c000bc,0x24001ac000c0,0x24001bc000d8,
        0x44001ec000df,0x44001fe000f8,0x240020000100,0x440020200101,0x240020400102,0x440020600103,0x240020800104,0x440020a00105,0x240020c00106,0x440020e00107,
        0x240021000108,0x440021200109,0x24002140010a,0x44002160010b,0x24002180010c,0x440021a0010d,0x240021c0010e,0x440021e0010f,0x240022000110,0x440022200111,
        0x240022400112,0x440022600113,0x240022800114,0x440022a00115,0x240022c00116,0x440022e00117,0x240023000118,0x440023200119,0x24002340011a,0x44002360011b,
        0x24002380011c,0x440023a0011d,0x240023c0011e,0x440023e0011f,0x240024000120,0x440024200121,0x240024400122,0x440024600123,0x240024800124,0x440024a00125,
        0x240024c00126,0x440024e00127,0x240025000128,0x440025200129,0x24002540012a,0x44002560012b,0x24002580012c,0x440025a0012d,0x240025c0012e,0x440025e0012f,
        0x240026000130,0x440026200131,0x240026400132,0x440026600133,0x240026800134,0x440026a00135,0x240026c00136,0x440027000137,0x240027200139,0x44002740013a,
        0x24002760013b,0x44002780013c,0x240027a0013d,0x440027c0013e,0x240027e0013f,0x440028000140,0x240028200141,0x440028400142,0x240028600143,0x440028800144,
        0x240028a00145,0x440028c00146,0x240028e00147,0x440029200148,0x24002940014a,0x44002960014b,0x24002980014c,0x440029a0014d,0x240029c0014e,0x440029e0014f,
        0x24002a000150,0x44002a200151,0x24002a400152,0x44002a600153,0x24002a800154,0x44002aa00155,0x24002ac00156,0x44002ae00157,0x24002b000158,0x44002b200159,
        0x24002b40015a,0x44002b60015b,0x24002b80015c,0x44002ba0015d,0x24002bc0015e,0x44002be0015f,0x24002c000160,0x44002c200161,0x24002c400162,0x44002c600163,
        0x24002c800164,0x44002ca00165,0x24002cc00166,0x44002ce00167,0x24002d000168,0x44002d200169,0x24002d40016a,0x44002d60016b,0x24002d80016c,0x44002da0016d,
        0x24002dc0016e,0x44002de0016f,0x24002e000170,0x44002e200171,0x24002e400172,0x44002e600173,0x24002e800174,0x44002ea00175,0x24002ec00176,0x44002ee00177,
        0x24002f200178,0x44002f40017a,0x24002f60017b,0x44002f80017c,0x24002fa0017d,0x44003000017e,0x240030400181,0x440030600183,0x240030800184,0x440030a00185,
        0x240030e00186,0x440031000188,0x240031600189,0x440031a0018c,0x24003220018e,0x440032400192,0x240032800193,0x440032a00195,0x240033000196,0x440033600199,
        0x240033a0019c,0x440033c0019e,0x24003400019f,0x4400342001a1,0x2400344001a2,0x4400346001a3,0x2400348001a4,0x440034a001a5,0x240034e001a6,0x4400350001a8,
        0x2400352001a9,0x4400356001aa,0x2400358001ac,0x440035a001ad,0x240035e001ae,0x4400360001b0,0x2400366001b1,0x4400368001b4,0x240036a001b5,0x440036c001b6,
        0x2400370001b7,0x4400374001b9,0x6400376001bb,0x2400378001bc,0x440037e001bd,0x6400386001c0,0x240038a001c4,0x440038c001c6,0x2400390001c7,0x4400392001c9,
        0x2400396001ca,0x4400398001cc,0x240039a001cd,0x440039c001ce,0x240039e001cf,0x44003a0001d0,0x24003a2001d1,0x44003a4001d2,0x24003a6001d3,0x44003a8001d4,
        0x24003aa001d5,0x44003ac001d6,0x24003ae001d7,0x44003b0001d8,0x24003b2001d9,0x44003b4001da,0x24003b6001db,0x44003ba001dc,0x24003bc001de,0x44003be001df,
        0x24003c0001e0,0x44003c2001e1,0x24003c4001e2,0x44003c6001e3,0x24003c8001e4,0x44003ca001e5,0x24003cc001e6,0x44003ce001e7,0x24003d0001e8,0x44003d2001e9,
        0x24003d4001ea,0x44003d6001eb,0x24003d8001ec,0x44003da001ed,0x24003dc001ee,0x44003e0001ef,0x24003e4001f1,0x44003e6001f3,0x24003e8001f4,0x44003ea001f5,
        0x24003f0001f6,0x44003f2001f9,0x24003f4001fa,0x44003f6001fb,0x24003f8001fc,0x44003fa001fd,0x24003fc001fe,0x44003fe001ff,0x240040000200,0x440040200201,
        0x240040400202,0x440040600203,0x240040800204,0x440040a00205,0x240040c00206,0x440040e00207,0x240041000208,0x440041200209,0x24004140020a,0x44004160020b,
        0x24004180020c,0x440041a0020d,0x240041c0020e,0x440041e0020f,0x240042000210,0x440042200211,0x240042400212,0x440042600213,0x240042800214,0x440042a00215,
        0x240042c00216,0x440042e00217,0x240043000218,0x440043200219,0x24004340021a,0x44004360021b,0x24004380021c,0x440043a0021d,0x240043c0021e,0x440043e0021f,
        0x240044000220,0x440044200221,0x240044400222,0x440044600223,0x240044800224,0x440044a00225,0x240044c00226,0x440044e00227,0x240045000228,0x440045200229,
        0x24004540022a,0x44004560022b,0x24004580022c,0x440045a0022d,0x240045c0022e,0x440045e0022f,0x240046000230,0x440046200231,0x240046400232,0x440047200233,
        0x24004760023a,0x44004780023c,0x240047c0023d,0x44004800023f,0x240048200241,0x440048400242,0x240048c00243,0x440048e00247,0x240049000248,0x440049200249,
        0x24004940024a,0x44004960024b,0x24004980024c,0x440049a0024d,0x240049c0024e,0x44005260024f,0x640052800294,0x440055e00295,0x6400582002b0,0x64005a2002c6,
        0x64005c8002e0,0x64005d8002ec,0x64005dc002ee,0x70006de00300,0x24006e000370,0x44006e200371,0x24006e400372,0x44006e600373,0x64006e800374,0x24006ec00376,
        0x44006ee00377,0x64006f40037a,0x44006fa0037b,0x24006fe0037f,0x240070c00386,0x240071400388,0x24007180038c,0x240071e0038e,0x440072000390,0x240074200391,
        0x2400756003a3,0x440079c003ac,0x240079e003cf,0x44007a2003d0,0x24007a8003d2,0x44007ae003d5,0x24007b0003d8,0x44007b2003d9,0x24007b4003da,0x44007b6003db,
        0x24007b8003dc,0x44007ba003dd,0x24007bc003de,0x44007be003df,0x24007c0003e0,0x44007c2003e1,0x24007c4003e2,0x44007c6003e3,0x24007c8003e4,0x44007ca003e5,
        0x24007cc003e6,0x44007ce003e7,0x24007d0003e8,0x44007d2003e9,0x24007d4003ea,0x44007d6003eb,0x24007d8003ec,0x44007da003ed,0x24007dc003ee,0x44007e6003ef,
        0x24007e8003f4,0x44007ea003f5,0x24007ee003f7,0x44007f0003f8,0x24007f4003f9,0x44007f8003fb,0x240085e003fd,0x44008be00430,0x24008c000460,0x44008c200461,
        0x24008c400462,0x44008c600463,0x24008c800464,0x44008ca00465,0x24008cc00466,0x44008ce00467,0x24008d000468,0x44008d200469,0x24008d40046a,0x44008d60046b,
        0x24008d80046c,0x44008da0046d,0x24008dc0046e,0x44008de0046f,0x24008e000470,0x44008e200471,0x24008e400472,0x44008e600473,0x24008e800474,0x44008ea00475,
        0x24008ec00476,0x44008ee00477,0x24008f000478,0x44008f200479,0x24008f40047a,0x44008f60047b,0x24008f80047c,0x44008fa0047d,0x24008fc0047e,0x44008fe0047f,
        0x240090000480,0x440090200481,0x700091200483,0x24009140048a,0x44009160048b,0x24009180048c,0x440091a0048d,0x240091c0048e,0x440091e0048f,0x240092000490,
        0x440092200491,0x240092400492,0x440092600493,0x240092800494,0x440092a00495,0x240092c00496,0x440092e00497,0x240093000498,0x440093200499,0x24009340049a,
        0x44009360049b,0x24009380049c,0x440093a0049d,0x240093c0049e,0x440093e0049f,0x2400940004a0,0x4400942004a1,0x2400944004a2,0x4400946004a3,0x2400948004a4,
        0x440094a004a5,0x240094c004a6,0x440094e004a7,0x2400950004a8,0x4400952004a9,0x2400954004aa,0x4400956004ab,0x2400958004ac,0x440095a004ad,0x240095c004ae,
        0x440095e004af,0x2400960004b0,0x4400962004b1,0x2400964004b2,0x4400966004b3,0x2400968004b4,0x440096a004b5,0x240096c004b6,0x440096e004b7,0x2400970004b8,
        0x4400972004b9,0x2400974004ba,0x4400976004bb,0x2400978004bc,0x440097a004bd,0x240097c004be,0x440097e004bf,0x2400982004c0,0x4400984004c2,0x2400986004c3,
        0x4400988004c4,0x240098a004c5,0x440098c004c6,0x240098e004c7,0x2400990004c8,0x4400992004c9,0x2400994004ca,0x4400996004cb,0x2400998004cc,0x440099a004cd,
        0x440099e004ce,0x24009a0004d0,0x44009a2004d1,0x24009a4004d2,0x44009a6004d3,0x24009a8004d4,0x44009aa004d5,0x24009ac004d6,0x44009ae004d7,0x24009b0004d8,
        0x44009b2004d9,0x24009b4004da,0x44009b6004db,0x24009b8004dc,0x44009ba004dd,0x24009bc004de,0x44009be004df,0x24009c0004e0,0x44009c2004e1,0x24009c4004e2,
        0x44009c6004e3,0x24009c8004e4,0x44009ca004e5,0x24009cc004e6,0x44009ce004e7,0x24009d0004e8,0x44009d2004e9,0x24009d4004ea,0x44009d6004eb,0x24009d8004ec,
        0x44009da004ed,0x24009dc004ee,0x44009de004ef,0x24009e0004f0,0x44009e2004f1,0x24009e4004f2,0x44009e6004f3,0x24009e8004f4,0x44009ea004f5,0x24009ec004f6,
        0x44009ee004f7,0x24009f0004f8,0x44009f2004f9,0x24009f4004fa,0x44009f6004fb,0x24009f8004fc,0x44009fa004fd,0x24009fc004fe,0x44009fe004ff,0x2400a0000500,
        0x4400a0200501,0x2400a0400502,0x4400a0600503,0x2400a0800504,0x4400a0a00505,0x2400a0c00506,0x4400a0e00507,0x2400a1000508,0x4400a1200509,0x2400a140050a,
        0x4400a160050b,0x2400a180050c,0x4400a1a0050d,0x2400a1c0050e,0x4400a1e0050f,0x2400a2000510,0x4400a2200511,0x2400a2400512,0x4400a2600513,0x2400a2800514,
        0x4400a2a00515,0x2400a2c00516,0x4400a2e00517,0x2400a3000518,0x4400a3200519,0x2400a340051a,0x4400a360051b,0x2400a380051c,0x4400a3a0051d,0x2400a3c0051e,
        0x4400a3e0051f,0x2400a4000520,0x4400a4200521,0x2400a4400522,0x4400a4600523,0x2400a4800524,0x4400a4a00525,0x2400a4c00526,0x4400a4e00527,0x2400a5000528,
        0x4400a5200529,0x2400a540052a,0x4400a560052b,0x2400a580052c,0x4400a5a0052d,0x2400a5c0052e,0x4400a5e0052f,0x2400aac00531,0x6400ab200559,0x4400b1000560,
        0x7000b7a00591,0x7000b7e005bf,0x7000b84005c1,0x7000b8a005c4,0x7000b8e005c7,0x6400bd4005d0,0x6400be4005ef,0x7000c3400610,0x6400c9400620,0x7000cbe0064b,
        0x800cd200660,0x6400cde0066e,0x7000ce000670,0x6400da600671,0x6400daa006d5,0x7000db8006d6,0x7000dc8006df,0x6400dcc006e5,0x7000dd0006e7,0x7000dda006ea,
        0x6400dde006ee,0x800df2006f0,0x6400df8006fa,0x6400dfe006ff,0x6400e2000710,0x7000e2200711,0x6400e5e00712,0x7000e9400730,0x6400f4a0074d,0x7000f60007a6,
        0x6400f62007b1,0x800f92007c0,0x6400fd4007ca,0x7000fe6007eb,0x6400fea007f4,0x6400ff4007fa,0x7000ffa007fd,0x640102a00800,0x700103200816,0x64010340081a,
        0x70010460081b,0x640104800824,0x700104e00825,0x640105000828,0x700105a00829,0x64010b000840,0x70010b600859,0x64010d400860,0x640110e00870,0x640111c00889,
        0x700113e00898,0x6401192008a0,0x70011c2008ca,0x7001206008e3,0x640127200904,0x70012780093a,0x640127a0093d,0x700129e0093e,0x64012a000950,0x70012ae00951,
        0x64012c200958,0x70012c600962,0x8012de00966,0x640130000971,0x700130600981,0x640131800985,0x64013200098f,0x640135000993,0x6401360009aa,0x6401364009b2,
        0x6401372009b6,0x7001378009bc,0x640137a009bd,0x7001388009be,0x7001390009c7,0x700139a009cb,0x640139c009ce,0x70013ae009d7,0x64013ba009dc,0x64013c2009df,
        0x70013c6009e2,0x8013de009e6,0x64013e2009f0,0x8013f2009f4,0x64013f8009fc,0x70013fc009fe,0x700140600a01,0x640141400a05,0x640142000a0f,0x640145000a13,
        0x640146000a2a,0x640146600a32,0x640146c00a35,0x640147200a38,0x700147800a3c,0x700148400a3e,0x700149000a47,0x700149a00a4b,0x70014a200a51,0x64014b800a59,
        0x64014bc00a5e,0x8014de00a66,0x70014e200a70,0x64014e800a72,0x70014ea00a75,0x700150600a81,0x640151a00a85,0x640152200a8f,0x640155000a93,0x640156000aaa,
        0x640156600ab2,0x640157200ab5,0x700157800abc,0x640157a00abd,0x700158a00abe,0x700159200ac7,0x700159a00acb,0x64015a000ad0,0x64015c200ae0,0x70015c600ae2,
        0x8015de00ae6,0x64015f200af9,0x70015fe00afa,0x700160600b01,0x640161800b05,0x640162000b0f,0x640165000b13,0x640166000b2a,0x640166600b32,0x640167200b35,
        0x700167800b3c,0x640167a00b3d,0x700168800b3e,0x700169000b47,0x700169a00b4b,0x70016ae00b55,0x64016ba00b5c,0x64016c200b5f,0x70016c600b62,0x8016de00b66,
        0x64016e200b71,0x8016ee00b72,0x700170400b82,0x640170600b83,0x640171400b85,0x640172000b8e,0x640172a00b92,0x640173400b99,0x640173800b9c,0x640173e00b9e,
        0x640174800ba3,0x640175400ba8,0x640177200bae,0x700178400bbe,0x700179000bc6,0x700179a00bca,0x64017a000bd0,0x70017ae00bd7,0x8017e400be6,0x700180800c00,
        0x640181800c05,0x640182000c0e,0x640185000c12,0x640187200c2a,0x700187800c3c,0x640187a00c3d,0x700188800c3e,0x700189000c46,0x700189a00c4a,0x70018ac00c55,
        0x64018b400c58,0x64018ba00c5d,0x64018c200c60,0x70018c600c62,0x8018de00c66,0x8018fc00c78,0x640190000c80,0x700190600c81,0x640191800c85,0x640192000c8e,
        0x640195000c92,0x640196600caa,0x640197200cb5,0x700197800cbc,0x640197a00cbd,0x700198800cbe,0x700199000cc6,0x700199a00cca,0x70019ac00cd5,0x64019bc00cdd,
        0x64019c200ce0,0x70019c600ce2,0x8019de00ce6,0x64019e400cf1,0x7001a0600d00,0x6401a1800d04,0x6401a2000d0e,0x6401a7400d12,0x7001a7800d3b,0x6401a7a00d3d,
        0x7001a8800d3e,0x7001a9000d46,0x7001a9a00d4a,0x6401a9c00d4e,0x6401aac00d54,0x7001aae00d57,0x801abc00d58,0x6401ac200d5f,0x7001ac600d62,0x801af000d66,
        0x6401afe00d7a,0x7001b0600d81,0x6401b2c00d85,0x6401b6200d9a,0x6401b7600db3,0x6401b7a00dbd,0x6401b8c00dc0,0x7001b9400dca,0x7001ba800dcf,0x7001bac00dd6,
        0x7001bbe00dd8,0x801bde00de6,0x7001be600df2,0x6401c6000e01,0x7001c6200e31,0x6401c6600e32,0x7001c7400e34,0x6401c8c00e40,0x7001c9c00e47,0x801cb200e50,
        0x6401d0400e81,0x6401d0800e84,0x6401d1400e86,0x6401d4600e8c,0x6401d4a00ea5,0x6401d6000ea7,0x7001d6200eb1,0x6401d6600eb2,0x7001d7800eb4,0x6401d7a00ebd,
        0x6401d8800ec0,0x6401d8c00ec6,0x7001d9a00ec8,0x801db200ed0,0x6401dbe00edc,0x6401e0000f00,0x7001e3200f18,0x801e6600f20,0x7001e6a00f35,0x7001e6e00f37,
        0x7001e7200f39,0x7001e7e00f3e,0x6401e8e00f40,0x6401ed800f49,0x7001f0800f71,0x7001f0e00f86,0x6401f1800f88,0x7001f2e00f8d,0x7001f7800f99,0x7001f8c00fc6,
        0x640205401000,0x700207c0102b,0x640207e0103f,0x80209201040,0x64020aa01050,0x70020b201056,0x64020ba0105a,0x70020c00105e,0x64020c201061,0x70020c801062,
        0x64020cc01065,0x70020da01067,0x64020e00106e,0x70020e801071,0x640210201075,0x700211a01082,0x640211c0108e,0x700211e0108f,0x80213201090,0x700213a0109a,
        0x240218a010a0,0x240218e010c7,0x240219a010cd,0x44021f4010d0,0x64021f8010fc,0x44021fe010fd,0x640249001100,0x640249a0124a,0x64024ac01250,0x64024b001258,
        0x64024ba0125a,0x640251001260,0x640251a0128a,0x640256001290,0x640256a012b2,0x640257c012b8,0x6402580012c0,0x640258a012c2,0x64025ac012c8,0x6402620012d8,
        0x640262a01312,0x64026b401318,0x70026be0135d,0x8026f801369,0x640271e01380,0x24027ea013a0,0x44027fa013f8,0x6402cd801401,0x6402cfe0166f,0x8002d0001680,
        0x6402d3401681,0x6402dd4016a0,0x802de0016ee,0x6402df0016f1,0x6402e2201700,0x7002e2a01712,0x6402e620171f,0x7002e6801732,0x6402ea201740,0x7002ea601752,
        0x6402ed801760,0x6402ee00176e,0x7002ee601772,0x6402f6601780,0x7002fa6017b4,0x6402fae017d7,0x6402fb8017dc,0x7002fba017dd,0x802fd2017e0,0x802ff2017f0,
        0x700301a0180b,0x700301e0180f,0x80303201810,0x64030f001820,0x640310801880,0x700310c01885,0x640315001887,0x7003152018a9,0x6403154018aa,0x64031ea018b0,
        0x640323c01900,0x700325601920,0x700327601930,0x80329e01946,0x64032da01950,0x64032e801970,0x640335601980,0x6403392019b0,0x8033b4019d0,0x640342c01a00,
        0x700343601a17,0x64034a801a20,0x70034bc01a55,0x70034f801a60,0x70034fe01a7f,0x80351201a80,0x80353201a90,0x640354e01aa7,0x700359c01ab0,0x700360801b00,
        0x640366601b05,0x700368801b34,0x640369801b45,0x8036b201b50,0x70036e601b6b,0x700370401b80,0x640374001b83,0x700375a01ba1,0x640375e01bae,0x80377201bb0,
        0x64037ca01bba,0x70037e601be6,0x640384601c00,0x700386e01c24,0x80389201c40,0x640389e01c4d,0x8038b201c50,0x64038fa01c5a,0x440391001c80,0x240397401c90,
        0x240397e01cbd,0x70039a401cd0,0x70039d001cd4,0x64039d801ce9,0x70039da01ced,0x64039e601cee,0x70039e801cf4,0x64039ec01cf5,0x70039f201cf7,0x64039f401cfa,
        0x4403a5601d00,0x6403ad401d2c,0x4403aee01d6b,0x6403af001d78,0x4403b3401d79,0x6403b7e01d9b,0x7003bfe01dc0,0x2403c0001e00,0x4403c0201e01,0x2403c0401e02,
        0x4403c0601e03,0x2403c0801e04,0x4403c0a01e05,0x2403c0c01e06,0x4403c0e01e07,0x2403c1001e08,0x4403c1201e09,0x2403c1401e0a,0x4403c1601e0b,0x2403c1801e0c,
        0x4403c1a01e0d,0x2403c1c01e0e,0x4403c1e01e0f,0x2403c2001e10,0x4403c2201e11,0x2403c2401e12,0x4403c2601e13,0x2403c2801e14,0x4403c2a01e15,0x2403c2c01e16,
        0x4403c2e01e17,0x2403c3001e18,0x4403c3201e19,0x2403c3401e1a,0x4403c3601e1b,0x2403c3801e1c,0x4403c3a01e1d,0x2403c3c01e1e,0x4403c3e01e1f,0x2403c4001e20,
        0x4403c4201e21,0x2403c4401e22,0x4403c4601e23,0x2403c4801e24,0x4403c4a01e25,0x2403c4c01e26,0x4403c4e01e27,0x2403c5001e28,0x4403c5201e29,0x2403c5401e2a,
        0x4403c5601e2b,0x2403c5801e2c,0x4403c5a01e2d,0x2403c5c01e2e,0x4403c5e01e2f,0x2403c6001e30,0x4403c6201e31,0x2403c6401e32,0x4403c6601e33,0x2403c6801e34,
        0x4403c6a01e35,0x2403c6c01e36,0x4403c6e01e37,0x2403c7001e38,0x4403c7201e39,0x2403c7401e3a,0x4403c7601e3b,0x2403c7801e3c,0x4403c7a01e3d,0x2403c7c01e3e,
        0x4403c7e01e3f,0x2403c8001e40,0x4403c8201e41,0x2403c8401e42,0x4403c8601e43,0x2403c8801e44,0x4403c8a01e45,0x2403c8c01e46,0x4403c8e01e47,0x2403c9001e48,
        0x4403c9201e49,0x2403c9401e4a,0x4403c9601e4b,0x2403c9801e4c,0x4403c9a01e4d,0x2403c9c01e4e,0x4403c9e01e4f,0x2403ca001e50,0x4403ca201e51,0x2403ca401e52,
        0x4403ca601e53,0x2403ca801e54,0x4403caa01e55,0x2403cac01e56,0x4403cae01e57,0x2403cb001e58,0x4403cb201e59,0x2403cb401e5a,0x4403cb601e5b,0x2403cb801e5c,
        0x4403cba01e5d,0x2403cbc01e5e,0x4403cbe01e5f,0x2403cc001e60,0x4403cc201e61,0x2403cc401e62,0x4403cc601e63,0x2403cc801e64,0x4403cca01e65,0x2403ccc01e66,
        0x4403cce01e67,0x2403cd001e68,0x4403cd201e69,0x2403cd401e6a,0x4403cd601e6b,0x2403cd801e6c,0x4403cda01e6d,0x2403cdc01e6e,0x4403cde01e6f,0x2403ce001e70,
        0x4403ce201e71,0x2403ce401e72,0x4403ce601e73,0x2403ce801e74,0x4403cea01e75,0x2403cec01e76,0x4403cee01e77,0x2403cf001e78,0x4403cf201e79,0x2403cf401e7a,
        0x4403cf601e7b,0x2403cf801e7c,0x4403cfa01e7d,0x2403cfc01e7e,0x4403cfe01e7f,0x2403d0001e80,0x4403d0201e81,0x2403d0401e82,0x4403d0601e83,0x2403d0801e84,
        0x4403d0a01e85,0x2403d0c01e86,0x4403d0e01e87,0x2403d1001e88,0x4403d1201e89,0x2403d1401e8a,0x4403d1601e8b,0x2403d1801e8c,0x4403d1a01e8d,0x2403d1c01e8e,
        0x4403d1e01e8f,0x2403d2001e90,0x4403d2201e91,0x2403d2401e92,0x4403d2601e93,0x2403d2801e94,0x4403d3a01e95,0x2403d3c01e9e,0x4403d3e01e9f,0x2403d4001ea0,
        0x4403d4201ea1,0x2403d4401ea2,0x4403d4601ea3,0x2403d4801ea4,0x4403d4a01ea5,0x2403d4c01ea6,0x4403d4e01ea7,0x2403d5001ea8,0x4403d5201ea9,0x2403d5401eaa,
        0x4403d5601eab,0x2403d5801eac,0x4403d5a01ead,0x2403d5c01eae,0x4403d5e01eaf,0x2403d6001eb0,0x4403d6201eb1,0x2403d6401eb2,0x4403d6601eb3,0x2403d6801eb4,
        0x4403d6a01eb5,0x2403d6c01eb6,0x4403d6e01eb7,0x2403d7001eb8,0x4403d7201eb9,0x2403d7401eba,0x2403d7601ebb,0x4403d7801ebc,0x2403d7a01ebd,0x2403d7c01ebe,
        0x4403d7e01ebf,0x2403d8001ec0,0x4403d8201ec1,0x2403d8401ec2,0x4403d8601ec3,0x2403d8801ec4,0x4403d8a01ec5,0x2403d8c01ec6,0x4403d8e01ec7,0x2403d9001ec8,
        0x4403d9201ec9,0x2403d9401eca,0x4403d9601ecb,0x2403d9801ecc,0x4403d9a01ecd,0x2403d9c01ece,0x4403d9e01ecf,0x2403da001ed0,0x4403da201ed1,0x2403da401ed2,
        0x4403da601ed3,0x2403da801ed4,0x4403daa01ed5,0x2403dac01ed6,0x4403dae01ed7,0x2403db001ed8,0x4403db201ed9,0x2403db401eda,0x4403db601edb,0x2403db801edc,
        0x4403dba01edd,0x2403dbc01ede,0x4403dbe01edf,0x2403dc001ee0,0x4403dc201ee1,0x2403dc401ee2,0x4403dc601ee3,0x2403dc801ee4,0x4403dca01ee5,0x2403dcc01ee6,
        0x4403dce01ee7,0x2403dd001ee8,0x4403dd201ee9,0x2403dd401eea,0x4403dd601eeb,0x2403dd801eec,0x4403dda01eed,0x2403ddc01eee,0x4403dde01eef,0x2403de001ef0,
        0x4403de201ef1,0x2403de401ef2,0x4403de601ef3,0x2403de801ef4,0x4403dea01ef5,0x2403dec01ef6,0x4403dee01ef7,0x2403df001ef8,0x4403df201ef9,0x2403df401efa,
        0x4403df601efb,0x2403df801efc,0x4403dfa01efd,0x2403dfc01efe,0x4403e0e01eff,0x2403e1e01f08,0x4403e2a01f10,0x2403e3a01f18,0x4403e4e01f20,0x2403e5e01f28,
        0x4403e6e01f30,0x2403e7e01f38,0x4403e8a01f40,0x2403e9a01f48,0x4403eae01f50,0x2403eb201f59,0x2403eb601f5b,0x2403eba01f5d,0x2403ebe01f5f,0x4403ece01f60,
        0x2403ede01f68,0x4403efa01f70,0x4403f0e01f80,0x2403f1e01f88,0x4403f2e01f90,0x2403f3e01f98,0x4403f4e01fa0,0x2403f5e01fa8,0x4403f6801fb0,0x4403f6e01fb6,
        0x2403f7801fb8,0x4403f7c01fbe,0x4403f8801fc2,0x4403f8e01fc6,0x2403f9801fc8,0x4403fa601fd0,0x4403fae01fd6,0x2403fb601fd8,0x4403fce01fe0,0x2403fd801fe8,
        0x4403fe801ff2,0x4403fee01ff6,0x2403ff801ff8,0x800401402000,0x800405202028,0x800405e0202f,0x80040be0205f,0x8040e002070,0x64040e202071,0x8040f202074,
        0x64040fe0207f,0x80411202080,0x640413802090,0x70041e0020d0,0x240420402102,0x240420e02107,0x44042140210a,0x240421a0210b,0x440421e0210e,0x240422402110,
        0x440422602113,0x240422a02115,0x240423a02119,0x240424802124,0x240424c02126,0x240425002128,0x240425a0212a,0x440425e0212f,0x240426602130,0x440426802134,
        0x640427002135,0x440427202139,0x440427a0213c,0x240427e0213e,0x240428a02145,0x440429202146,0x440429c0214e,0x80430402150,0x240430602183,0x440430802184,
        0x80431202185,0x80493602460,0x8049fe024ea,0x804f2602776,0x240585e02c00,0x44058be02c30,0x24058c002c60,0x44058c202c61,0x24058c802c62,0x44058cc02c65,
        0x24058ce02c67,0x44058d002c68,0x24058d202c69,0x44058d402c6a,0x24058d602c6b,0x44058d802c6c,0x24058e002c6d,0x44058e202c71,0x24058e402c72,0x44058e802c73,
        0x24058ea02c75,0x44058f602c76,0x64058fa02c7c,0x240590002c7e,0x440590202c81,0x240590402c82,0x440590602c83,0x240590802c84,0x440590a02c85,0x240590c02c86,
        0x440590e02c87,0x240591002c88,0x440591202c89,0x240591402c8a,0x440591602c8b,0x240591802c8c,0x440591a02c8d,0x240591c02c8e,0x440591e02c8f,0x240592002c90,
        0x440592202c91,0x240592402c92,0x440592602c93,0x240592802c94,0x440592a02c95,0x240592c02c96,0x440592e02c97,0x240593002c98,0x440593202c99,0x240593402c9a,
        0x440593602c9b,0x240593802c9c,0x440593a02c9d,0x240593c02c9e,0x440593e02c9f,0x240594002ca0,0x440594202ca1,0x240594402ca2,0x440594602ca3,0x240594802ca4,
        0x440594a02ca5,0x240594c02ca6,0x440594e02ca7,0x240595002ca8,0x440595202ca9,0x240595402caa,0x440595602cab,0x240595802cac,0x440595a02cad,0x240595c02cae,
        0x440595e02caf,0x240596002cb0,0x440596202cb1,0x240596402cb2,0x440596602cb3,0x240596802cb4,0x440596a02cb5,0x240596c02cb6,0x440596e02cb7,0x240597002cb8,
        0x440597202cb9,0x240597402cba,0x440597602cbb,0x240597802cbc,0x440597a02cbd,0x440597c02cbe,0x440597e02cbf,0x240598002cc0,0x440598202cc1,0x240598402cc2,
        0x440598602cc3,0x240598802cc4,0x440598a02cc5,0x240598c02cc6,0x440598e02cc7,0x240599002cc8,0x440599202cc9,0x240599402cca,0x440599602ccb,0x240599802ccc,
        0x440599a02ccd,0x240599c02cce,0x440599e02ccf,0x24059a002cd0,0x44059a202cd1,0x24059a402cd2,0x44059a602cd3,0x24059a802cd4,0x44059aa02cd5,0x24059ac02cd6,
        0x44059ae02cd7,0x24059b002cd8,0x44059b202cd9,0x24059b402cda,0x44059b602cdb,0x24059b802cdc,0x44059ba02cdd,0x24059bc02cde,0x44059be02cdf,0x24059c002ce0,
        0x44059c202ce1,0x24059c402ce2,0x44059c802ce3,0x24059d602ceb,0x44059d802cec,0x24059da02ced,0x44059dc02cee,0x70059e202cef,0x24059e402cf2,0x44059e602cf3,
        0x8059fa02cfd,0x4405a4a02d00,0x4405a4e02d27,0x4405a5a02d2d,0x6405ace02d30,0x6405ade02d6f,0x7005afe02d7f,0x6405b2c02d80,0x6405b4c02da0,0x6405b5c02da8,
        0x6405b6c02db0,0x6405b7c02db8,0x6405b8c02dc0,0x6405b9c02dc8,0x6405bac02dd0,0x6405bbc02dd8,0x7005bfe02de0,0x6405c5e02e2f,0x800600003000,0x640600c03005,
        0x80600e03007,0x80605203021,0x700605e0302a,0x640606a03031,0x80607403038,0x64060780303b,0x640612c03041,0x700613403099,0x640613e0309d,0x64061f4030a1,
        0x64061fe030fc,0x640625e03105,0x640631c03131,0x80632a03192,0x640637e031a0,0x64063fe031f0,0x80645203220,0x80649e03248,0x8064be03251,0x80651203280,
        0x80657e032b1,0x6409b7e03400,0x641491804e00,0x64149fa0a4d0,0x6414c180a500,0x6414c3e0a610,0x814c520a620,0x6414c560a62a,0x2414c800a640,0x4414c820a641,
        0x2414c840a642,0x4414c860a643,0x2414c880a644,0x4414c8a0a645,0x2414c8c0a646,0x4414c8e0a647,0x2414c900a648,0x4414c920a649,0x2414c940a64a,0x4414c960a64b,
        0x2414c980a64c,0x4414c9a0a64d,0x2414c9c0a64e,0x4414c9e0a64f,0x2414ca00a650,0x4414ca20a651,0x2414ca40a652,0x4414ca60a653,0x2414ca80a654,0x4414caa0a655,
        0x2414cac0a656,0x4414cae0a657,0x2414cb00a658,0x4414cb20a659,0x2414cb40a65a,0x4414cb60a65b,0x2414cb80a65c,0x4414cba0a65d,0x2414cbc0a65e,0x4414cbe0a65f,
        0x2414cc00a660,0x4414cc20a661,0x2414cc40a662,0x4414cc60a663,0x2414cc80a664,0x4414cca0a665,0x2414ccc0a666,0x4414cce0a667,0x2414cd00a668,0x4414cd20a669,
        0x2414cd40a66a,0x4414cd60a66b,0x2414cd80a66c,0x4414cda0a66d,0x6414cdc0a66e,0x7014ce40a66f,0x7014cfa0a674,0x6414cfe0a67f,0x2414d000a680,0x4414d020a681,
        0x2414d040a682,0x4414d060a683,0x2414d080a684,0x4414d0a0a685,0x2414d0c0a686,0x4414d0e0a687,0x2414d100a688,0x4414d120a689,0x2414d140a68a,0x4414d160a68b,
        0x2414d180a68c,0x4414d1a0a68d,0x2414d1c0a68e,0x4414d1e0a68f,0x2414d200a690,0x4414d220a691,0x2414d240a692,0x4414d260a693,0x2414d280a694,0x4414d2a0a695,
        0x2414d2c0a696,0x4414d2e0a697,0x2414d300a698,0x4414d320a699,0x2414d340a69a,0x4414d360a69b,0x6414d3a0a69c,0x7014d3e0a69e,0x6414dca0a6a0,0x814dde0a6e6,
        0x7014de20a6f0,0x6414e3e0a717,0x2414e440a722,0x4414e460a723,0x2414e480a724,0x4414e4a0a725,0x2414e4c0a726,0x4414e4e0a727,0x2414e500a728,0x4414e520a729,
        0x2414e540a72a,0x4414e560a72b,0x2414e580a72c,0x4414e5a0a72d,0x2414e5c0a72e,0x4414e620a72f,0x2414e640a732,0x4414e660a733,0x2414e680a734,0x4414e6a0a735,
        0x2414e6c0a736,0x4414e6e0a737,0x2414e700a738,0x4414e720a739,0x2414e740a73a,0x4414e760a73b,0x2414e780a73c,0x4414e7a0a73d,0x2414e7c0a73e,0x4414e7e0a73f,
        0x2414e800a740,0x4414e820a741,0x2414e840a742,0x4414e860a743,0x2414e880a744,0x4414e8a0a745,0x2414e8c0a746,0x4414e8e0a747,0x2414e900a748,0x4414e920a749,
        0x2414e940a74a,0x4414e960a74b,0x2414e980a74c,0x4414e9a0a74d,0x2414e9c0a74e,0x4414e9e0a74f,0x2414ea00a750,0x4414ea20a751,0x2414ea40a752,0x4414ea60a753,
        0x2414ea80a754,0x4414eaa0a755,0x2414eac0a756,0x4414eae0a757,0x2414eb00a758,0x4414eb20a759,0x2414eb40a75a,0x4414eb60a75b,0x2414eb80a75c,0x4414eba0a75d,
        0x2414ebc0a75e,0x4414ebe0a75f,0x2414ec00a760,0x4414ec20a761,0x2414ec40a762,0x4414ec60a763,0x2414ec80a764,0x4414eca0a765,0x2414ecc0a766,0x4414ece0a767,
        0x2414ed00a768,0x4414ed20a769,0x2414ed40a76a,0x4414ed60a76b,0x2414ed80a76c,0x4414eda0a76d,0x2414edc0a76e,0x4414ede0a76f,0x6414ee00a770,0x4414ef00a771,
        0x2414ef20a779,0x4414ef40a77a,0x2414ef60a77b,0x4414ef80a77c,0x2414efc0a77d,0x4414efe0a77f,0x2414f000a780,0x4414f020a781,0x2414f040a782,0x4414f060a783,
        0x2414f080a784,0x4414f0a0a785,0x2414f0c0a786,0x4414f0e0a787,0x6414f100a788,0x2414f160a78b,0x4414f180a78c,0x2414f1a0a78d,0x4414f1c0a78e,0x6414f1e0a78f,
        0x2414f200a790,0x4414f220a791,0x2414f240a792,0x2414f2a0a793,0x2414f2c0a796,0x4414f2e0a797,0x2414f300a798,0x4414f320a799,0x2414f340a79a,0x4414f360a79b,
        0x2414f380a79c,0x4414f3a0a79d,0x2414f3c0a79e,0x4414f3e0a79f,0x2414f400a7a0,0x4414f420a7a1,0x2414f440a7a2,0x4414f460a7a3,0x2414f480a7a4,0x4414f4a0a7a5,
        0x2414f4c0a7a6,0x4414f4e0a7a7,0x2414f500a7a8,0x4414f520a7a9,0x2414f5c0a7aa,0x4414f5e0a7af,0x2414f680a7b0,0x4414f6a0a7b5,0x2414f6c0a7b6,0x4414f6e0a7b7,
        0x2414f700a7b8,0x4414f720a7b9,0x2414f740a7ba,0x4414f760a7bb,0x2414f780a7bc,0x4414f7a0a7bd,0x2414f7c0a7be,0x4414f7e0a7bf,0x2414f800a7c0,0x4414f820a7c1,
        0x2414f840a7c2,0x4414f860a7c3,0x2414f8e0a7c4,0x4414f900a7c8,0x2414f920a7c9,0x4414f940a7ca,0x2414fa00a7d0,0x4414fa20a7d1,0x4414fa60a7d3,0x4414faa0a7d5,
        0x2414fac0a7d6,0x4414fae0a7d7,0x2414fb00a7d8,0x4414fb20a7d9,0x6414fe80a7f2,0x2414fea0a7f5,0x4414fec0a7f6,0x6414ff20a7f7,0x4414ff40a7fa,0x64150020a7fb,
        0x70150040a802,0x641500a0a803,0x701500c0a806,0x64150140a807,0x70150160a80b,0x64150440a80c,0x701504e0a823,0x70150580a82c,0x81506a0a830,0x64150e60a840,
        0x70151020a880,0x64151660a882,0x701518a0a8b4,0x8151b20a8d0,0x70151e20a8e0,0x64151ee0a8f2,0x64151f60a8fb,0x64151fc0a8fd,0x70151fe0a8ff,0x8152120a900,
        0x641524a0a90a,0x701525a0a926,0x641528c0a930,0x70152a60a947,0x64152f80a960,0x70153060a980,0x64153640a984,0x70153800a9b3,0x641539e0a9cf,0x8153b20a9d0,
        0x64153c80a9e0,0x70153ca0a9e5,0x64153de0a9e6,0x8153f20a9f0,0x64153fc0a9fa,0x64154500aa00,0x701546c0aa29,0x64154840aa40,0x70154860aa43,0x64154960aa44,
        0x701549a0aa4c,0x8154b20aa50,0x64154ec0aa60,0x64154f40aa7a,0x70154fa0aa7b,0x641555e0aa7e,0x70155600aab0,0x64155620aab1,0x70155680aab2,0x641556c0aab5,
        0x70155700aab7,0x641557a0aab9,0x701557e0aabe,0x64155800aac0,0x70155820aac1,0x64155840aac2,0x64155ba0aadb,0x64155d40aae0,0x70155de0aaeb,0x64155e80aaf2,
        0x70155ec0aaf5,0x641560c0ab01,0x641561c0ab09,0x641562c0ab11,0x641564c0ab20,0x641565c0ab28,0x44156b40ab30,0x64156be0ab5c,0x44156d00ab60,0x64156d20ab69,
        0x441577e0ab70,0x64157c40abc0,0x70157d40abe3,0x70157da0abec,0x8157f20abf0,0x641af460ac00,0x641af8c0d7b0,0x641aff60d7cb,0x641f4da0f900,0x641f5b20fa70,
        0x441f60c0fb00,0x441f62e0fb13,0x641f63a0fb1d,0x701f63c0fb1e,0x641f6500fb1f,0x641f66c0fb2a,0x641f6780fb38,0x641f67c0fb3e,0x641f6820fb40,0x641f6880fb43,
        0x641f7620fb46,0x641fa7a0fbd3,0x641fb1e0fd50,0x641fb8e0fd92,0x641fbf60fdf0,0x701fc1e0fe00,0x701fc5e0fe20,0x641fce80fe70,0x641fdf80fe76,0x81fe320ff10,
        0x241fe740ff21,0x441feb40ff41,0x641ff7c0ff66,0x641ff8e0ffc2,0x641ff9e0ffca,0x641ffae0ffd2,0x641ffb80ffda,0x642001610000,0x642004c1000d,0x642007410028,
        0x642007a1003c,0x642009a1003f,0x64200ba10050,0x64201f410080,0x82026610107,0x8202f010140,0x8203161018a,0x70203fa101fd,0x642053810280,0x64205a0102a0,
        0x70205c0102e0,0x8205f6102e1,0x642063e10300,0x82064610320,0x64206801032d,0x82068210341,0x642069210342,0x8206941034a,0x64206ea10350,0x70206f410376,
        0x642073a10380,0x6420786103a0,0x642079e103c8,0x8207aa103d1,0x242084e10400,0x442089e10428,0x642093a10450,0x820952104a0,0x24209a6104b0,0x44209f6104d8,
        0x6420a4e10500,0x6420ac610530,0x2420af410570,0x2420b141057c,0x2420b241058c,0x2420b2a10594,0x4420b4210597,0x4420b62105a3,0x4420b72105b3,0x4420b78105bb,
        0x6420e6c10600,0x6420eaa10740,0x6420ece10760,0x6420f0a10780,0x6420f6010787,0x6420f74107b2,0x642100a10800,0x642101010808,0x642106a1080a,0x642107010837,
        0x64210781083c,0x64210aa1083f,0x8210be10858,0x64210ec10860,0x8210fe10879,0x642113c10880,0x82115e108a7,0x64211e4108e0,0x64211ea108f4,0x8211fe108fb,
        0x642122a10900,0x82123610916,0x642127210920,0x642136e10980,0x82137a109bc,0x642137e109be,0x82139e109c0,0x8213fe109d2,0x642140010a00,0x702140610a01,
        0x702140c10a05,0x702141e10a0c,0x642142610a10,0x642142e10a15,0x642146a10a19,0x702147410a38,0x702147e10a3f,0x82149010a40,0x64214f810a60,0x8214fc10a7d,
        0x642153810a80,0x82153e10a9d,0x642158e10ac0,0x64215c810ac9,0x70215cc10ae5,0x8215de10aeb,0x642166a10b00,0x64216aa10b40,0x8216be10b58,0x64216e410b60,
        0x8216fe10b78,0x642172210b80,0x82175e10ba9,0x642189010c00,0x242196410c80,0x44219e410cc0,0x8219fe10cfa,0x6421a4610d00,0x7021a4e10d24,0x821a7210d30,
        0x821cfc10e60,0x6421d5210e80,0x7021d5810eab,0x6421d6210eb0,0x6421e3810f00,0x821e4c10f1d,0x6421e4e10f27,0x6421e8a10f30,0x7021ea010f46,0x821ea810f51,
        0x6421f0210f70,0x7021f0a10f82,0x6421f8810fb0,0x821f9610fc5,0x6421fec10fe0,0x702200411000,0x642206e11003,0x702208c11038,0x8220de11052,0x70220e011070,
        0x64220e411071,0x70220e811073,0x64220ea11075,0x70221041107f,0x642215e11083,0x7022174110b0,0x7022184110c2,0x64221d0110d0,0x8221f2110f0,0x702220411100,
        0x642224c11103,0x702226811127,0x82227e11136,0x642228811144,0x702228c11145,0x642228e11147,0x64222e411150,0x70222e611173,0x64222ec11176,0x702230411180,
        0x642236411183,0x7022380111b3,0x6422388111c1,0x7022398111c9,0x702239e111ce,0x8223b2111d0,0x64223b4111da,0x64223b8111dc,0x8223e8111e1,0x642242211200,
        0x642245611213,0x702246e1122c,0x702247c1123e,0x642250c11280,0x642251011288,0x642251a1128a,0x642253a1128f,0x64225501129f,0x64225bc112b0,0x70225d4112df,
        0x8225f2112f0,0x702260611300,0x642261811305,0x64226201130f,0x642265011313,0x64226601132a,0x642266611332,0x642267211335,0x70226781133b,0x642267a1133d,
        0x70226881133e,0x702269011347,0x702269a1134b,0x64226a011350,0x70226ae11357,0x64226c21135d,0x70226c611362,0x64226d811366,0x70226e811370,0x642286811400,
        0x702288c11435,0x642289411447,0x8228b211450,0x70228bc1145e,0x64228c21145f,0x642295e11480,0x7022986114b0,0x642298a114c4,0x642298e114c7,0x8229b2114d0,
        0x6422b5c11580,0x7022b6a115af,0x7022b80115b8,0x6422bb6115d8,0x7022bba115dc,0x6422c5e11600,0x7022c8011630,0x6422c8811644,0x822cb211650,0x6422d5411680,
        0x7022d6e116ab,0x6422d70116b8,0x822d92116c0,0x6422e3411700,0x7022e561171d,0x822e7611730,0x6422e8c11740,0x642305611800,0x70230741182c,0x242317e118a0,
        0x44231be118c0,0x8231e4118e0,0x642320c118ff,0x642321211909,0x64232261190c,0x642322c11915,0x642325e11918,0x702326a11930,0x702327011937,0x702327c1193b,
        0x642327e1193f,0x702328011940,0x642328211941,0x702328611942,0x8232b211950,0x642334e119a0,0x64233a0119aa,0x70233ae119d1,0x70233c0119da,0x64233c2119e1,
        0x64233c6119e3,0x70233c8119e4,0x642340011a00,0x702341411a01,0x642346411a0b,0x702347211a33,0x642347411a3a,0x702347c11a3b,0x702348e11a47,0x64234a011a50,
        0x70234b611a51,0x642351211a5c,0x702353211a8a,0x642353a11a9d,0x64235f011ab0,0x642381011c00,0x642385c11c0a,0x702386c11c2f,0x702387e11c38,0x642388011c40,
        0x8238d811c50,0x642391e11c72,0x702394e11c92,0x702396c11ca9,0x6423a0c11d00,0x6423a1211d08,0x6423a6011d0b,0x7023a6c11d31,0x7023a7411d3a,0x7023a7a11d3c,
        0x7023a8a11d3f,0x6423a8c11d46,0x7023a8e11d47,0x823ab211d50,0x6423aca11d60,0x6423ad011d67,0x6423b1211d6a,0x7023b1c11d8a,0x7023b2211d90,0x7023b2e11d93,
        0x6423b3011d98,0x823b5211da0,0x6423de411ee0,0x7023dec11ef3,0x6423f6011fb0,0x823fa811fc0,0x642473212000,0x8248dc12400,0x6424a8612480,0x6425fe012f90,
        0x642685c13000,0x6428c8c14400,0x642d47016800,0x642d4bc16a40,0x82d4d216a60,0x642d57c16a70,0x82d59216ac0,0x642d5da16ad0,0x702d5e816af0,0x642d65e16b00,
        0x702d66c16b30,0x642d68616b40,0x82d6b216b50,0x82d6c216b5b,0x642d6ee16b63,0x642d71e16b7d,0x242dcbe16e40,0x442dcfe16e60,0x82dd2c16e80,0x642de9416f00,
        0x702de9e16f4f,0x642dea016f50,0x702df0e16f51,0x702df2416f8f,0x642df3e16f93,0x642dfc216fe0,0x642dfc616fe3,0x702dfc816fe4,0x702dfe216ff0,0x6430fee17000,
        0x64319aa18800,0x6431a1018d00,0x6435fe61aff0,0x6435ff61aff5,0x6435ffc1affd,0x64362441b000,0x64362a41b150,0x64362ce1b164,0x64365f61b170,0x64378d41bc00,
        0x64378f81bc70,0x64379101bc80,0x64379321bc90,0x703793c1bc9d,0x7039e5a1cf00,0x7039e8c1cf30,0x703a2d21d165,0x703a2e41d16d,0x703a3041d17b,0x703a3161d185,
        0x703a35a1d1aa,0x703a4881d242,0x83a5e61d2e0,0x83a6f01d360,0x243a8321d400,0x443a8661d41a,0x243a89a1d434,0x443a8a81d44e,0x443a8ce1d456,0x243a9021d468,
        0x443a9361d482,0x243a9381d49c,0x243a93e1d49e,0x243a9441d4a2,0x243a94c1d4a5,0x243a9581d4a9,0x243a96a1d4ae,0x443a9721d4b6,0x443a9761d4bb,0x443a9861d4bd,
        0x443a99e1d4c5,0x243a9d21d4d0,0x443aa061d4ea,0x243aa0a1d504,0x243aa141d507,0x243aa281d50d,0x243aa381d516,0x443aa6e1d51e,0x243aa721d538,0x243aa7c1d53b,
        0x243aa881d540,0x243aa8c1d546,0x243aaa01d54a,0x443aad61d552,0x243ab0a1d56c,0x443ab3e1d586,0x243ab721d5a0,0x443aba61d5ba,0x243abda1d5d4,0x443ac0e1d5ee,
        0x243ac421d608,0x443ac761d622,0x243acaa1d63c,0x443acde1d656,0x243ad121d670,0x443ad4a1d68a,0x243ad801d6a8,0x443adb41d6c2,0x443adc21d6dc,0x243adf41d6e2,
        0x443ae281d6fc,0x443ae361d716,0x243ae681d71c,0x443ae9c1d736,0x443aeaa1d750,0x243aedc1d756,0x443af101d770,0x443af1e1d78a,0x243af501d790,0x443af841d7aa,
        0x443af921d7c4,0x243af941d7ca,0x443af961d7cb,0x83affe1d7ce,0x703b46c1da00,0x703b4d81da3b,0x703b4ea1da75,0x703b5081da84,0x703b53e1da9b,0x703b55e1daa1,
        0x443be121df00,0x643be141df0a,0x443be3c1df0b,0x703c00c1e000,0x703c0301e008,0x703c0421e01b,0x703c0481e023,0x703c0541e026,0x643c2581e100,0x703c26c1e130,
        0x643c27a1e137,0x83c2921e140,0x643c29c1e14e,0x643c55a1e290,0x703c55c1e2ae,0x643c5d61e2c0,0x703c5de1e2ec,0x83c5f21e2f0,0x643cfcc1e7e0,0x643cfd61e7e8,
        0x643cfdc1e7ed,0x643cffc1e7f0,0x643d1881e800,0x83d19e1e8c7,0x703d1ac1e8d0,0x243d2421e900,0x443d2861e922,0x703d2941e944,0x643d2961e94b,0x83d2b21e950,
        0x83d9561ec71,0x83d95e1ecad,0x83d9681ecb1,0x83da5a1ed01,0x83da7a1ed2f,0x643dc061ee00,0x643dc3e1ee05,0x643dc441ee21,0x643dc481ee24,0x643dc4e1ee27,
        0x643dc641ee29,0x643dc6e1ee34,0x643dc721ee39,0x643dc761ee3b,0x643dc841ee42,0x643dc8e1ee47,0x643dc921ee49,0x643dc961ee4b,0x643dc9e1ee4d,0x643dca41ee51,
        0x643dca81ee54,0x643dcae1ee57,0x643dcb21ee59,0x643dcb61ee5b,0x643dcba1ee5d,0x643dcbe1ee5f,0x643dcc41ee61,0x643dcc81ee64,0x643dcd41ee67,0x643dce41ee6c,
        0x643dcee1ee74,0x643dcf81ee79,0x643dcfc1ee7e,0x643dd121ee80,0x643dd361ee8b,0x643dd461eea1,0x643dd521eea5,0x643dd761eeab,0x83e2181f100,0x83f7f21fbf0,
        0x6454dbe20000,0x6456e702a700,0x645703a2b740,0x6459d422b820,0x645d7c02ceb0,0x645f43a2f800,0x646269430000,0x71c03dee0100,
    ];

    #[inline(always)]
    fn ucd_flags(ch: char) -> u8 {
        let cp = ch as u32;
        if cp < 128 {
            return ASCII_LUT[cp as usize];
        }
        let mut lo = 0usize;
        let mut hi = UCD_PACKED.len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let entry = UCD_PACKED[mid];
            let s = (entry & 0x1F_FFFF) as u32;
            let e = ((entry >> 21) & 0x1F_FFFF) as u32;
            if cp < s {
                hi = mid;
            } else if cp > e {
                lo = mid + 1;
            } else {
                return ((entry >> 42) & 0xFF) as u8;
            }
        }
        0
    }

    #[inline]
    fn match_contraction(tail: &str) -> usize {
        let b = tail.as_bytes();
        if b.len() >= 3 && b[0] == b'\'' {
            let c1 = b[1].to_ascii_lowercase();
            let c2 = b[2].to_ascii_lowercase();
            if (c1 == b'r' && c2 == b'e') || (c1 == b'v' && c2 == b'e') || (c1 == b'l' && c2 == b'l') {
                return 3;
            }
        }
        if b.len() >= 2 && b[0] == b'\'' {
            let c1 = b[1].to_ascii_lowercase();
            if matches!(c1, b's' | b't' | b'm' | b'd') {
                return 2;
            }
        }
        0
    }

    fn try_arm1_body(s: &str, start: usize) -> Option<usize> {
        // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]* [\p{Ll}\p{Lm}\p{Lo}\p{M}]+ (?i:'s|'t|'re|'ve|'m|'ll|'d)?
        let mut pos = start;
        let mut in_lower = false;
        let mut last_end: Option<usize> = None;
        for (off, ch) in s[start..].char_indices() {
            let f = ucd_flags(ch);
            let is_u = (f & F_U) != 0;
            let is_lo = (f & F_LO) != 0;
            if !is_u && !is_lo {
                break;
            }
            let next_pos = start + off + ch.len_utf8();
            if !is_u {
                in_lower = true;
                last_end = Some(next_pos);
            } else if !in_lower {
                if is_lo {
                    last_end = Some(next_pos);
                }
            } else if is_lo {
                last_end = Some(next_pos);
            } else {
                break;
            }
            pos = next_pos;
        }
        let _ = pos;
        last_end.map(|end| end + match_contraction(&s[end..]))
    }

    fn try_arm2_body(s: &str, start: usize) -> Option<usize> {
        // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+ [\p{Ll}\p{Lm}\p{Lo}\p{M}]* (?i:'s|'t|'re|'ve|'m|'ll|'d)?
        let mut iter = s[start..].char_indices().peekable();
        let (_, ch0) = iter.next()?;
        if (ucd_flags(ch0) & F_U) == 0 {
            return None;
        }
        let mut end = start + ch0.len_utf8();
        let mut in_lower = false;
        for (off, ch) in s[end..].char_indices() {
            let f = ucd_flags(ch);
            let is_u = (f & F_U) != 0;
            let is_lo = (f & F_LO) != 0;
            if !in_lower && is_u {
                end += ch.len_utf8();
                let _ = off;
            } else if is_lo {
                in_lower = true;
                end += ch.len_utf8();
            } else {
                break;
            }
        }
        Some(end + match_contraction(&s[end..]))
    }

    pub fn gpt4o_split(s: &str) -> Vec<&str> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < s.len() {
            let ch0 = s[pos..].chars().next().unwrap();
            let f0 = ucd_flags(ch0);
            let next0 = pos + ch0.len_utf8();
            let opt_prefix_ok = ch0 != '\r' && ch0 != '\n' && (f0 & (F_L | F_N)) == 0;

            // Arm 1: optional prefix, then F_U* F_LO+ contraction?
            let m1 = if opt_prefix_ok {
                try_arm1_body(s, next0).or_else(|| try_arm1_body(s, pos))
            } else {
                try_arm1_body(s, pos)
            };
            if let Some(end) = m1 {
                out.push(&s[pos..end]);
                pos = end;
                continue;
            }

            // Arm 2: optional prefix, then F_U+ F_LO* contraction?
            let m2 = if opt_prefix_ok {
                try_arm2_body(s, next0).or_else(|| try_arm2_body(s, pos))
            } else {
                try_arm2_body(s, pos)
            };
            if let Some(end) = m2 {
                out.push(&s[pos..end]);
                pos = end;
                continue;
            }

            // Arm 3: \p{N}{1,3}
            if (f0 & F_N) != 0 {
                let mut end = next0;
                let mut cnt = 1;
                for ch in s[next0..].chars() {
                    if cnt >= 3 || (ucd_flags(ch) & F_N) == 0 {
                        break;
                    }
                    end += ch.len_utf8();
                    cnt += 1;
                }
                out.push(&s[pos..end]);
                pos = end;
                continue;
            }

            // Arm 4: ?[^\s\p{L}\p{N}]+[\r\n/]*
            let punct_start = if ch0 == ' ' {
                if let Some(ch1) = s[next0..].chars().next() {
                    let f1 = ucd_flags(ch1);
                    if (f1 & (F_S | F_L | F_N)) == 0 { Some(next0) } else { None }
                } else {
                    None
                }
            } else if (f0 & (F_S | F_L | F_N)) == 0 {
                Some(pos)
            } else {
                None
            };
            if let Some(ps) = punct_start {
                let mut end = ps;
                for ch in s[ps..].chars() {
                    let f = ucd_flags(ch);
                    if (f & (F_S | F_L | F_N)) != 0 {
                        break;
                    }
                    end += ch.len_utf8();
                }
                for ch in s[end..].chars() {
                    if ch == '\r' || ch == '\n' || ch == '/' {
                        end += 1;
                    } else {
                        break;
                    }
                }
                out.push(&s[pos..end]);
                pos = end;
                continue;
            }

            // Arms 5, 6, 7: whitespace runs (\s*[\r\n]+ | \s+(?!\S) | \s+)
            if (f0 & F_S) != 0 {
                let mut ws_end = next0;
                let mut last_nl_end: Option<usize> = if ch0 == '\r' || ch0 == '\n' { Some(next0) } else { None };
                let mut prev_ws_end = pos;
                for ch in s[next0..].chars() {
                    if (ucd_flags(ch) & F_S) == 0 {
                        break;
                    }
                    let nxt = ws_end + ch.len_utf8();
                    if ch == '\r' || ch == '\n' {
                        last_nl_end = Some(nxt);
                    }
                    prev_ws_end = ws_end;
                    ws_end = nxt;
                }
                if let Some(nl_end) = last_nl_end {
                    out.push(&s[pos..nl_end]);
                    pos = nl_end;
                } else if ws_end < s.len() && prev_ws_end > pos {
                    out.push(&s[pos..prev_ws_end]);
                    pos = prev_ws_end;
                } else {
                    out.push(&s[pos..ws_end]);
                    pos = ws_end;
                }
                continue;
            }

            // Defensive single-char fallback
            out.push(&s[pos..next0]);
            pos = next0;
        }
        out
    }

    pub struct Tokenizer {
        pub tokens: Vec<String>,
        pub token_types: Vec<i32>,
        pub ids: HashMap<String, i32>,
        pub ranks: HashMap<u64, u32>, // packed (left_id << 32) | right_id -> rank
        pub eos_id: i32,
        pub eot_id: i32,
        pub pad_id: i32,
        pub ignore_merges: bool,
        b2u: [char; 256],
        u2b: HashMap<char, u8>,
        always_literals: Vec<(String, i32)>,
        all_special_literals: Vec<(String, i32)>,
        piece_cache: Mutex<HashMap<String, Vec<i32>>>,
    }

    impl Tokenizer {
        pub fn from_gguf(g: &GgufFile) -> Result<Self, String> {
            let tok_arr = g
                .meta
                .get("tokenizer.ggml.tokens")
                .and_then(|v| v.as_arr())
                .ok_or("Missing tokenizer.ggml.tokens")?;
            let merge_arr = g
                .meta
                .get("tokenizer.ggml.merges")
                .and_then(|v| v.as_arr())
                .ok_or("Missing tokenizer.ggml.merges")?;
            let mut tokens = Vec::with_capacity(tok_arr.len());
            let mut ids = HashMap::with_capacity(tok_arr.len());
            for (i, v) in tok_arr.iter().enumerate() {
                let s = v.as_str().ok_or("Non-string token")?.to_string();
                ids.insert(s.clone(), i as i32);
                tokens.push(s);
            }
            let token_types: Vec<i32> = if let Some(tt) = g.meta.get("tokenizer.ggml.token_type").and_then(|v| v.as_arr()) {
                tt.iter().map(|v| v.as_i64().unwrap_or(1) as i32).collect()
            } else {
                vec![1; tokens.len()]
            };

            let mut ranks = HashMap::with_capacity(merge_arr.len());
            for (rank, v) in merge_arr.iter().enumerate() {
                let m = v.as_str().ok_or("Non-string merge")?;
                if let Some((l, r)) = m.split_once(' ') {
                    if let (Some(&li), Some(&ri)) = (ids.get(l), ids.get(r)) {
                        let key = ((li as u32 as u64) << 32) | (ri as u32 as u64);
                        ranks.insert(key, rank as u32);
                    }
                }
            }

            let mut b2u = ['\0'; 256];
            let mut u2b = HashMap::with_capacity(256);
            let mut direct = Vec::new();
            for b in 0x21u32..=0x7Eu32 {
                direct.push(b);
            }
            for b in 0xA1u32..=0xACu32 {
                direct.push(b);
            }
            for b in 0xAEu32..=0xFFu32 {
                direct.push(b);
            }
            let mut extra = 0u32;
            for b in 0u32..256 {
                let cp = if direct.contains(&b) {
                    b
                } else {
                    let c = 256 + extra;
                    extra += 1;
                    c
                };
                let ch = char::from_u32(cp).unwrap();
                b2u[b as usize] = ch;
                u2b.insert(ch, b as u8);
            }

            let mut always_literals = Vec::new();
            let mut all_special_literals = Vec::new();
            for (i, &ty) in token_types.iter().enumerate() {
                if ty == 3 || ty == 4 {
                    all_special_literals.push((tokens[i].clone(), i as i32));
                }
                if ty == 4 {
                    always_literals.push((tokens[i].clone(), i as i32));
                }
            }
            always_literals.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
            all_special_literals.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

            let eos_id = g.meta.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_i64()).unwrap_or(200006) as i32;
            let eot_id = g.meta.get("tokenizer.ggml.eot_token_id").and_then(|v| v.as_i64()).unwrap_or(eos_id as i64) as i32;
            let pad_id = g.meta.get("tokenizer.ggml.padding_token_id").and_then(|v| v.as_i64()).unwrap_or(199999) as i32;
            let pre = g.meta.get("tokenizer.ggml.pre").and_then(|v| v.as_str()).unwrap_or("inkling2");
            let ignore_merges = matches!(pre, "inkling2" | "glm4" | "glm5" | "lfm2");

            Ok(Self {
                tokens,
                token_types,
                ids,
                ranks,
                eos_id,
                eot_id,
                pad_id,
                ignore_merges,
                b2u,
                u2b,
                always_literals,
                all_special_literals,
                piece_cache: Mutex::new(HashMap::new()),
            })
        }

        fn bpe_piece(&self, piece: &str) -> Result<Vec<i32>, String> {
            {
                let c = self.piece_cache.lock().unwrap();
                if let Some(hit) = c.get(piece) {
                    return Ok(hit.clone());
                }
            }
            let mut mapped = String::with_capacity(piece.len() * 2);
            for &b in piece.as_bytes() {
                mapped.push(self.b2u[b as usize]);
            }
            let result = if self.ignore_merges {
                if let Some(&id) = self.ids.get(&mapped) {
                    vec![id]
                } else {
                    self.bpe_merge(&mapped)?
                }
            } else {
                self.bpe_merge(&mapped)?
            };
            let mut c = self.piece_cache.lock().unwrap();
            if c.len() < 200_000 {
                c.insert(piece.to_string(), result.clone());
            }
            Ok(result)
        }

        fn bpe_merge(&self, mapped: &str) -> Result<Vec<i32>, String> {
            let mut syms: Vec<String> = mapped.chars().map(|c| c.to_string()).collect();
            if syms.is_empty() {
                return Ok(Vec::new());
            }
            if syms.len() == 1 {
                let id = *self.ids.get(&syms[0]).ok_or_else(|| format!("Missing byte token {}", syms[0]))?;
                return Ok(vec![id]);
            }
            if syms.len() <= 64 {
                while syms.len() > 1 {
                    let mut best: Option<(u32, usize)> = None;
                    for i in 0..syms.len() - 1 {
                        if let (Some(&li), Some(&ri)) = (self.ids.get(&syms[i]), self.ids.get(&syms[i + 1])) {
                            let key = ((li as u32 as u64) << 32) | (ri as u32 as u64);
                            if let Some(&r) = self.ranks.get(&key) {
                                if best.map_or(true, |(br, _)| r < br) {
                                    best = Some((r, i));
                                }
                            }
                        }
                    }
                    match best {
                        Some((_, i)) => {
                            let right = syms.remove(i + 1);
                            syms[i].push_str(&right);
                        }
                        None => break,
                    }
                }
                syms.into_iter()
                    .map(|s| self.ids.get(&s).copied().ok_or_else(|| format!("Missing merged {}", s)))
                    .collect()
            } else {
                // O(n log n) min-heap BPE for huge pieces
                let n = syms.len();
                let mut alive = vec![true; n];
                let mut nxt: Vec<isize> = (1..n as isize).chain(std::iter::once(-1)).collect();
                let mut prv: Vec<isize> = std::iter::once(-1).chain(0..(n as isize - 1)).collect();
                let mut cur_id: Vec<i32> = Vec::with_capacity(n);
                for s in &syms {
                    cur_id.push(*self.ids.get(s).ok_or_else(|| format!("Missing byte token {}", s))?);
                }
                let mut heap: BinaryHeap<Reverse<(u32, usize, i32, i32)>> = BinaryHeap::new();
                for i in 0..n - 1 {
                    let key = ((cur_id[i] as u32 as u64) << 32) | (cur_id[i + 1] as u32 as u64);
                    if let Some(&r) = self.ranks.get(&key) {
                        heap.push(Reverse((r, i, cur_id[i], cur_id[i + 1])));
                    }
                }
                while let Some(Reverse((_, i, li, ri))) = heap.pop() {
                    if !alive[i] || cur_id[i] != li {
                        continue;
                    }
                    let j = nxt[i];
                    if j < 0 || !alive[j as usize] || cur_id[j as usize] != ri {
                        continue;
                    }
                    let ju = j as usize;
                    let mut merged = syms[i].clone();
                    merged.push_str(&syms[ju]);
                    let mid_id = *self.ids.get(&merged).ok_or_else(|| format!("Missing merged {}", merged))?;
                    syms[i] = merged;
                    cur_id[i] = mid_id;
                    alive[ju] = false;
                    let k = nxt[ju];
                    nxt[i] = k;
                    if k >= 0 {
                        let ku = k as usize;
                        prv[ku] = i as isize;
                        let key = ((cur_id[i] as u32 as u64) << 32) | (cur_id[ku] as u32 as u64);
                        if let Some(&r) = self.ranks.get(&key) {
                            heap.push(Reverse((r, i, cur_id[i], cur_id[ku])));
                        }
                    }
                    let p = prv[i];
                    if p >= 0 {
                        let pu = p as usize;
                        let key = ((cur_id[pu] as u32 as u64) << 32) | (cur_id[i] as u32 as u64);
                        if let Some(&r) = self.ranks.get(&key) {
                            heap.push(Reverse((r, pu, cur_id[pu], cur_id[i])));
                        }
                    }
                }
                let mut out = Vec::new();
                let mut idx = 0isize;
                while idx >= 0 {
                    let u = idx as usize;
                    if alive[u] {
                        out.push(cur_id[u]);
                    }
                    idx = nxt[u];
                }
                Ok(out)
            }
        }

        fn encode_plain(&self, text: &str, out: &mut Vec<i32>) -> Result<(), String> {
            for p in gpt4o_split(text) {
                out.extend(self.bpe_piece(p)?);
            }
            Ok(())
        }

        pub fn encode(&self, text: &str, parse_special: bool) -> Result<Vec<i32>, String> {
            let lits = if parse_special { &self.all_special_literals } else { &self.always_literals };
            let mut out = Vec::new();
            let mut pos = 0usize;
            while pos < text.len() {
                let mut found: Option<(usize, usize, i32)> = None;
                for (lit, id) in lits {
                    if let Some(rel) = text[pos..].find(lit.as_str()) {
                        let abs = pos + rel;
                        if found.map_or(true, |(fa, flen, _)| abs < fa || (abs == fa && lit.len() > flen)) {
                            found = Some((abs, lit.len(), *id));
                        }
                    }
                }
                match found {
                    Some((at, len, id)) => {
                        if at > pos {
                            self.encode_plain(&text[pos..at], &mut out)?;
                        }
                        out.push(id);
                        pos = at + len;
                    }
                    None => {
                        self.encode_plain(&text[pos..], &mut out)?;
                        break;
                    }
                }
            }
            Ok(out)
        }

        pub fn token_bytes(&self, id: i32) -> Vec<u8> {
            if id < 0 || (id as usize) >= self.tokens.len() {
                return Vec::new();
            }
            let u = id as usize;
            if self.token_types.get(u).copied().unwrap_or(1) == 3 || self.token_types.get(u).copied().unwrap_or(1) == 4 {
                return self.tokens[u].as_bytes().to_vec();
            }
            let mut raw = Vec::with_capacity(self.tokens[u].len());
            for ch in self.tokens[u].chars() {
                if let Some(&b) = self.u2b.get(&ch) {
                    raw.push(b);
                } else {
                    raw.extend_from_slice(ch.encode_utf8(&mut [0u8; 4]).as_bytes());
                }
            }
            raw
        }

        pub fn decode(&self, ids: &[i32]) -> String {
            let mut raw = Vec::new();
            for &id in ids {
                raw.extend_from_slice(&self.token_bytes(id));
            }
            String::from_utf8_lossy(&raw).into_owned()
        }
    }

    pub fn render_inkling2_chat(
        messages: &[json::Val],
        tools: Option<&[json::Val]>,
        reasoning_effort: Option<&str>,
        enable_thinking: bool,
    ) -> String {
        let effort_str = if !enable_thinking {
            "0".to_string()
        } else {
            match reasoning_effort.unwrap_or("high").trim() {
                "none" => "0".to_string(),
                "minimal" => "0.1".to_string(),
                "low" => "0.2".to_string(),
                "medium" => "0.7".to_string(),
                "high" => "0.9".to_string(),
                "xhigh" | "max" => "0.99".to_string(),
                other => other.to_string(),
            }
        };
        let mut out = String::new();
        if let Some(ts) = tools {
            if !ts.is_empty() {
                let mut specs = Vec::new();
                for t in ts {
                    let fn_obj = t.get("function").unwrap_or(t);
                    let mut spec_entries = Vec::new();
                    let desc = fn_obj.get("description").and_then(|v| v.as_str()).unwrap_or("").to_string();
                    let name = fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                    let params = fn_obj.get("parameters").cloned().unwrap_or_else(|| json::Val::Obj(Vec::new()));
                    let ty = t.get("type").and_then(|v| v.as_str()).unwrap_or("function").to_string();
                    spec_entries.push(("description".to_string(), json::Val::Str(desc)));
                    spec_entries.push(("name".to_string(), json::Val::Str(name)));
                    spec_entries.push(("parameters".to_string(), params));
                    spec_entries.push(("type".to_string(), json::Val::Str(ty)));
                    specs.push(json::Val::Obj(spec_entries));
                }
                out.push_str("<|message_system|>tool_declare<|content_xml|>");
                json::write_compact(&json::Val::Arr(specs), true, &mut out);
                out.push_str("<|end_message|>");
            }
        }
        let mut effort_emitted = false;
        let emit_effort = |dst: &mut String| {
            dst.push_str("<|message_system|><|content_text|>Thinking effort level: ");
            dst.push_str(&effort_str);
            dst.push_str("<|end_message|>");
        };

        for msg in messages {
            let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            if !effort_emitted && role != "system" {
                emit_effort(&mut out);
                effort_emitted = true;
            }
            let rbase = match role {
                "user" => "<|message_user|>",
                "assistant" => "<|message_model|>",
                "system" => "<|message_system|>",
                "tool" => "<|message_tool|>",
                _ => "<|message_user|>",
            };
            let mut rtok = rbase.to_string();
            if role == "tool" {
                if let Some(n) = msg.get("name").and_then(|v| v.as_str()) {
                    rtok.push_str(n);
                }
            } else if role == "assistant" {
                if let Some(n) = msg.get("name").and_then(|v| v.as_str()) {
                    rtok.push_str(n);
                }
            }
            if role == "assistant" {
                if let Some(rc) = msg.get("reasoning_content").and_then(|v| v.as_str()) {
                    if !rc.is_empty() {
                        out.push_str(&rtok);
                        out.push_str("<|content_thinking|>");
                        out.push_str(rc);
                        out.push_str("<|end_message|>");
                    }
                }
            }
            let content = msg.get("content");
            let has_tc = msg.get("tool_calls").and_then(|v| v.as_arr()).map_or(false, |a| !a.is_empty());
            let has_rc = msg.get("reasoning_content").and_then(|v| v.as_str()).map_or(false, |s| !s.is_empty());
            match content {
                Some(json::Val::Str(s)) => {
                    if !s.is_empty() || !(role == "assistant" && (has_tc || has_rc)) {
                        out.push_str(&rtok);
                        out.push_str("<|content_text|>");
                        out.push_str(s);
                        out.push_str("<|end_message|>");
                    }
                }
                Some(json::Val::Arr(parts)) => {
                    for p in parts {
                        if let Some(ps) = p.as_str() {
                            out.push_str(&rtok);
                            out.push_str("<|content_text|>");
                            out.push_str(ps);
                            out.push_str("<|end_message|>");
                        } else if let Some(tp) = p.get("text").and_then(|v| v.as_str()) {
                            out.push_str(&rtok);
                            out.push_str("<|content_text|>");
                            out.push_str(tp);
                            out.push_str("<|end_message|>");
                        }
                    }
                }
                _ => {}
            }
            if role == "assistant" {
                if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_arr()) {
                    for tc in tcs {
                        if let Some(fn_obj) = tc.get("function") {
                            let fname = fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or("");
                            out.push_str("<|message_model|>");
                            out.push_str(fname);
                            out.push_str("<|content_invoke_tool_json|>{\"name\":");
                            json::escape_str(fname, &mut out);
                            out.push_str(",\"args\":");
                            if let Some(args) = fn_obj.get("arguments") {
                                if let Some(s) = args.as_str() {
                                    if let Ok(parsed) = json::parse(s) {
                                        json::write_compact(&parsed, true, &mut out);
                                    } else {
                                        out.push_str(s);
                                    }
                                } else {
                                    json::write_compact(args, true, &mut out);
                                }
                            } else {
                                out.push_str("{}");
                            }
                            out.push_str("}<|end_message|>");
                        }
                    }
                }
                out.push_str("<|content_model_end_sampling|>");
            }
        }
        if !effort_emitted {
            emit_effort(&mut out);
        }
        if !enable_thinking {
            out.push_str("<|message_model|><|content_text|>");
        }
        out
    }

    pub struct InklingStreamParser {
        buf: String,
        mode: &'static str, // "between" | "header" | "reasoning" | "content" | "call"
        header: String,
        call_buf: String,
    }

    #[derive(Debug, Default)]
    pub struct ParsedDelta {
        pub reasoning: String,
        pub content: String,
        pub tool_calls: Vec<(String, String)>, // (name, args_json)
    }

    impl InklingStreamParser {
        pub fn new(opened_text: bool) -> Self {
            Self {
                buf: String::new(),
                mode: if opened_text { "content" } else { "between" },
                header: String::new(),
                call_buf: String::new(),
            }
        }

        pub fn feed(&mut self, piece: &str, final_flush: bool) -> ParsedDelta {
            self.buf.push_str(piece);
            let mut out = ParsedDelta::default();
            loop {
                let mut progressed = false;
                if self.mode == "between" {
                    if let Some(i) = self.buf.find("<|message_model|>") {
                        if i > 0 {
                            out.content.push_str(&self.buf[..i]);
                        }
                        self.buf.drain(..i + "<|message_model|>".len());
                        self.header.clear();
                        self.mode = "header";
                        progressed = true;
                    } else if final_flush {
                        out.content.push_str(&self.buf);
                        self.buf.clear();
                    } else if self.buf.len() > 32 {
                        let cut = self.buf.len() - 32;
                        let cut = floor_char(&self.buf, cut);
                        out.content.push_str(&self.buf[..cut]);
                        self.buf.drain(..cut);
                    }
                } else if self.mode == "header" {
                    let tags = [
                        ("<|content_thinking|>", "reasoning"),
                        ("<|content_text|>", "content"),
                        ("<|content_invoke_tool_json|>", "call"),
                    ];
                    let mut earliest: Option<(usize, usize, &'static str)> = None;
                    for (t, m) in tags {
                        if let Some(i) = self.buf.find(t) {
                            if earliest.map_or(true, |(ei, _, _)| i < ei) {
                                earliest = Some((i, t.len(), m));
                            }
                        }
                    }
                    if let Some((i, len, m)) = earliest {
                        self.header.push_str(&self.buf[..i]);
                        self.buf.drain(..i + len);
                        self.call_buf.clear();
                        self.mode = m;
                        progressed = true;
                    } else if final_flush {
                        out.content.push_str(&self.header);
                        out.content.push_str(&self.buf);
                        self.header.clear();
                        self.buf.clear();
                        self.mode = "between";
                    } else {
                        break;
                    }
                } else if self.mode == "reasoning" || self.mode == "content" {
                    if let Some(i) = self.buf.find("<|end_message|>") {
                        let seg = &self.buf[..i];
                        if self.mode == "reasoning" {
                            out.reasoning.push_str(seg);
                        } else {
                            out.content.push_str(seg);
                        }
                        self.buf.drain(..i + "<|end_message|>".len());
                        self.mode = "between";
                        progressed = true;
                    } else if final_flush {
                        if self.mode == "reasoning" {
                            out.reasoning.push_str(&self.buf);
                        } else {
                            out.content.push_str(&self.buf);
                        }
                        self.buf.clear();
                    } else if self.buf.len() > 24 {
                        let cut = floor_char(&self.buf, self.buf.len() - 24);
                        let seg = &self.buf[..cut];
                        if self.mode == "reasoning" {
                            out.reasoning.push_str(seg);
                        } else {
                            out.content.push_str(seg);
                        }
                        self.buf.drain(..cut);
                    }
                } else if self.mode == "call" {
                    if let Some(i) = find_end_outside_json_string(&self.buf) {
                        self.call_buf.push_str(&self.buf[..i]);
                        self.buf.drain(..i + "<|end_message|>".len());
                        if let Ok(v) = json::parse(self.call_buf.trim()) {
                            let name = v.get("name").and_then(|x| x.as_str()).unwrap_or(self.header.trim()).to_string();
                            let mut args_s = String::new();
                            if let Some(a) = v.get("args") {
                                json::write_compact(a, false, &mut args_s);
                            } else {
                                args_s.push_str("{}");
                            }
                            out.tool_calls.push((name, args_s));
                        }
                        self.call_buf.clear();
                        self.mode = "between";
                        progressed = true;
                    } else if final_flush {
                        self.call_buf.push_str(&self.buf);
                        self.buf.clear();
                        if let Ok(v) = json::parse(self.call_buf.trim()) {
                            let name = v.get("name").and_then(|x| x.as_str()).unwrap_or(self.header.trim()).to_string();
                            let mut args_s = String::new();
                            if let Some(a) = v.get("args") {
                                json::write_compact(a, false, &mut args_s);
                            } else {
                                args_s.push_str("{}");
                            }
                            out.tool_calls.push((name, args_s));
                        }
                        self.call_buf.clear();
                        self.mode = "between";
                    } else {
                        break;
                    }
                }
                if !progressed {
                    break;
                }
            }
            out
        }
    }

    fn floor_char(s: &str, mut idx: usize) -> usize {
        while idx > 0 && !s.is_char_boundary(idx) {
            idx -= 1;
        }
        idx
    }

    fn find_end_outside_json_string(s: &str) -> Option<usize> {
        let mut in_str = false;
        let mut esc = false;
        let bytes = s.as_bytes();
        let needle = b"<|end_message|>";
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if esc {
                esc = false;
            } else if in_str {
                if b == b'\\' {
                    esc = true;
                } else if b == b'"' {
                    in_str = false;
                }
            } else {
                if b == b'"' {
                    in_str = true;
                } else if bytes[i..].starts_with(needle) {
                    return Some(i);
                }
            }
            i += 1;
        }
        None
    }
}

// =====================================================================================================================
// SECTION 7: Embedded NVRTC CUDA Kernel Suite (sm_86 Ampere Tuned, ZERO CUDA Graphs)
// =====================================================================================================================
mod cuda_src {
    use super::*;
    use crate::cu::{CuContextState, CuDevPtr, CuFunction, CuModule, CuStream};
    use crate::quant::{GgmlType, IQ2S_GRID, IQ3S_GRID, KVALUES_FP4, KVALUES_IQ4NL};

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct ExpertBell {
        pub ring: u32,
        pub pad0: [u32; 15],
        pub ack: u32,
        pub pad1: [u32; 15],
        pub abort_flag: u32,
        pub pad2: [u32; 15],
        pub layer: i32,
        pub n: i32,
        pub rows: i32,
        pub pad3: i32,
        pub e: [i32; 64],
        pub w: [f32; 64],
        pub row: [i16; 64],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct MixedMatDesc {
        pub w: [u64; 8],
        pub y: [u64; 8],
        pub first: [i32; 9],
        pub ty: [i32; 8],
        pub count: i32,
        pub pad: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct MixKernelArgs {
        pub s: [u64; 6],
        pub out: [u64; 4],
        pub query: u64,
        pub norm_w: u64,
        pub norm_out: u64,
        pub q8_out: u64,
        pub n_states: i32,
        pub nq: i32,
        pub n_embd: i32,
        pub ffn_norm: i32,
        pub eps: f32,
        pub pad: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct CtrlKernelArgs {
        pub cur: [u64; 3],
        pub msg: [u64; 3],
        pub w_down: [u64; 3],
        pub w_gain: [u64; 3],
        pub w_forget: [u64; 3],
        pub ch: [u64; 3],
        pub out: [u64; 3],
        pub count: i32,
        pub n_embd: i32,
        pub rank: i32,
        pub bf16: i32,
        pub norm_w: [u64; 3],
        pub norm_out: [u64; 3],
        pub q8_out: [u64; 3],
        pub eps: f32,
        pub pad: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Df2SegDesc {
        pub q: [u64; 3],
        pub d: [u64; 3],
        pub y: [u64; 3],
        pub n_out: [i32; 3],
        pub row0: [i32; 3],
        pub n_segs: i32,
        pub pad: i32,
    }

    pub const CUDA_KERNEL_COMMON: &str = r#"
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef short int16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;
typedef unsigned long long uintptr_t;

#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif

__device__ uint32_t d_iq3s_grid[512];
__device__ uint64_t d_iq2s_grid[1024];
__constant__ __align__(16) int8_t c_kvalues_iq4nl[16];
__constant__ __align__(16) int8_t c_kvalues_fp4[16];

__device__ __forceinline__ float f16_to_f32(uint16_t h) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
}

__device__ __forceinline__ uint16_t f32_to_f16(float x) {
    uint16_t r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __uint_as_float((uint32_t)h << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
    uint16_t r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float e8m0_to_f32_half(uint8_t x) {
    uint32_t bits = x < 2 ? (0x00200000u << x) : ((uint32_t)(x - 1) << 23);
    return __uint_as_float(bits);
}

// Software IEEE FP8 E4M3 (bias=7, finite max=448.0f) so kv=fp8 works cleanly on Ampere sm_86
__device__ __forceinline__ uint8_t e4m3_of(float x) {
    if (!(x == x)) return 0x7f;
    uint32_t sign = (x < 0.0f) ? 0x80u : 0u;
    float ax = fabsf(x);
    if (ax >= 448.0f) return (uint8_t)(sign | 0x7eu);
    if (ax < 0.0009765625f) return (uint8_t)sign;
    uint32_t bits = __float_as_uint(ax);
    int exp = (int)((bits >> 23) & 0xffu) - 127 + 7;
    uint32_t mant = bits & 0x7fffffu;
    if (exp <= 0) {
        int shift = 1 - exp + 20;
        uint32_t full = 0x800000u | mant;
        uint32_t m3 = (full + (1u << (shift - 1)) - 1u + ((full >> shift) & 1u)) >> shift;
        if (m3 >= 8u) return (uint8_t)(sign | 8u);
        return (uint8_t)(sign | m3);
    }
    uint32_t qm = (mant + 0x7ffffu + ((mant >> 20) & 1u)) >> 20;
    if (qm >= 8u) { qm = 0; ++exp; }
    if (exp > 15 || (exp == 15 && qm >= 7)) return (uint8_t)(sign | 0x7eu);
    return (uint8_t)(sign | ((uint32_t)exp << 3) | qm);
}

__device__ __forceinline__ float e4m3_val(uint8_t c) {
    uint32_t s = (c & 0x80u) << 24;
    uint32_t e = (c >> 3) & 0xfu;
    uint32_t m = c & 0x7u;
    if (e == 0) {
        if (m == 0) return __uint_as_float(s);
        float v = (float)m * 0.001953125f;
        return s ? -v : v;
    }
    if (e == 15 && m == 7) return __uint_as_float(0x7fc00000u);
    uint32_t fbits = s | ((e + 120u) << 23) | (m << 20);
    return __uint_as_float(fbits);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float block_sum(float x, float* part) {
    x = warp_sum(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
    for (int k = 0; k < (int)blockDim.x / 32; ++k) s += part[k];
    __syncthreads();
    return s;
}

__device__ __forceinline__ float block_max(float x, float* part) {
    x = warp_max(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float m = part[0];
    for (int k = 1; k < (int)blockDim.x / 32; ++k) m = fmaxf(m, part[k]);
    __syncthreads();
    return m;
}

struct Q81Block {
    uint16_t d;
    uint16_t s;
    int8_t qs[32];
};

__device__ __forceinline__ float q8_1_finite(float v) {
    return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v;
}

__device__ __forceinline__ float q8_1_div(float a, float b) {
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ void q8_1_put_warp(Q81Block* q8, int idx, float xi) {
    const int lane = idx & 31;
    float amax = fabsf(xi);
    float sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    float d = q8_1_finite(q8_1_div(amax, 127.0f));
    int q = 0;
    if (amax != 0.0f) {
        float qf = roundf(q8_1_div(xi, d));
        q = (int)(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
    }
    int bi = idx >> 5;
    q8[bi].qs[lane] = (int8_t)q;
    if (lane == 0) {
        q8[bi].d = f32_to_f16(d);
        q8[bi].s = f32_to_f16(q8_1_finite(sum));
    }
}

__device__ __forceinline__ int ld_i32_b2(const void* p, int i32) {
    const uint16_t* u = (const uint16_t*)p + 2 * i32;
    return (int)((uint32_t)u[0] | ((uint32_t)u[1] << 16));
}

__device__ __forceinline__ int ld_i32_b1(const void* p, int i32) {
    const uint8_t* u = (const uint8_t*)p + 4 * i32;
    return (int)((uint32_t)u[0] | ((uint32_t)u[1] << 8) | ((uint32_t)u[2] << 16) | ((uint32_t)u[3] << 24));
}

__device__ __forceinline__ int ld_i32_b4(const void* p, int i32) {
    return ((const int*)p)[i32];
}

__device__ __forceinline__ int2 table16_lookup(const int8_t* table, int q4) {
    const uint32_t* t32 = (const uint32_t*)table;
    uint32_t tmp[2];
    uint32_t sel = 0x32103210u | (((uint32_t)q4 & 0x88888888u) >> 1);
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        uint32_t sh = 16u * i;
        uint32_t lo = __byte_perm(t32[0], t32[1], (uint32_t)q4 >> sh);
        uint32_t hi = __byte_perm(t32[2], t32[3], (uint32_t)q4 >> sh);
        tmp[i] = __byte_perm(lo, hi, sel >> sh);
    }
    return make_int2((int)__byte_perm(tmp[0], tmp[1], 0x6420), (int)__byte_perm(tmp[0], tmp[1], 0x7531));
}

// Per-block dot products over Q8_1 (matches llama.cpp / ggml-cuda / PolyStrata bit-for-bit)
__device__ __forceinline__ float dot_q8_0_q8_1_call(const void* vb, const Q81Block* y, int kbx, int iqs) {
    const uint8_t* b = (const uint8_t*)vb + (size_t)kbx * 34;
    float dw = f16_to_f32(*(const uint16_t*)b);
    float dy = f16_to_f32(y[kbx].d);
    const int* q8 = (const int*)y[kbx].qs;
    int sumi = __dp4a(ld_i32_b2(b + 2, iqs), q8[iqs], 0);
    sumi = __dp4a(ld_i32_b2(b + 2, iqs + 1), q8[iqs + 1], sumi);
    return dw * dy * (float)sumi;
}

__device__ __forceinline__ float dot_q4_0_q8_1_call(const void* vb, const Q81Block* y, int kbx, int iqs) {
    const uint8_t* b = (const uint8_t*)vb + (size_t)kbx * 18;
    float dw = f16_to_f32(*(const uint16_t*)b);
    float dy = f16_to_f32(y[kbx].d);
    const int* q8 = (const int*)y[kbx].qs;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        int v = ld_i32_b2(b + 2, iqs + i);
        uint32_t lo = ((uint32_t)(v >> 0) & 0x0f0f0f0fu) ^ 0x08080808u;
        uint32_t hi = ((uint32_t)(v >> 4) & 0x0f0f0f0fu) ^ 0x08080808u;
        int c0 = (int)(lo | ((lo & 0x08080808u) * 0x1eu));
        int c1 = (int)(hi | ((hi & 0x08080808u) * 0x1eu));
        sumi = __dp4a(c0, q8[iqs + i], sumi);
        sumi = __dp4a(c1, q8[iqs + i + 4], sumi);
    }
    return dw * dy * (float)sumi;
}

__device__ __forceinline__ float dot_q5_0_q8_1_call(const void* vb, const Q81Block* y, int kbx, int iqs) {
    const uint8_t* b = (const uint8_t*)vb + (size_t)kbx * 22;
    float dw = f16_to_f32(*(const uint16_t*)b);
    float dy = f16_to_f32(y[kbx].d);
    const int* q8 = (const int*)y[kbx].qs;
    int sumi = 0, sumu = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        int vl = ld_i32_b2(b + 6, iqs + i);
        int vh = ld_i32_b2(b + 2, 0) >> (4 * (iqs + i));
        int u0 = q8[iqs + i], u1 = q8[iqs + i + 4];
        int vi0 = (vl & 0x0f0f0f0f) | ((vh << 4) & 0x10) | ((vh << 11) & 0x1000) | ((vh << 18) & 0x100000) | ((vh << 25) & 0x10000000);
        int vi1 = ((vl >> 4) & 0x0f0f0f0f) | ((vh >> 12) & 0x10) | ((vh >> 5) & 0x1000) | ((vh << 2) & 0x100000) | ((vh << 9) & 0x10000000);
        sumi = __dp4a(vi0, u0, sumi);
        sumi = __dp4a(vi1, u1, sumi);
        sumu = __dp4a(0x01010101, u1, __dp4a(0x01010101, u0, sumu));
    }
    return dw * dy * (float)(sumi - 16 * sumu);
}

__device__ __forceinline__ float dot_iq4_nl_q8_1_call(const void* vb, const Q81Block* y, int kbx, int iqs) {
    const uint8_t* b = (const uint8_t*)vb + (size_t)kbx * 18;
    float dw = f16_to_f32(*(const uint16_t*)b);
    float dy = f16_to_f32(y[kbx].d);
    const int* q8 = (const int*)y[kbx].qs;
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        int2 v = table16_lookup(c_kvalues_iq4nl, ld_i32_b2(b + 2, iqs + l));
        sumi = __dp4a(v.x, q8[iqs + l], sumi);
        sumi = __dp4a(v.y, q8[iqs + l + 4], sumi);
    }
    return dw * dy * (float)sumi;
}

__device__ __forceinline__ float dot_mxfp4_q8_1_call(const void* vb, const Q81Block* y, int kbx, int iqs) {
    const uint8_t* b = (const uint8_t*)vb + (size_t)kbx * 17;
    float dw = e8m0_to_f32_half(b[0]);
    float dy = f16_to_f32(y[kbx].d);
    const int* q8 = (const int*)y[kbx].qs;
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        int2 v = table16_lookup(c_kvalues_fp4, ld_i32_b1(b + 1, iqs + l));
        sumi = __dp4a(v.x, q8[iqs + l], sumi);
        sumi = __dp4a(v.y, q8[iqs + l + 4], sumi);
    }
    return dw * dy * (float)sumi;
}

__device__ __forceinline__ float dot_iq3_s_q8_1_call(const void* vb, const Q81Block* y, int kbx, int iqs) {
    const uint8_t* b = (const uint8_t*)vb + (size_t)kbx * 110;
    const uint8_t* qs_base = b + 2;
    const uint8_t* qh_base = b + 66;
    const uint8_t* sg_base = b + 74;
    const uint8_t* sc_base = b + 106;
    int ib32 = iqs >> 1;
    int2 qs_packed = make_int2(ld_i32_b2(qs_base, iqs), ld_i32_b2(qs_base, iqs + 1));
    const uint8_t* qs = (const uint8_t*)&qs_packed;
    int qh = qh_base[ib32];
    int sg32 = ld_i32_b2(sg_base, ib32);
    const uint8_t* sg = (const uint8_t*)&sg32;
    const int* q8 = (const int*)y[kbx * 8 + ib32].qs;
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        uint32_t g0 = __ldg(&d_iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)]);
        uint32_t g1 = __ldg(&d_iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
        uint8_t sb = sg[l0 >> 1];
        int s0 = __vcmpne4(((sb & 0x03u) << 7) | ((sb & 0x0cu) << 21), 0u);
        int s1 = __vcmpne4(((sb & 0x30u) << 3) | ((sb & 0xc0u) << 17), 0u);
        int gl = __vsub4((int)g0 ^ s0, s0);
        int gh = __vsub4((int)g1 ^ s1, s1);
        sumi = __dp4a(gl, q8[l0 + 0], sumi);
        sumi = __dp4a(gh, q8[l0 + 1], sumi);
    }
    int ls = (sc_base[iqs >> 2] >> ((iqs << 1) & 4)) & 0xF;
    sumi *= 1 + 2 * ls;
    float d = f16_to_f32(*(const uint16_t*)b) * f16_to_f32(y[kbx * 8 + ib32].d);
    return d * (float)sumi;
}

__device__ __forceinline__ float dot_iq2_s_q8_1_call(const void* vb, const Q81Block* y, int kbx, int iqs) {
    const uint8_t* b = (const uint8_t*)vb + (size_t)kbx * 82;
    const uint8_t* qs_base = b + 2;
    const uint8_t* sg_base = b + 34;
    const uint8_t* qh_base = b + 66;
    const uint8_t* sc_base = b + 74;
    int ib32 = iqs >> 1;
    int qp = ld_i32_b2(qs_base, ib32);
    const uint8_t* qs = (const uint8_t*)&qp;
    int qh = qh_base[ib32];
    int sg32 = ld_i32_b2(sg_base, ib32);
    const uint8_t* sg = (const uint8_t*)&sg32;
    const int* q8 = (const int*)y[kbx * 8 + ib32].qs;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
uint64_t gv = __ldg(&d_iq2s_grid[qs[l0 >> 1] | ((qh << (8 - l0)) & 0x300)]);
        const int* gp = (const int*)&gv;
        uint8_t sb = sg[l0 >> 1];
        int s0 = __vcmpne4(((sb & 0x03u) << 7) | ((sb & 0x0cu) << 21), 0u);
        int s1 = __vcmpne4(((sb & 0x30u) << 3) | ((sb & 0xc0u) << 17), 0u);
        int gl = __vsub4(gp[0] ^ s0, s0);
        int gh = __vsub4(gp[1] ^ s1, s1);
        if (l0 < 4) {
            sumi0 = __dp4a(gl, q8[l0 + 0], sumi0);
            sumi0 = __dp4a(gh, q8[l0 + 1], sumi0);
        } else {
            sumi1 = __dp4a(gl, q8[l0 + 0], sumi1);
            sumi1 = __dp4a(gh, q8[l0 + 1], sumi1);
        }
    }
    int ls0 = sc_base[ib32] & 0xF;
    int ls1 = sc_base[ib32] >> 4;
    int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    float d = f16_to_f32(*(const uint16_t*)b) * f16_to_f32(y[kbx * 8 + ib32].d);
    return d * (float)sumi;
}

__device__ __forceinline__ float dot_q5_k_q8_1_call(const void* vb, const Q81Block* y, int kbx, int iqs) {
    const uint8_t* b = (const uint8_t*)vb + (size_t)kbx * 176;
    float dw = f16_to_f32(*(const uint16_t*)b);
    float dm = f16_to_f32(*(const uint16_t*)(b + 2));
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int w = (iqs / 2) % 4;
    const int* ql = (const int*)(b + 48 + 16 * bq8_offset + 4 * w);
    const int* qh = (const int*)(b + 16 + 4 * w);
    int vl0 = ql[0], vl1 = ql[4];
    int vh0 = qh[0] >> bq8_offset, vh1 = qh[4] >> bq8_offset;
    const uint16_t* sc16 = (const uint16_t*)(b + 4);
    int j = bq8_offset / 2, jm = j & 1;
    uint32_t s0 = sc16[jm], s2 = sc16[jm + 2], s4 = sc16[jm + 4];
    uint32_t hi = (uint32_t)-(int32_t)(j >= 2);
    uint16_t aux[2];
    aux[0] = (uint16_t)(((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    aux[1] = (uint16_t)(((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
    const uint8_t* sc = (const uint8_t*)aux;
    const uint8_t* mn = sc + 2;
    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Q81Block* yi = y + kbx * 8 + bq8_offset + i;
        float d8 = f16_to_f32(yi->d);
        const int* q8 = (const int*)yi->qs + w;
        int u0 = q8[0], u1 = q8[4];
        int v0 = ((vl0 >> (4 * i)) & 0x0f0f0f0f) | (((vh0 >> i) << 4) & 0x10101010);
        int v1 = ((vl1 >> (4 * i)) & 0x0f0f0f0f) | (((vh1 >> i) << 4) & 0x10101010);
        int dot1 = __dp4a(v0, u0, __dp4a(v1, u1, 0));
        int dot2 = __dp4a(0x01010101, u0, __dp4a(0x01010101, u1, 0));
        sumf_d += d8 * (float)(dot1 * sc[i]);
        sumf_m += d8 * (float)(dot2 * mn[i]);
    }
    return dw * sumf_d - dm * sumf_m;
}

__device__ __forceinline__ float dot_q6_k_q8_1_call(const void* vb, const Q81Block* y, int kbx, int iqs) {
    const uint8_t* b = (const uint8_t*)vb + (size_t)kbx * 210;
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    int vl = ld_i32_b2(b + 0, iqs);
    int vh = ld_i32_b2(b + 128, 8 * (iqs / 16) + (iqs % 8)) >> vh_shift;
    const int8_t* scales = (const int8_t*)(b + 192 + scale_offset);
    float dw = f16_to_f32(*(const uint16_t*)(b + 208));
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Q81Block* yi = y + kbx * 8 + bq8_offset + 2 * i;
        float d8 = f16_to_f32(yi->d);
        int u = ((const int*)yi->qs)[iqs & 7];
        int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        int vi = __vsubss4(vil | vih, 0x20202020);
        sumf += d8 * (float)(__dp4a(vi, u, 0) * (int)scales[4 * i]);
    }
    return dw * sumf;
}
"#;

    pub const CUDA_KERNEL_MMVQ: &str = r#"
// ---- Activation Quantization, SiTU, Dequant, MMVQ (1..8 cols), Mixed MMVQ, Grouped Slot MoE ----

extern "C" __global__ void quantize_q8_1_kernel(const float* __restrict__ x, Q81Block* __restrict__ y, int n_in, int rows) {
    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int warps = (int)blockDim.x >> 5;
    int n_blk = n_in >> 5;
    int r = (int)blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + (size_t)r * n_in;
    Q81Block* yr = y + (size_t)r * n_blk;
    for (int bi = warp; bi < n_blk; bi += warps) {
        q8_1_put_warp(yr, bi * 32 + lane, xr[bi * 32 + lane]);
    }
}

extern "C" __global__ void rms_norm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                           float* __restrict__ y, Q81Block* __restrict__ q8,
                                           int n, int rows, float eps) {
    __shared__ float part[32];
    int r = (int)blockIdx.x;
    if (r >= rows) return;
    int tid = (int)threadIdx.x;
    const float* xr = x + (size_t)r * n;
    float* yr = y + (size_t)r * n;
    float ss = 0.0f;
    for (int i = tid; i < n; i += (int)blockDim.x) {
        float v = xr[i];
        ss += v * v;
    }
    float sc = rsqrtf(block_sum(ss, part) / (float)n + eps);
    Q81Block* qr = q8 ? (q8 + (size_t)r * (n >> 5)) : nullptr;
    for (int i = tid; i < n; i += (int)blockDim.x) {
        float v = xr[i] * sc * (w ? w[i] : 1.0f);
        if (yr) yr[i] = v;
        if (qr) q8_1_put_warp(qr, i, v);
    }
}

extern "C" __global__ void situ_rows_kernel(const float* __restrict__ gu, float* __restrict__ out,
                                            Q81Block* __restrict__ q8, int n, int rows, float beta, float lb) {
    int r = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (r >= rows) return;
    const float* row = gu + (size_t)r * (2 * n);
    float* yr = out ? (out + (size_t)r * n) : nullptr;
    Q81Block* qr = q8 ? (q8 + (size_t)r * (n >> 5)) : nullptr;
    for (int i = tid; i < n; i += (int)blockDim.x) {
        float g = row[i];
        float u = row[n + i];
        float sig = 1.0f / (1.0f + expf(-g));
        float ga = beta * tanhf(g / beta) * sig;
        float ua = lb * tanhf(u / lb);
        float v = ga * ua;
        if (yr) yr[i] = v;
        if (qr) q8_1_put_warp(qr, i, v);
    }
}

extern "C" __global__ void moe_gather_f16_kernel(
    const float* __restrict__ x, const int32_t* __restrict__ ridx,
    uint16_t* __restrict__ out_f16, int n_in, int k_rows) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)k_rows * n_in) return;
    int r = (int)(idx / n_in);
    int c = (int)(idx - (size_t)r * n_in);
    out_f16[idx] = f32_to_f16(x[(size_t)ridx[r] * n_in + c]);
}

extern "C" __global__ void stager_wait_kernel(volatile const unsigned long long* flag, unsigned long long until) {
    if (threadIdx.x == 0) {
        while (*flag < until) { __nanosleep(256); }
    }
}

extern "C" __global__ void moe_gather_q8_kernel(
    const uint8_t* __restrict__ x, const int32_t* __restrict__ ridx,
    uint8_t* __restrict__ out, int rb, int k_rows) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)k_rows * rb) return;
    int r = (int)(idx / rb);
    int c = (int)(idx - (size_t)r * rb);
    out[idx] = x[(size_t)ridx[r] * rb + c];
}

extern "C" __global__ void situ_to_f16_kernel(
    const float* __restrict__ gu, uint16_t* __restrict__ out_f16,
    int n_ff, int k_rows, float beta, float lb) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)k_rows * n_ff) return;
    int r = (int)(idx / n_ff);
    int c = (int)(idx - (size_t)r * n_ff);
    const float* row = gu + (size_t)r * (2 * n_ff);
    float g = row[c], u = row[n_ff + c];
    float ga = beta * tanhf(g / beta) / (1.0f + expf(-g));
    out_f16[idx] = f32_to_f16(ga * (lb * tanhf(u / lb)));
}

extern "C" __global__ void moe_scatter_add_kernel(
    const float* __restrict__ dn, const int32_t* __restrict__ ridx,
    const float* __restrict__ wts, float* __restrict__ delta, int n_embd, int k_rows) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)k_rows * n_embd) return;
    int r = (int)(idx / n_embd);
    int c = (int)(idx - (size_t)r * n_embd);
    delta[(size_t)ridx[r] * n_embd + c] += wts[r] * dn[idx];
}

extern "C" __global__ void f32_to_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = f32_to_f16(x[i]);
}

extern "C" __global__ void dequant_to_f16_kernel(const void* __restrict__ w, uint16_t* __restrict__ out,
                                                 int ty, int n_in, int n_out) {
    int row = (int)blockIdx.x;
    if (row >= n_out) return;
    int tid = (int)threadIdx.x;
    uint16_t* dst = out + (size_t)row * n_in;
    if (ty == 0) {
        const float* src = (const float*)w + (size_t)row * n_in;
        for (int i = tid; i < n_in; i += blockDim.x) dst[i] = f32_to_f16(src[i]);
    } else if (ty == 30) {
        const uint16_t* src = (const uint16_t*)w + (size_t)row * n_in;
        for (int i = tid; i < n_in; i += blockDim.x) dst[i] = f32_to_f16(bf16_to_f32(src[i]));
    } else if (ty == 8) {
        int nb = n_in >> 5;
        const uint8_t* src = (const uint8_t*)w + (size_t)row * nb * 34;
        for (int i = tid; i < n_in; i += blockDim.x) {
            int ib = i >> 5, j = i & 31;
            const uint8_t* b = src + (size_t)ib * 34;
            dst[i] = f32_to_f16(f16_to_f32(*(const uint16_t*)b) * (float)(int8_t)b[2 + j]);
        }
    } else if (ty == 6) {
        int nb = n_in >> 5;
        const uint8_t* src = (const uint8_t*)w + (size_t)row * nb * 22;
        for (int i = tid; i < n_in; i += blockDim.x) {
            int ib = i >> 5, j = i & 31;
            const uint8_t* b = src + (size_t)ib * 22;
            uint32_t qh = (uint32_t)ld_i32_b2(b + 2, 0);
            int q = (j < 16) ? ((b[6 + j] & 0xF) | (int)(((qh >> j) & 1u) << 4))
                             : ((b[6 + j - 16] >> 4) | (int)(((qh >> j) & 1u) << 4));
            dst[i] = f32_to_f16(f16_to_f32(*(const uint16_t*)b) * (float)(q - 16));
        }
    } else if (ty == 2 || ty == 20) {
        int nb = n_in >> 5;
        const uint8_t* src = (const uint8_t*)w + (size_t)row * nb * 18;
        for (int i = tid; i < n_in; i += blockDim.x) {
            int ib = i >> 5, j = i & 31;
            const uint8_t* b = src + (size_t)ib * 18;
            int idx = (j < 16) ? (b[2 + j] & 0xF) : (b[2 + j - 16] >> 4);
            float qv = (ty == 2) ? (float)(idx - 8) : (float)c_kvalues_iq4nl[idx];
            dst[i] = f32_to_f16(f16_to_f32(*(const uint16_t*)b) * qv);
        }
    } else if (ty == 39) {
        int nb = n_in >> 5;
        const uint8_t* src = (const uint8_t*)w + (size_t)row * nb * 17;
        for (int i = tid; i < n_in; i += blockDim.x) {
            int ib = i >> 5, j = i & 31;
            const uint8_t* b = src + (size_t)ib * 17;
            int idx = (j < 16) ? (b[1 + j] & 0xF) : (b[1 + j - 16] >> 4);
            dst[i] = f32_to_f16(e8m0_to_f32_half(b[0]) * (float)c_kvalues_fp4[idx]);
        }
    } else if (ty == 21) {
        int nb = n_in >> 8;
        const uint8_t* src = (const uint8_t*)w + (size_t)row * nb * 110;
        for (int i = tid; i < n_in; i += blockDim.x) {
            int ib = i >> 8, r = i & 255;
            const uint8_t* b = src + (size_t)ib * 110;
            int ib32 = r >> 5, rr = r & 31, l = rr >> 3, k = rr & 7;
            int ls = (b[106 + (ib32 >> 1)] >> ((ib32 & 1) * 4)) & 0xF;
            uint8_t qhv = b[66 + ib32];
            int idx = (int)b[2 + 8 * ib32 + 2 * l + (k >> 2)] | (((int)qhv << (8 - (2 * l + (k >> 2)))) & 256);
            uint32_t g = __ldg(&d_iq3s_grid[idx]);
            float mag = (float)((g >> (8 * (k & 3))) & 0xFF);
            if ((b[74 + 4 * ib32 + l] >> k) & 1) mag = -mag;
            dst[i] = f32_to_f16(f16_to_f32(*(const uint16_t*)b) * (float)(1 + 2 * ls) * mag);
        }
    } else if (ty == 14) {
        int nb = n_in >> 8;
        const uint8_t* src = (const uint8_t*)w + (size_t)row * nb * 210;
        for (int i = tid; i < n_in; i += blockDim.x) {
            int ib = i >> 8, r = i & 255;
            const uint8_t* b = src + (size_t)ib * 210;
            int j = r >> 7, rr = r & 127;
            int quad = rr >> 5, l = rr & 31;
            const uint8_t* ql = b + j * 64;
            const uint8_t* qh = b + 128 + j * 32;
            const int8_t* sc = (const int8_t*)(b + 192 + j * 8);
            int is = (l >> 4) + 2 * quad;
            int qv = (quad == 0) ? ((ql[l] & 0xF) | ((qh[l] & 3) << 4))
                   : (quad == 1) ? ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4))
                   : (quad == 2) ? ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4))
                                 : ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4));
            dst[i] = f32_to_f16(f16_to_f32(*(const uint16_t*)(b + 208)) * (float)sc[is] * (float)(qv - 32));
        }
    }
}

__device__ __forceinline__ size_t type_row_bytes_dev(int ty, int n_in) {
    if (ty == 0) return (size_t)n_in * 4;
    if (ty == 1 || ty == 30) return (size_t)n_in * 2;
    if (ty == 8) return (size_t)(n_in >> 5) * 34;
    if (ty == 6) return (size_t)(n_in >> 5) * 22;
    if (ty == 2 || ty == 20) return (size_t)(n_in >> 5) * 18;
    if (ty == 39) return (size_t)(n_in >> 5) * 17;
    if (ty == 21) return (size_t)(n_in >> 8) * 110;
    if (ty == 22) return (size_t)(n_in >> 8) * 82;
    if (ty == 13) return (size_t)(n_in >> 8) * 176;
    if (ty == 14) return (size_t)(n_in >> 8) * 210;
    return 0;
}

template <int NCOLS>
__device__ __forceinline__ void mmvq_compute_row_t(
    int ty, const void* __restrict__ w_row, const void* __restrict__ x_act,
    int n_in, float acc[NCOLS], const uint32_t* __restrict__ iq3s_tbl) {
    const int lane = (int)threadIdx.x & 31;
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

    if (ty == 0 || ty == 30) {
        const float* xf = (const float*)x_act;
        for (int i = lane; i < n_in; i += 32) {
            float wv = (ty == 0) ? ((const float*)w_row)[i] : bf16_to_f32(((const uint16_t*)w_row)[i]);
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) acc[c] += wv * xf[(size_t)c * n_in + i];
        }
        return;
    }

    const Q81Block* x_q8 = (const Q81Block*)x_act;
    const int x_stride_b = n_in >> 5;

    if (ty == 8) {
        int nb = n_in >> 5;
        for (int t = lane; t < nb * 4; t += 32) {
            int kbx = t >> 2, iqs = (t & 3) * 2;
            const uint8_t* b = (const uint8_t*)w_row + (size_t)kbx * 34;
            float dw = f16_to_f32(*(const uint16_t*)b);
            int w0 = ld_i32_b2(b + 2, iqs);
            int w1 = ld_i32_b2(b + 2, iqs + 1);
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                const Q81Block* yc = x_q8 + (size_t)c * x_stride_b + kbx;
                const int* q8 = (const int*)yc->qs;
                int sumi = __dp4a(w1, q8[iqs + 1], __dp4a(w0, q8[iqs], 0));
                acc[c] += dw * f16_to_f32(yc->d) * (float)sumi;
            }
        }
    } else if (ty == 6) {
        int nb = n_in >> 5;
        for (int t = lane; t < nb * 2; t += 32) {
            int kbx = t >> 1, iqs = (t & 1) * 2;
            const uint8_t* b = (const uint8_t*)w_row + (size_t)kbx * 22;
            float dw = f16_to_f32(*(const uint16_t*)b);
            int qh_raw = ld_i32_b2(b + 2, 0);
            int vl0 = ld_i32_b2(b + 6, iqs);
            int vh0 = qh_raw >> (4 * iqs);
            int vi0_0 = __vsub4((vl0 & 0x0f0f0f0f) | ((vh0 << 4) & 0x10) | ((vh0 << 11) & 0x1000) | ((vh0 << 18) & 0x100000) | ((vh0 << 25) & 0x10000000), 0x10101010);
            int vi1_0 = __vsub4(((vl0 >> 4) & 0x0f0f0f0f) | ((vh0 >> 12) & 0x10) | ((vh0 >> 5) & 0x1000) | ((vh0 << 2) & 0x100000) | ((vh0 << 9) & 0x10000000), 0x10101010);
            int vl1 = ld_i32_b2(b + 6, iqs + 1);
            int vh1 = qh_raw >> (4 * (iqs + 1));
            int vi0_1 = __vsub4((vl1 & 0x0f0f0f0f) | ((vh1 << 4) & 0x10) | ((vh1 << 11) & 0x1000) | ((vh1 << 18) & 0x100000) | ((vh1 << 25) & 0x10000000), 0x10101010);
            int vi1_1 = __vsub4(((vl1 >> 4) & 0x0f0f0f0f) | ((vh1 >> 12) & 0x10) | ((vh1 >> 5) & 0x1000) | ((vh1 << 2) & 0x100000) | ((vh1 << 9) & 0x10000000), 0x10101010);
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                const Q81Block* yc = x_q8 + (size_t)c * x_stride_b + kbx;
                const int* q8 = (const int*)yc->qs;
                int sumi = __dp4a(vi0_0, q8[iqs], 0);
                sumi = __dp4a(vi1_0, q8[iqs + 4], sumi);
                sumi = __dp4a(vi0_1, q8[iqs + 1], sumi);
                sumi = __dp4a(vi1_1, q8[iqs + 5], sumi);
                acc[c] += dw * f16_to_f32(yc->d) * (float)sumi;
            }
        }
    } else if (ty == 2) {
        int nb = n_in >> 5;
        for (int t = lane; t < nb * 2; t += 32) {
            int kbx = t >> 1, iqs = (t & 1) * 2;
            const uint8_t* b = (const uint8_t*)w_row + (size_t)kbx * 18;
            float dw = f16_to_f32(*(const uint16_t*)b);
            int v0 = ld_i32_b2(b + 2, iqs);
            int v1 = ld_i32_b2(b + 2, iqs + 1);
            int c0_0 = __vsub4(v0 & 0x0f0f0f0f, 0x08080808);
            int c1_0 = __vsub4((v0 >> 4) & 0x0f0f0f0f, 0x08080808);
            int c0_1 = __vsub4(v1 & 0x0f0f0f0f, 0x08080808);
            int c1_1 = __vsub4((v1 >> 4) & 0x0f0f0f0f, 0x08080808);
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                const Q81Block* yc = x_q8 + (size_t)c * x_stride_b + kbx;
                const int* q8 = (const int*)yc->qs;
                int sumi = __dp4a(c0_0, q8[iqs], 0);
                sumi = __dp4a(c1_0, q8[iqs + 4], sumi);
                sumi = __dp4a(c0_1, q8[iqs + 1], sumi);
                sumi = __dp4a(c1_1, q8[iqs + 5], sumi);
                acc[c] += dw * f16_to_f32(yc->d) * (float)sumi;
            }
        }
    } else if (ty == 20 || ty == 39) {
        int nb = n_in >> 5;
        int bsz = (ty == 20) ? 18 : 17;
        for (int t = lane; t < nb * 2; t += 32) {
            int kbx = t >> 1, iqs = (t & 1) * 2;
            const uint8_t* b = (const uint8_t*)w_row + (size_t)kbx * bsz;
            float dw = (ty == 20) ? f16_to_f32(*(const uint16_t*)b) : e8m0_to_f32_half(b[0]);
            int2 v0 = (ty == 20) ? table16_lookup(c_kvalues_iq4nl, ld_i32_b2(b + 2, iqs))
                                 : table16_lookup(c_kvalues_fp4, ld_i32_b1(b + 1, iqs));
            int2 v1 = (ty == 20) ? table16_lookup(c_kvalues_iq4nl, ld_i32_b2(b + 2, iqs + 1))
                                 : table16_lookup(c_kvalues_fp4, ld_i32_b1(b + 1, iqs + 1));
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                const Q81Block* yc = x_q8 + (size_t)c * x_stride_b + kbx;
                const int* q8 = (const int*)yc->qs;
                int sumi = __dp4a(v0.x, q8[iqs], 0);
                sumi = __dp4a(v0.y, q8[iqs + 4], sumi);
                sumi = __dp4a(v1.x, q8[iqs + 1], sumi);
                sumi = __dp4a(v1.y, q8[iqs + 5], sumi);
                acc[c] += dw * f16_to_f32(yc->d) * (float)sumi;
            }
        }
    } else if (ty == 21) {
        int nb = n_in >> 8;
        for (int t = lane; t < nb * 8; t += 32) {
            int kbx = t >> 3, iqs = (t & 7) * 2;
            const uint8_t* b = (const uint8_t*)w_row + (size_t)kbx * 110;
            int ib32 = iqs >> 1;
            int2 qs_packed = make_int2(ld_i32_b2(b + 2, iqs), ld_i32_b2(b + 2, iqs + 1));
            const uint8_t* qs = (const uint8_t*)&qs_packed;
            int qh = b[66 + ib32];
            int sg32 = ld_i32_b2(b + 74, ib32);
            const uint8_t* sg = (const uint8_t*)&sg32;
            int ls = (b[106 + (iqs >> 2)] >> ((iqs << 1) & 4)) & 0xF;
            float dw_ls = f16_to_f32(*(const uint16_t*)b) * (float)(1 + 2 * ls);
            int g_dec[8];
#pragma unroll
            for (int l0 = 0; l0 < 8; l0 += 2) {
                uint32_t g0 = iq3s_tbl[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
                uint32_t g1 = iq3s_tbl[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
                uint8_t sb = sg[l0 >> 1];
                int s0 = __vcmpne4(((sb & 0x03u) << 7) | ((sb & 0x0cu) << 21), 0u);
                int s1 = __vcmpne4(((sb & 0x30u) << 3) | ((sb & 0xc0u) << 17), 0u);
                g_dec[l0 + 0] = __vsub4((int)g0 ^ s0, s0);
                g_dec[l0 + 1] = __vsub4((int)g1 ^ s1, s1);
            }
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                const Q81Block* yc = x_q8 + (size_t)c * x_stride_b + kbx * 8 + ib32;
                const int* q8 = (const int*)yc->qs;
                int sumi = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) sumi = __dp4a(g_dec[k], q8[k], sumi);
                acc[c] += dw_ls * f16_to_f32(yc->d) * (float)sumi;
            }
        }
    } else if (ty == 22) {
        int nb = n_in >> 8;
        for (int t = lane; t < nb * 8; t += 32) {
            int kbx = t >> 3, iqs = (t & 7) * 2;
            const uint8_t* b = (const uint8_t*)w_row + (size_t)kbx * 82;
            int ib32 = iqs >> 1;
            int qp = ld_i32_b2(b + 2, ib32);
            const uint8_t* qs = (const uint8_t*)&qp;
            int qh = b[66 + ib32];
            int sg32 = ld_i32_b2(b + 34, ib32);
            const uint8_t* sg = (const uint8_t*)&sg32;
            int ls0 = b[74 + ib32] & 0xF;
            int ls1 = b[74 + ib32] >> 4;
            float dw = f16_to_f32(*(const uint16_t*)b);
            int g_dec[8];
#pragma unroll
            for (int l0 = 0; l0 < 8; l0 += 2) {
uint64_t gv = __ldg(&d_iq2s_grid[qs[l0 >> 1] | ((qh << (8 - l0)) & 0x300)]);
                const int* gp = (const int*)&gv;
                uint8_t sb = sg[l0 >> 1];
                int s0 = __vcmpne4(((sb & 0x03u) << 7) | ((sb & 0x0cu) << 21), 0u);
                int s1 = __vcmpne4(((sb & 0x30u) << 3) | ((sb & 0xc0u) << 17), 0u);
                g_dec[l0 + 0] = __vsub4(gp[0] ^ s0, s0);
                g_dec[l0 + 1] = __vsub4(gp[1] ^ s1, s1);
            }
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                const Q81Block* yc = x_q8 + (size_t)c * x_stride_b + kbx * 8 + ib32;
                const int* q8 = (const int*)yc->qs;
                int sumi0 = __dp4a(g_dec[0], q8[0], __dp4a(g_dec[1], q8[1], __dp4a(g_dec[2], q8[2], __dp4a(g_dec[3], q8[3], 0))));
                int sumi1 = __dp4a(g_dec[4], q8[4], __dp4a(g_dec[5], q8[5], __dp4a(g_dec[6], q8[6], __dp4a(g_dec[7], q8[7], 0))));
                int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
                acc[c] += dw * f16_to_f32(yc->d) * (float)sumi;
            }
        }
    } else if (ty == 13) {
        int nb = n_in >> 8;
        for (int t = lane; t < nb * 16; t += 32) {
            int kbx = t >> 4, iqs = (t & 15) * 2;
            const uint8_t* b = (const uint8_t*)w_row + (size_t)kbx * 176;
            float dw = f16_to_f32(*(const uint16_t*)b);
            float dm = f16_to_f32(*(const uint16_t*)(b + 2));
            const int bq8_offset = 2 * ((iqs / 2) / 4);
            const int w = (iqs / 2) % 4;
            const int* ql = (const int*)(b + 48 + 16 * bq8_offset + 4 * w);
            const int* qh = (const int*)(b + 16 + 4 * w);
            int vl0 = ql[0], vl1 = ql[4];
            int vh0 = qh[0] >> bq8_offset, vh1 = qh[4] >> bq8_offset;
            const uint16_t* sc16 = (const uint16_t*)(b + 4);
            int j = bq8_offset / 2, jm = j & 1;
            uint32_t s0 = sc16[jm], s2 = sc16[jm + 2], s4 = sc16[jm + 4];
            uint32_t hi = (uint32_t)-(int32_t)(j >= 2);
            uint16_t aux[2];
            aux[0] = (uint16_t)(((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
            aux[1] = (uint16_t)(((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
            const uint8_t* sc = (const uint8_t*)aux;
            const uint8_t* mn = sc + 2;
            int v0_0 = (vl0 & 0x0f0f0f0f) | ((vh0 << 4) & 0x10101010);
            int v1_0 = (vl1 & 0x0f0f0f0f) | ((vh1 << 4) & 0x10101010);
            int v0_1 = ((vl0 >> 4) & 0x0f0f0f0f) | (((vh0 >> 1) << 4) & 0x10101010);
            int v1_1 = ((vl1 >> 4) & 0x0f0f0f0f) | (((vh1 >> 1) << 4) & 0x10101010);
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                const Q81Block* ybase = x_q8 + (size_t)c * x_stride_b + kbx * 8 + bq8_offset;
                float d8_0 = f16_to_f32(ybase[0].d);
                const int* q8_0 = (const int*)ybase[0].qs + w;
                int u0_0 = q8_0[0], u1_0 = q8_0[4];
                int dot1_0 = __dp4a(v0_0, u0_0, __dp4a(v1_0, u1_0, 0));
                int dot2_0 = __dp4a(0x01010101, u0_0, __dp4a(0x01010101, u1_0, 0));
                float d8_1 = f16_to_f32(ybase[1].d);
                const int* q8_1 = (const int*)ybase[1].qs + w;
                int u0_1 = q8_1[0], u1_1 = q8_1[4];
                int dot1_1 = __dp4a(v0_1, u0_1, __dp4a(v1_1, u1_1, 0));
                int dot2_1 = __dp4a(0x01010101, u0_1, __dp4a(0x01010101, u1_1, 0));
                acc[c] += dw * (d8_0 * (float)(dot1_0 * sc[0]) + d8_1 * (float)(dot1_1 * sc[1]))
                        - dm * (d8_0 * (float)(dot2_0 * mn[0]) + d8_1 * (float)(dot2_1 * mn[1]));
            }
        }
    } else if (ty == 14) {
        int nb = n_in >> 8;
        for (int t = lane; t < nb * 32; t += 32) {
int kbx = t >> 5, iqs = t & 31;
            const uint8_t* b = (const uint8_t*)w_row + (size_t)kbx * 210;
            const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
            const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
            const int vh_shift = 2 * ((iqs % 16) / 8);
            int vl = ld_i32_b2(b + 0, iqs);
            int vh = ld_i32_b2(b + 128, 8 * (iqs / 16) + (iqs % 8)) >> vh_shift;
            const int8_t* scales = (const int8_t*)(b + 192 + scale_offset);
            float dw = f16_to_f32(*(const uint16_t*)(b + 208));
            int vi0 = __vsubss4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030), 0x20202020);
            int vi1 = __vsubss4(((vl >> 4) & 0x0f0f0f0f) | (vh & 0x30303030), 0x20202020);
            int sc0 = (int)scales[0], sc4 = (int)scales[4];
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                const Q81Block* y0 = x_q8 + (size_t)c * x_stride_b + kbx * 8 + bq8_offset;
                const Q81Block* y1 = y0 + 2;
                int u0 = ((const int*)y0->qs)[iqs & 7];
                int u1 = ((const int*)y1->qs)[iqs & 7];
                acc[c] += dw * (f16_to_f32(y0->d) * (float)(__dp4a(vi0, u0, 0) * sc0)
                              + f16_to_f32(y1->d) * (float)(__dp4a(vi1, u1, 0) * sc4));
            }
        }
    }
}

template <int NCOLS>
__device__ __forceinline__ void mmvq_finish_row_t(
    int ty, const void* w_row, const void* x_act, float* y, int n_in, int n_out, int row,
    const uint32_t* iq3s_tbl) {
    float acc[NCOLS];
    mmvq_compute_row_t<NCOLS>(ty, w_row, x_act, n_in, acc, iq3s_tbl);
    int lane = (int)threadIdx.x & 31;
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        float s = warp_sum(acc[c]);
        if (lane == 0) y[(size_t)c * n_out + row] = s;
    }
}

extern "C" __global__ void __launch_bounds__(128)
mmvq_kernel(int ty, const void* __restrict__ w, const void* __restrict__ x_act,
            float* __restrict__ y, int n_in, int n_out, int ncols) {
    __shared__ uint32_t s_iq3s[512];
    if (ty == 21) {
        for (int i = (int)threadIdx.x; i < 512; i += 128) s_iq3s[i] = __ldg(&d_iq3s_grid[i]);
        __syncthreads();
    }
    int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (row >= n_out) return;
    const uint8_t* w_row = (const uint8_t*)w + (size_t)row * type_row_bytes_dev(ty, n_in);
    const uint32_t* tbl = (ty == 21) ? s_iq3s : d_iq3s_grid;
    switch (ncols) {
        case 1: mmvq_finish_row_t<1>(ty, w_row, x_act, y, n_in, n_out, row, tbl); break;
        case 2: mmvq_finish_row_t<2>(ty, w_row, x_act, y, n_in, n_out, row, tbl); break;
        case 3: mmvq_finish_row_t<3>(ty, w_row, x_act, y, n_in, n_out, row, tbl); break;
        case 4: mmvq_finish_row_t<4>(ty, w_row, x_act, y, n_in, n_out, row, tbl); break;
        case 5: mmvq_finish_row_t<5>(ty, w_row, x_act, y, n_in, n_out, row, tbl); break;
        case 6: mmvq_finish_row_t<6>(ty, w_row, x_act, y, n_in, n_out, row, tbl); break;
        case 7: mmvq_finish_row_t<7>(ty, w_row, x_act, y, n_in, n_out, row, tbl); break;
        default: mmvq_finish_row_t<8>(ty, w_row, x_act, y, n_in, n_out, row, tbl); break;
    }
}

struct MixedMatDesc {
    uint64_t w[8];
    uint64_t y[8];
    int first[9];
    int ty[8];
    int count;
    int pad;
};

extern "C" __global__ void __launch_bounds__(128)
mmvq_mixed_kernel(MixedMatDesc d, const Q81Block* __restrict__ x_q8, int n_in, int ncols) {
    int gx = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (gx >= d.first[d.count]) return;
    int j = 0;
    while (j + 1 < d.count && gx >= d.first[j + 1]) ++j;
    int row = gx - d.first[j];
    int n_out = d.first[j + 1] - d.first[j];
    int ty = d.ty[j];
    const uint8_t* w_row = (const uint8_t*)(uintptr_t)d.w[j] + (size_t)row * type_row_bytes_dev(ty, n_in);
    float* y = (float*)(uintptr_t)d.y[j];
    switch (ncols) {
        case 1: mmvq_finish_row_t<1>(ty, w_row, x_q8, y, n_in, n_out, row, d_iq3s_grid); break;
        case 2: mmvq_finish_row_t<2>(ty, w_row, x_q8, y, n_in, n_out, row, d_iq3s_grid); break;
        case 3: mmvq_finish_row_t<3>(ty, w_row, x_q8, y, n_in, n_out, row, d_iq3s_grid); break;
        case 4: mmvq_finish_row_t<4>(ty, w_row, x_q8, y, n_in, n_out, row, d_iq3s_grid); break;
        case 5: mmvq_finish_row_t<5>(ty, w_row, x_q8, y, n_in, n_out, row, d_iq3s_grid); break;
        case 6: mmvq_finish_row_t<6>(ty, w_row, x_q8, y, n_in, n_out, row, d_iq3s_grid); break;
        case 7: mmvq_finish_row_t<7>(ty, w_row, x_q8, y, n_in, n_out, row, d_iq3s_grid); break;
        default: mmvq_finish_row_t<8>(ty, w_row, x_q8, y, n_in, n_out, row, d_iq3s_grid); break;
    }
}

__device__ __forceinline__ float q8_0_row_dot_c1(const uint8_t* __restrict__ w_row, const Q81Block* __restrict__ x_q8, int n_in) {
    int lane = (int)threadIdx.x & 31;
    int nb = n_in >> 5;
    float acc = 0.0f;
    for (int t = lane; t < nb * 2; t += 32) {
        int kbx = t >> 1, half_b = (t & 1) * 4;
        const uint8_t* b = w_row + (size_t)kbx * 34;
        float dw = f16_to_f32(*(const uint16_t*)b);
        const Q81Block* yc = x_q8 + kbx;
        const int* q8 = (const int*)yc->qs + half_b;
        const uint16_t* u = (const uint16_t*)(b + 2) + half_b * 2;
        int sumi = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int wv = (int)((uint32_t)u[2 * k] | ((uint32_t)u[2 * k + 1] << 16));
            sumi = __dp4a(wv, q8[k], sumi);
        }
        acc += dw * f16_to_f32(yc->d) * (float)sumi;
    }
    return warp_sum(acc);
}

extern "C" __global__ void __launch_bounds__(128)
mmvq_q8_0_c1_kernel(const void* __restrict__ w, const Q81Block* __restrict__ x_q8,
                    float* __restrict__ y, int n_in, int n_out) {
    int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (row >= n_out) return;
    const uint8_t* w_row = (const uint8_t*)w + (size_t)row * (size_t)(n_in >> 5) * 34;
    float s = q8_0_row_dot_c1(w_row, x_q8, n_in);
    if (((int)threadIdx.x & 31) == 0) y[row] = s;
}

extern "C" __global__ void __launch_bounds__(128)
mmvq_mixed_c1_kernel(MixedMatDesc d, const Q81Block* __restrict__ x_q8, int n_in) {
    int gx = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (gx >= d.first[d.count]) return;
    int j = 0;
    while (j + 1 < d.count && gx >= d.first[j + 1]) ++j;
    int row = gx - d.first[j];
    int ty = d.ty[j];
    const uint8_t* w_row = (const uint8_t*)(uintptr_t)d.w[j] + (size_t)row * type_row_bytes_dev(ty, n_in);
    float s;
    if (ty == 8) {
        s = q8_0_row_dot_c1(w_row, x_q8, n_in);
    } else {
        float acc[1];
        mmvq_compute_row_t<1>(ty, w_row, x_q8, n_in, acc, d_iq3s_grid);
        s = warp_sum(acc[0]);
    }
    if (((int)threadIdx.x & 31) == 0) ((float*)(uintptr_t)d.y[j])[row] = s;
}

extern "C" __global__ void __launch_bounds__(128)
moe_ids_mmvq_kernel(int ty, const uint64_t* __restrict__ slots, const int32_t* __restrict__ ids,
                    const Q81Block* __restrict__ x_q8, float* __restrict__ y,
                    int x_every, int count, int n_in, int n_out, int n_expert, int zero_miss) {
    int slot_idx = (int)blockIdx.y;
    if (slot_idx >= count) return;
    int eid = ids[slot_idx];
    const void* wp = (eid >= 0 && eid < n_expert) ? (const void*)(uintptr_t)slots[eid] : nullptr;
    int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    int lane = (int)threadIdx.x & 31;
    if (!wp) {
        if (zero_miss && row < n_out && lane == 0) y[(size_t)slot_idx * n_out + row] = 0.0f;
        return;
    }
    __shared__ uint32_t s_iq3s[512];
    if (ty == 21) {
        for (int i = (int)threadIdx.x; i < 512; i += 128) s_iq3s[i] = __ldg(&d_iq3s_grid[i]);
        __syncthreads();
    }
    if (row >= n_out) return;
    const Q81Block* xr = x_q8 + (size_t)(slot_idx / x_every) * (n_in >> 5);
    const uint8_t* w_row = (const uint8_t*)wp + (size_t)row * type_row_bytes_dev(ty, n_in);
    float acc[1];
    mmvq_compute_row_t<1>(ty, w_row, xr, n_in, acc, (ty == 21) ? s_iq3s : d_iq3s_grid);
    float s = warp_sum(acc[0]);
    if (lane == 0) y[(size_t)slot_idx * n_out + row] = s;
}

struct MoeGpuGroups {
    int32_t n_groups;
    int32_t eid[256];
    int32_t cnt[256];
    int32_t slot[256][8];
    int32_t row[256][8];
};

extern "C" __global__ void moe_group_gpu_kernel(
    const uint64_t* __restrict__ slots, const int32_t* __restrict__ ids,
    int x_every, int count, int n_expert, MoeGpuGroups* __restrict__ grp) {
    if (threadIdx.x != 0) return;
    int ng = 0;
    for (int s = 0; s < count; ++s) {
        int e = ids[s];
        if (e < 0 || e >= n_expert || slots[e] == 0) continue;
        int g = -1;
        for (int k = ng - 1; k >= 0; --k) {
            if (grp->eid[k] == e && grp->cnt[k] < 8) { g = k; break; }
        }
        if (g < 0 && ng < 256) {
            g = ng++;
            grp->eid[g] = e;
            grp->cnt[g] = 0;
        }
        if (g >= 0) {
            int c = grp->cnt[g];
            grp->slot[g][c] = s;
            grp->row[g][c] = s / x_every;
            grp->cnt[g] = c + 1;
        }
    }
    grp->n_groups = ng;
}

template <int NCOLS>
__device__ __forceinline__ void moe_grouped_finish_t(
    int ty, const void* __restrict__ w_row, const Q81Block* __restrict__ x_q8,
    float* __restrict__ y, int n_in, int n_out, int row,
    const int32_t* __restrict__ x_idx, const int32_t* __restrict__ y_idx,
    const uint32_t* __restrict__ iq3s_tbl) {
    const int lane = (int)threadIdx.x & 31;
    const int x_stride_b = n_in >> 5;
    float acc[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

    if (ty == 21) {
        int nb = n_in >> 8;
        for (int t = lane; t < nb * 8; t += 32) {
            int kbx = t >> 3, iqs = (t & 7) * 2;
            const uint8_t* b = (const uint8_t*)w_row + (size_t)kbx * 110;
            int ib32 = iqs >> 1;
            int2 qs_packed = make_int2(ld_i32_b2(b + 2, iqs), ld_i32_b2(b + 2, iqs + 1));
            const uint8_t* qs = (const uint8_t*)&qs_packed;
            int qh = b[66 + ib32];
            int sg32 = ld_i32_b2(b + 74, ib32);
            const uint8_t* sg = (const uint8_t*)&sg32;
            int ls = (b[106 + (iqs >> 2)] >> ((iqs << 1) & 4)) & 0xF;
            float dw_ls = f16_to_f32(*(const uint16_t*)b) * (float)(1 + 2 * ls);
            int g_dec[8];
#pragma unroll
            for (int l0 = 0; l0 < 8; l0 += 2) {
                uint32_t g0 = iq3s_tbl[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
                uint32_t g1 = iq3s_tbl[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
                uint8_t sb = sg[l0 >> 1];
                int s0 = __vcmpne4(((sb & 0x03u) << 7) | ((sb & 0x0cu) << 21), 0u);
                int s1 = __vcmpne4(((sb & 0x30u) << 3) | ((sb & 0xc0u) << 17), 0u);
                g_dec[l0 + 0] = __vsub4((int)g0 ^ s0, s0);
                g_dec[l0 + 1] = __vsub4((int)g1 ^ s1, s1);
            }
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                const Q81Block* yc = x_q8 + (size_t)x_idx[c] * x_stride_b + kbx * 8 + ib32;
                const int* q8 = (const int*)yc->qs;
                int sumi = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) sumi = __dp4a(g_dec[k], q8[k], sumi);
                acc[c] += dw_ls * f16_to_f32(yc->d) * (float)sumi;
            }
        }
    } else if (ty == 20 || ty == 39) {
        int nb = n_in >> 5;
        int bsz = (ty == 20) ? 18 : 17;
        for (int t = lane; t < nb * 2; t += 32) {
            int kbx = t >> 1, iqs = (t & 1) * 2;
            const uint8_t* b = (const uint8_t*)w_row + (size_t)kbx * bsz;
            float dw = (ty == 20) ? f16_to_f32(*(const uint16_t*)b) : e8m0_to_f32_half(b[0]);
            int2 v0 = (ty == 20) ? table16_lookup(c_kvalues_iq4nl, ld_i32_b2(b + 2, iqs))
                                 : table16_lookup(c_kvalues_fp4, ld_i32_b1(b + 1, iqs));
            int2 v1 = (ty == 20) ? table16_lookup(c_kvalues_iq4nl, ld_i32_b2(b + 2, iqs + 1))
                                 : table16_lookup(c_kvalues_fp4, ld_i32_b1(b + 1, iqs + 1));
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                const Q81Block* yc = x_q8 + (size_t)x_idx[c] * x_stride_b + kbx;
                const int* q8 = (const int*)yc->qs;
                int sumi = __dp4a(v0.x, q8[iqs], 0);
                sumi = __dp4a(v0.y, q8[iqs + 4], sumi);
                sumi = __dp4a(v1.x, q8[iqs + 1], sumi);
                sumi = __dp4a(v1.y, q8[iqs + 5], sumi);
                acc[c] += dw * f16_to_f32(yc->d) * (float)sumi;
            }
        }
    } else if (ty == 6) {
        int nb = n_in >> 5;
        for (int t = lane; t < nb * 2; t += 32) {
            int kbx = t >> 1, iqs = (t & 1) * 2;
            const uint8_t* b = (const uint8_t*)w_row + (size_t)kbx * 22;
            float dw = f16_to_f32(*(const uint16_t*)b);
            int qh_raw = ld_i32_b2(b + 2, 0);
            int vl0 = ld_i32_b2(b + 6, iqs);
            int vh0 = qh_raw >> (4 * iqs);
            int vi0_0 = __vsub4((vl0 & 0x0f0f0f0f) | ((vh0 << 4) & 0x10) | ((vh0 << 11) & 0x1000) | ((vh0 << 18) & 0x100000) | ((vh0 << 25) & 0x10000000), 0x10101010);
            int vi1_0 = __vsub4(((vl0 >> 4) & 0x0f0f0f0f) | ((vh0 >> 12) & 0x10) | ((vh0 >> 5) & 0x1000) | ((vh0 << 2) & 0x100000) | ((vh0 << 9) & 0x10000000), 0x10101010);
            int vl1 = ld_i32_b2(b + 6, iqs + 1);
            int vh1 = qh_raw >> (4 * (iqs + 1));
            int vi0_1 = __vsub4((vl1 & 0x0f0f0f0f) | ((vh1 << 4) & 0x10) | ((vh1 << 11) & 0x1000) | ((vh1 << 18) & 0x100000) | ((vh1 << 25) & 0x10000000), 0x10101010);
            int vi1_1 = __vsub4(((vl1 >> 4) & 0x0f0f0f0f) | ((vh1 >> 12) & 0x10) | ((vh1 >> 5) & 0x1000) | ((vh1 << 2) & 0x100000) | ((vh1 << 9) & 0x10000000), 0x10101010);
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                const Q81Block* yc = x_q8 + (size_t)x_idx[c] * x_stride_b + kbx;
                const int* q8 = (const int*)yc->qs;
                int sumi = __dp4a(vi0_0, q8[iqs], 0);
                sumi = __dp4a(vi1_0, q8[iqs + 4], sumi);
                sumi = __dp4a(vi0_1, q8[iqs + 1], sumi);
                sumi = __dp4a(vi1_1, q8[iqs + 5], sumi);
                acc[c] += dw * f16_to_f32(yc->d) * (float)sumi;
            }
        }
    } else {
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            float a1[1];
            mmvq_compute_row_t<1>(ty, w_row, x_q8 + (size_t)x_idx[c] * x_stride_b, n_in, a1, iq3s_tbl);
            acc[c] = a1[0];
        }
    }
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        float s = warp_sum(acc[c]);
        if (lane == 0) y[(size_t)y_idx[c] * n_out + row] = s;
    }
}

extern "C" __global__ void __launch_bounds__(128)
moe_grouped_mmvq_kernel(int ty, const uint64_t* __restrict__ slots, const MoeGpuGroups* __restrict__ grp,
                        const Q81Block* __restrict__ x_q8, float* __restrict__ y,
                        int n_in, int n_out, int is_down) {
    int g = (int)blockIdx.y;
    if (g >= grp->n_groups) return;
    __shared__ uint32_t s_iq3s[512];
    if (ty == 21) {
        for (int i = (int)threadIdx.x; i < 512; i += 128) s_iq3s[i] = __ldg(&d_iq3s_grid[i]);
        __syncthreads();
    }
    int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (row >= n_out) return;
    const uint8_t* w_row = (const uint8_t*)(uintptr_t)slots[grp->eid[g]] + (size_t)row * type_row_bytes_dev(ty, n_in);
    const int32_t* x_idx = is_down ? grp->slot[g] : grp->row[g];
    const int32_t* y_idx = grp->slot[g];
    const uint32_t* tbl = (ty == 21) ? s_iq3s : d_iq3s_grid;
    switch (grp->cnt[g]) {
        case 1: moe_grouped_finish_t<1>(ty, w_row, x_q8, y, n_in, n_out, row, x_idx, y_idx, tbl); break;
        case 2: moe_grouped_finish_t<2>(ty, w_row, x_q8, y, n_in, n_out, row, x_idx, y_idx, tbl); break;
        case 3: moe_grouped_finish_t<3>(ty, w_row, x_q8, y, n_in, n_out, row, x_idx, y_idx, tbl); break;
        case 4: moe_grouped_finish_t<4>(ty, w_row, x_q8, y, n_in, n_out, row, x_idx, y_idx, tbl); break;
        case 5: moe_grouped_finish_t<5>(ty, w_row, x_q8, y, n_in, n_out, row, x_idx, y_idx, tbl); break;
        case 6: moe_grouped_finish_t<6>(ty, w_row, x_q8, y, n_in, n_out, row, x_idx, y_idx, tbl); break;
        case 7: moe_grouped_finish_t<7>(ty, w_row, x_q8, y, n_in, n_out, row, x_idx, y_idx, tbl); break;
        default: moe_grouped_finish_t<8>(ty, w_row, x_q8, y, n_in, n_out, row, x_idx, y_idx, tbl); break;
    }
}

// ---- issue #11: fused int8 tensor-core MoE (port of the C++ reference's moe_fused_iq) ------------------
// Reference (reference/polystrata/engine/src/prefill/):
//   moe_fused_iq.cu:3-21    the arithmetic: w = d_w q, x = d_x a, sum w x = d_w d_x sum(q a), |sum| < 2^22, so the
//                          mma starts from C = 0x4B400000 (1.5 * 2^23) and as_float(D) - 1.5*2^23 is the dot
//   moe_fused_iq.cu:76-78,326-337,339-343   MAGIC / MAGICF, mma32 (mma.sync.m16n8k32.row.col.s32.s8.s8.s32), dotf
//   moe_fused_iq.cu:82-99   the work item: a warp holds 64 weight rows (32 features of gate/up) x 16 routed rows as
//                          4 m16 tiles x 2 n8 tiles, acc[4][2][4]; lane (g, lane&3) holds row g and row g+8 of each
//                          m tile and the two columns 2*(lane&3), +1
//   moe_fused_iq.cu:954-958 the fragments' lane geometry (A by ldmatrix over 16-byte rows)
//   moe_fused_iq.cu:1119-1147  put(): one 32-value sub-block per thread, int8 codes + per-32 scale into shared
//   moe_fused_iq.cu:1152-1298  the 64-value stage loop with the decoded weights double-buffered
//   moe_fused_iq.cu:1306-1372  gate/up epilogue: SiTU/SwiGLU in registers, per-32-feature amax over the 8 row lanes
//   moe_fused_iq.cu:1373-1390  down epilogue into the per-slot rows
//   moe_fused.cu:382-386    the int8 H requant (127/amax, __float2int_rn)
// Our contracts instead of the reference's: the activations are this engine's Q81Block (f16 d, f16 s, 32 int8 = 36
// bytes per 32 values, 4-byte aligned), read where they lie - 8 warps share them through L1, ~1.7x amplification -
// so no activation copy and no cp.async ring; the decoded weight tile keeps the reference's 80-byte row stride so
// its A fragments do come by ldmatrix. That is the one structural difference from moe_fused_iq.
#define FX_NT 256
#define FX_ROWS 128
#define FX_PICKS 64
#define FX_WLD 80
#define FX_MAGIC 0x4B400000
#define FX_MAGICF 12582912.0f
#define FX_WT_BYTES (FX_ROWS * FX_WLD)
#define FX_SMEM_BYTES (2 * FX_WT_BYTES + 2 * (2 * FX_ROWS) * 4 + 512 * 4)

__device__ __forceinline__ void fx_mma32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"((uint32_t) FX_MAGIC));
}

__device__ __forceinline__ float fx_dotf(int d) { return __int_as_float(d) - FX_MAGICF; }

// four 8 x 16-byte matrices: lane (g, t) gets bytes 4t..4t+3 of row g of each - an mma A fragment
// (moe_fused_iq.cu:355-361)
__device__ __forceinline__ void fx_ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p))
                 : "memory");
}

__device__ __forceinline__ void fx_pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }

// one 32-value sub-block of one weight row -> 8 int8x4 words in natural order (word k = values 4k..4k+3) and its
// d_w.  The per-format unpack is this engine's own (mmvq_compute_row_t ty == 6 / 20 / 21 above); the sub-block
// addressing is moe_fused_iq.cu:1095-1101 (unit/sub): 32-value blocks take two sub-blocks a stage, IQ3_S's
// 256-value blocks 16 a block.
__device__ __forceinline__ void fx_decode(int ty, const uint8_t* __restrict__ wrow, int sb,
                                          const uint32_t* __restrict__ tbl, uint32_t (&q)[8], float& dw) {
    if (ty == 21) {                                    // IQ3_S: 110 bytes per 256 values, 8 sub-blocks of 32
        const int ib = sb & 7;
        const uint8_t* b = wrow + (size_t)(sb >> 3) * 110;
        int2 qp;
        qp.x = ld_i32_b2(b + 2, 2 * ib);
        qp.y = ld_i32_b2(b + 2, 2 * ib + 1);
        const uint8_t* qs = (const uint8_t*)&qp;
        const int qh = b[66 + ib];
        const int sg32 = ld_i32_b2(b + 74, ib);
        const uint8_t* sg = (const uint8_t*)&sg32;
        const int ls = (b[106 + (ib >> 1)] >> ((ib & 1) * 4)) & 0xF;
        dw = f16_to_f32(*(const uint16_t*)b) * (float)(1 + 2 * ls);
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t g0 = tbl[(int)qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
            const uint32_t g1 = tbl[(int)qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
            const uint8_t sbb = sg[l0 >> 1];
            const int s0 = __vcmpne4(((sbb & 0x03u) << 7) | ((sbb & 0x0Cu) << 21), 0u);
            const int s1 = __vcmpne4(((sbb & 0x30u) << 3) | ((sbb & 0xC0u) << 17), 0u);
            q[l0 + 0] = (uint32_t)__vsub4((int)g0 ^ s0, s0);
            q[l0 + 1] = (uint32_t)__vsub4((int)g1 ^ s1, s1);
        }
    } else if (ty == 6) {                              // Q5_0: 22 bytes per 32 values, w = d (q - 16)
        const uint8_t* b = wrow + (size_t)sb * 22;
        const int qh_raw = ld_i32_b2(b + 2, 0);
        dw = f16_to_f32(*(const uint16_t*)b);
#pragma unroll
        for (int i32 = 0; i32 < 4; ++i32) {
            const int vl = ld_i32_b2(b + 6, i32);
            const int vh = qh_raw >> (4 * i32);
            q[i32] = (uint32_t)__vsub4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x10) | ((vh << 11) & 0x1000)
                                           | ((vh << 18) & 0x100000) | ((vh << 25) & 0x10000000), 0x10101010);
            q[i32 + 4] = (uint32_t)__vsub4(((vl >> 4) & 0x0f0f0f0f) | ((vh >> 12) & 0x10) | ((vh >> 5) & 0x1000)
                                               | ((vh << 2) & 0x100000) | ((vh << 9) & 0x10000000), 0x10101010);
        }
    } else {                                           // IQ4_NL: 18 bytes per 32 values, signed codebook
        const uint8_t* b = wrow + (size_t)sb * 18;
        dw = f16_to_f32(*(const uint16_t*)b);
#pragma unroll
        for (int i32 = 0; i32 < 4; ++i32) {
            const int2 v = table16_lookup(c_kvalues_iq4nl, ld_i32_b2(b + 2, i32));
            q[i32] = (uint32_t)v.x;
            q[i32 + 4] = (uint32_t)v.y;
        }
    }
}

// the blob row of a local weight row: gate/up interleaves 8 gate features then their 8 up rows inside each m tile
// (moe_fused_iq.cu:1072-1076), down walks the tile linearly
template <int GU>
__device__ __forceinline__ int fx_wrow_index(int bx, int ur, int n_out) {
    if (GU) {
        const int wfg = ur >> 6, ir = ur & 63, i0 = ir >> 4, rr = ir & 15;
        const int feat = 64 * bx + 32 * wfg + 8 * i0 + (rr & 7);
        return (rr >> 3) ? (n_out + feat) : feat;
    }
    return FX_ROWS * bx + ur;
}

// the fused tile: one expert (table row y), one tile of FX_ROWS weight rows, up to FX_PICKS picks of that expert.
// grid = (row tiles, expert table, 64-pick chunks).  GU: gate/up + SiTU + the int8 requant of the row.  Else: the
// down projection + the weighted scatter into d_delta.
template <int GU>
__device__ __forceinline__ void fx_body(const uint64_t* __restrict__ slots, const int32_t* __restrict__ eid_tab,
                                        const int32_t* __restrict__ cnt_tab, const int32_t* __restrict__ off_tab,
                                        const uint8_t* __restrict__ x_q8, float* __restrict__ delta,
                                        uint8_t* __restrict__ hq8, const int32_t* __restrict__ rowmap,
                                        const float* __restrict__ wts, int ty, int n_in, int n_out, float beta,
                                        float lb) {
    const int y = (int)blockIdx.y;
    const int e = eid_tab ? (int)eid_tab[y] : y;
    const int cnt = (int)cnt_tab[e];
    const int p0 = (int)blockIdx.z * FX_PICKS;
    const int np = (cnt - p0) < FX_PICKS ? (cnt - p0) : FX_PICKS;
    if (np <= 0) return;
    const uint64_t slot = slots[y];
    if (slot == 0ull) return;
    const uint8_t* blob = (const uint8_t*)(uintptr_t)slot;
    const int first = (int)off_tab[e];
    const int bx = (int)blockIdx.x;
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wf = warp & 1, nb0 = 16 * (warp >> 1);
    const int lm = lane >> 3, l8 = lane & 7, gg = lane >> 2, tig = lane & 3;
    const int ns = n_in >> 6;                                // 64-value stages along K

    __shared__ __align__(16) uint8_t sm[FX_SMEM_BYTES];
    uint8_t* wt = sm;                                         // [2][FX_ROWS][80] decoded int8 codes
    float* ws = (float*)(sm + 2 * FX_WT_BYTES);               // [2][FX_ROWS][2] their scale per 32 values
    uint32_t* sgrid = (uint32_t*)(ws + 2 * (2 * FX_ROWS));    // IQ3_S codebook, 2 KiB
    if (ty == 21) {
        for (int i = tid; i < 512; i += FX_NT) sgrid[i] = __ldg(&d_iq3s_grid[i]);
        __syncthreads();
    }
    const uint32_t* tbl = (ty == 21) ? sgrid : d_iq3s_grid;

    // this thread's decode unit: one 32-value sub-block of one of the tile's FX_ROWS rows, per stage
    const int ur = tid >> 1, uj = tid & 1;
    const size_t row_bytes = type_row_bytes_dev(ty, n_in);
    const uint8_t* wrow = blob + (size_t)fx_wrow_index<GU>(bx, ur, n_out) * row_bytes;
    const int a_off = (64 * wf + 8 * (lm & 1) + l8) * FX_WLD + 16 * (lm >> 1);

    float acc[4][2][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;

    // the first stage's weights, then per stage: this stage's products, the next stage's decode, one barrier
    {
        uint32_t q[8];
        float dw;
        fx_decode(ty, wrow, uj, tbl, q, dw);
        uint4* d = (uint4*)(wt + (size_t)ur * FX_WLD + 32 * uj);
        d[0] = make_uint4(q[0], q[1], q[2], q[3]);
        d[1] = make_uint4(q[4], q[5], q[6], q[7]);
        ws[ur * 2 + uj] = dw;
    }
    __syncthreads();

    const int on0 = nb0 < np, on1 = nb0 + 8 < np;
    const size_t xrb = (size_t)(n_in >> 5) * 36;               // a pick's row of Q81Blocks
    const int pbase = first + p0;
    for (int s = 0; s < ns; ++s) {
        const uint8_t* W = wt + (size_t)(s & 1) * FX_WT_BYTES;
        const float* S = ws + (s & 1) * (2 * FX_ROWS);
        // the pick of each D column (2 tig + c) and of each B column (g), clamped at the chunk's end so no read
        // leaves this expert's picks; the epilogue below drops the columns past np
        int rd[2][2], rbq[2];
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            rbq[n] = nb0 + 8 * n + gg;
            if (rbq[n] >= np) rbq[n] = np - 1;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                rd[n][c] = nb0 + 8 * n + 2 * tig + c;
                if (rd[n][c] >= np) rd[n][c] = np - 1;
            }
        }
        float dx[2][2][2];                                     // [n8 tile][column][32-value half]
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
            for (int c = 0; c < 2; ++c)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const Q81Block* qb =
                        (const Q81Block*)(x_q8 + (size_t)(pbase + rd[n][c]) * xrb + (size_t)(2 * s + h) * 36);
                    dx[n][c][h] = f16_to_f32(qb->d);
                }
        if (on0) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t bq[2][2];                             // [n8 tile] x {values 0-15, 16-31} of column g
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const uint32_t* w4 = (const uint32_t*)(x_q8 + (size_t)(pbase + rbq[n]) * xrb
                                                           + (size_t)(2 * s + h) * 36 + 4);
                    bq[n][0] = w4[tig];
                    bq[n][1] = w4[tig + 4];
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t a[4];
                    fx_ldsm4(a, W + (size_t)(a_off + 16 * i * FX_WLD + 32 * h));
                    const float swa = S[(64 * wf + 16 * i + gg) * 2 + h];
                    const float swb = S[(64 * wf + 16 * i + 8 + gg) * 2 + h];
#pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        if (n == 1 && !on1) break;
                        int d[4];
                        fx_mma32(d, a, bq[n][0], bq[n][1]);
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const float p = (q < 2 ? swa : swb) * dx[n][q & 1][h];
                            acc[i][n][q] = __fadd_rn(acc[i][n][q], __fmul_rn(p, fx_dotf(d[q])));
                        }
                    }
                }
            }
        }
        if (s + 1 < ns) {
            uint32_t q[8];
            float dw;
            fx_decode(ty, wrow, 2 * (s + 1) + uj, tbl, q, dw);
            uint4* d = (uint4*)(wt + (size_t)((s + 1) & 1) * FX_WT_BYTES + (size_t)ur * FX_WLD + 32 * uj);
            d[0] = make_uint4(q[0], q[1], q[2], q[3]);
            d[1] = make_uint4(q[4], q[5], q[6], q[7]);
            ws[((s + 1) & 1) * (2 * FX_ROWS) + ur * 2 + uj] = dw;
            if (s + 2 < ns) {   // the stage after next into L2: the decode's loads are plain, one stage ahead
                const int sb2 = 2 * (s + 2) + uj;
                if (ty == 21) fx_pf_l2(wrow + (size_t)(sb2 >> 3) * 110);
                else fx_pf_l2(wrow + (size_t)sb2 * (ty == 6 ? 22 : 18));
            }
            __syncthreads();
        }
    }

    if (!on0) return;
    if (GU) {
        // SiTU of feature 64 bx + 32 wf + 8 i + g for the picks this lane holds, then the per-32-feature int8
        // requant of that row (moe_fused_iq.cu:1306-1372, moe_fused.cu:382-386).  The 32 features of one pick sit
        // in 4 features x the 8 row lanes, so amax and the sum reduce over g only - the same value situ_rows'
        // warp reduction gives, in another order (max is exact; the written sum is the one that is not).
        const size_t qrb = (size_t)(n_out >> 5) * 36;
        const int blk = 2 * bx + wf;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            if (n == 1 && !on1) break;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                float h[4];
                float am = 0.0f, sum = 0.0f;
                int qv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float gt = acc[i][n][c], up = acc[i][n][2 + c];
                    const float sig = 1.0f / (1.0f + expf(-gt));
                    const float ga = beta * tanhf(gt / beta) * sig;
                    const float ua = lb * tanhf(up / lb);
                    h[i] = ga * ua;
                    am = fmaxf(am, fabsf(h[i]));
                    sum += h[i];
                }
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) {
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    sum += __shfl_xor_sync(0xffffffffu, sum, o);
                }
                const float dd = q8_1_finite(q8_1_div(am, 127.0f));
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    qv[i] = 0;
                    if (am != 0.0f) {
                        const float qf = roundf(q8_1_div(h[i], dd));
                        qv[i] = (int)(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
                    }
                }
                const int r = nb0 + 8 * n + 2 * tig + c;
                if (r < np) {
                    Q81Block* qb = (Q81Block*)(hq8 + (size_t)(pbase + r) * qrb + (size_t)blk * 36);
#pragma unroll
                    for (int i = 0; i < 4; ++i) qb->qs[8 * i + gg] = (int8_t)qv[i];
                    if (gg == 0) {
                        qb->d = f32_to_f16(dd);
                        qb->s = f32_to_f16(q8_1_finite(sum));
                    }
                }
            }
        }
    } else {
        // the down rows of this tile, weighted, summed into the row's delta.  atomicAdd is not an optimisation
        // here: two picks of one row (from different experts) meet in the same float, and moe_scatter_add_kernel's
        // read-modify-write loses one of them (the pack keeps a row's picks apart inside a launch segment, not
        // across the experts of a chunk).
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                if (n == 1 && !on1) break;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int r = nb0 + 8 * n + 2 * tig + (q & 1);
                    if (r >= np) continue;
                    const int p = pbase + r;
                    atomicAdd(&delta[(size_t)(int)rowmap[p] * n_out + FX_ROWS * bx + 64 * wf + 16 * i + 8 * (q >> 1) + gg],
                              wts[p] * acc[i][n][q]);
                }
            }
    }
}

extern "C" __global__ void __launch_bounds__(FX_NT, 2)
moe_fused_gu_tc_kernel(const uint64_t* __restrict__ slots, const int32_t* __restrict__ eid_tab,
                       const int32_t* __restrict__ cnt_tab, const int32_t* __restrict__ off_tab,
                       const uint8_t* __restrict__ x_q8, uint8_t* __restrict__ hq8, int ty, int n_in, int n_out,
                       float beta, float lb) {
    fx_body<1>(slots, eid_tab, cnt_tab, off_tab, x_q8, (float*)0, hq8, (const int32_t*)0, (const float*)0, ty, n_in,
               n_out, beta, lb);
}

extern "C" __global__ void __launch_bounds__(FX_NT, 2)
moe_fused_dn_tc_kernel(const uint64_t* __restrict__ slots, const int32_t* __restrict__ eid_tab,
                       const int32_t* __restrict__ cnt_tab, const int32_t* __restrict__ off_tab,
                       const uint8_t* __restrict__ x_q8, float* __restrict__ delta,
                       const int32_t* __restrict__ rowmap, const float* __restrict__ wts, int ty, int n_in, int n_out) {
    fx_body<0>(slots, eid_tab, cnt_tab, off_tab, x_q8, delta, (uint8_t*)0, rowmap, wts, ty, n_in, n_out, 0.0f, 0.0f);
}
"#;

    pub const CUDA_KERNEL_INKLING: &str = r#"
// ---- Inkling 2 Kernels: AttnRes Mix, Controllers, ShortConv, SWA/Full Attention, Router+Doorbell ----

struct MixKernelArgs {
    uint64_t s[6];
    uint64_t out[4];
    uint64_t query;
    uint64_t norm_w;
    uint64_t norm_out;
    uint64_t q8_out;
    int n_states;
    int nq;
    int n_embd;
    int ffn_norm;
    float eps;
    int pad;
};

struct CtrlKernelArgs {
    uint64_t cur[3];
    uint64_t msg[3];
    uint64_t w_down[3];
    uint64_t w_gain[3];
    uint64_t w_forget[3];
    uint64_t ch[3];
    uint64_t out[3];
    int count;
    int n_embd;
    int rank;
    int bf16;
    uint64_t norm_w[3];
    uint64_t norm_out[3];
    uint64_t q8_out[3];
    float eps;
    int pad;
};

struct ExpertBell {
    volatile uint32_t ring;
    uint32_t pad0[15];
    volatile uint32_t ack;
    uint32_t pad1[15];
    volatile uint32_t abort_flag;
    uint32_t pad2[15];
    int32_t layer, n, rows, pad3;
    int32_t e[64];
    float w[64];
    int16_t row[64];
};

__device__ __forceinline__ float ctrl_wval(const void* p, size_t idx, int bf16) {
    return bf16 ? bf16_to_f32(((const uint16_t*)p)[idx]) : ((const float*)p)[idx];
}

extern "C" __global__ void embed_lookup_kernel(const void* __restrict__ emb_w, int ty, const int32_t* __restrict__ ids,
                                               float* __restrict__ out, int n_embd, int rows) {
    int r = (int)blockIdx.x;
    if (r >= rows) return;
    int id = ids[r];
    int tid = (int)threadIdx.x;
    float* dst = out + (size_t)r * n_embd;
    if (id < 0) return;
    const uint8_t* w = (const uint8_t*)emb_w + (size_t)id * type_row_bytes_dev(ty, n_embd);
    if (ty == 21) {
        for (int i = tid; i < n_embd; i += blockDim.x) {
            int ib = i >> 8, c = i & 255;
            const uint8_t* b = w + (size_t)ib * 110;
            int ib32 = c >> 5, rr = c & 31, l = rr >> 3, k = rr & 7;
            int ls = (b[106 + (ib32 >> 1)] >> ((ib32 & 1) * 4)) & 0xF;
            uint8_t qhv = b[66 + ib32];
            int idx = (int)b[2 + 8 * ib32 + 2 * l + (k >> 2)] | (((int)qhv << (8 - (2 * l + (k >> 2)))) & 256);
            float mag = (float)((__ldg(&d_iq3s_grid[idx]) >> (8 * (k & 3))) & 0xFF);
            if ((b[74 + 4 * ib32 + l] >> k) & 1) mag = -mag;
            dst[i] = f16_to_f32(*(const uint16_t*)b) * (float)(1 + 2 * ls) * mag;
        }
    } else if (ty == 8) {
        for (int i = tid; i < n_embd; i += blockDim.x) {
            const uint8_t* b = w + (size_t)(i >> 5) * 34;
            dst[i] = f16_to_f32(*(const uint16_t*)b) * (float)(int8_t)b[2 + (i & 31)];
        }
    } else if (ty == 22) {
        for (int i = tid; i < n_embd; i += blockDim.x) {
            int ib = i >> 8, c = i & 255;
            const uint8_t* b = w + (size_t)ib * 82;
            int ib32 = c >> 5, rr = c & 31, l = rr >> 3, k = rr & 7;
            int ls = (l < 2) ? (b[74 + ib32] & 0xF) : (b[74 + ib32] >> 4);
            int idx = (int)b[2 + 4 * ib32 + l] | (((int)b[66 + ib32] << (8 - 2 * l)) & 0x300);
            float mag = (float)((__ldg(&d_iq2s_grid[idx]) >> (8 * k)) & 0xFF);
            if ((b[34 + 4 * ib32 + l] >> k) & 1) mag = -mag;
            dst[i] = f16_to_f32(*(const uint16_t*)b) * (0.5f + (float)ls) * 0.25f * mag;
        }
    } else if (ty == 0) {
        for (int i = tid; i < n_embd; i += blockDim.x) dst[i] = ((const float*)w)[i];
    }
}

extern "C" __global__ void ink_mix_kernel(MixKernelArgs a) {
    __shared__ float part[30][32];
    __shared__ float whole[30];
    __shared__ float coef[24];
    int row_idx = (int)blockIdx.x;
    int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int warps = (int)blockDim.x >> 5;
    size_t row = (size_t)row_idx * a.n_embd;
    const float* query = (const float*)(uintptr_t)a.query;
    if (a.nq == 1 && a.n_embd == 2304) {
        float s0[6] = {0.f,0.f,0.f,0.f,0.f,0.f}, s1[6] = {0.f,0.f,0.f,0.f,0.f,0.f};
#pragma unroll
        for (int e = 0; e < 9; ++e) {
            int i = e * 256 + tid;
            float q0 = query[i];
#pragma unroll
            for (int s = 0; s < 6; ++s) {
                if (s < a.n_states) {
                    float v = ((const float*)(uintptr_t)a.s[s])[row + i];
                    s0[s] += v * v; s1[s] += v * q0;
                }
            }
        }
#pragma unroll
        for (int s = 0; s < 6; ++s) {
            if (s < a.n_states) {
                float w0 = warp_sum(s0[s]), w1 = warp_sum(s1[s]);
                if (lane == 0) { part[s * 2][warp] = w0; part[s * 2 + 1][warp] = w1; }
            }
        }
        __syncthreads();
        if (tid < a.n_states * 2) {
            float t = 0.0f;
            for (int w = 0; w < warps; ++w) t += part[tid][w];
            whole[tid] = t;
        }
        __syncthreads();
        if (tid == 0) {
            float sc = rsqrtf(2304.0f), v[6], inv[6], m = -INFINITY;
            for (int s = 0; s < a.n_states; ++s) {
                inv[s] = rsqrtf(whole[s * 2] / 2304.0f + 1e-6f);
                v[s] = whole[s * 2 + 1] * inv[s] * sc;
                m = fmaxf(m, v[s]);
            }
            float tot = 0.0f;
            for (int s = 0; s < a.n_states; ++s) { v[s] = expf(v[s] - m); tot += v[s]; }
            for (int s = 0; s < a.n_states; ++s) coef[s] = (v[s] / tot) * inv[s];
        }
        __syncthreads();
        float val[9], ss = 0.0f;
        float* out0 = (float*)(uintptr_t)a.out[0] + row;
#pragma unroll
        for (int e = 0; e < 9; ++e) {
            int i = e * 256 + tid;
            float acc = 0.0f;
#pragma unroll
            for (int s = 0; s < 6; ++s)
                if (s < a.n_states) acc += coef[s] * ((const float*)(uintptr_t)a.s[s])[row + i];
            val[e] = acc;
            if (!a.norm_out && !a.q8_out) out0[i] = acc;
            else ss += acc * acc;
        }
        if (a.norm_out || a.q8_out) {
            __shared__ float npart[8];
            float scale = rsqrtf(block_sum(ss, npart) / 2304.0f + a.eps);
            const float* nw = (const float*)(uintptr_t)a.norm_w;
            float* nout = (float*)(uintptr_t)a.norm_out;
            Q81Block* q8 = a.q8_out ? ((Q81Block*)(uintptr_t)a.q8_out + (size_t)row_idx * 72) : nullptr;
#pragma unroll
            for (int e = 0; e < 9; ++e) {
                int i = e * 256 + tid;
                float y = val[e] * scale * (nw ? nw[i] : 1.0f);
                if (nout) nout[row + i] = y;
                if (q8) q8_1_put_warp(q8, i, y);
            }
        }
        return;
    }
    float sum[6][5];
#pragma unroll
    for (int s = 0; s < 6; ++s)
#pragma unroll
        for (int k = 0; k < 5; ++k) sum[s][k] = 0.0f;

    for (int i = tid; i < a.n_embd; i += (int)blockDim.x) {
        float q[4] = {0.f, 0.f, 0.f, 0.f};
        for (int j = 0; j < a.nq; ++j) q[j] = query[(size_t)j * a.n_embd + i];
        for (int s = 0; s < a.n_states; ++s) {
            float v = ((const float*)(uintptr_t)a.s[s])[row + i];
            sum[s][0] += v * v;
            for (int j = 0; j < a.nq; ++j) sum[s][1 + j] += v * q[j];
        }
    }
    for (int s = 0; s < a.n_states; ++s) {
        for (int k = 0; k <= a.nq; ++k) {
            float ws = warp_sum(sum[s][k]);
            if (lane == 0) part[s * 5 + k][warp] = ws;
        }
    }
    __syncthreads();
    if (tid < a.n_states * 5 && (tid % 5) <= a.nq) {
        float t = 0.0f;
        for (int w = 0; w < warps; ++w) t += part[tid][w];
        whole[tid] = t;
    }
    __syncthreads();
    if (tid < a.nq) {
        int j = tid;
        float sc = rsqrtf((float)a.n_embd);
        float v[6], inv[6], m = -INFINITY;
        for (int s = 0; s < a.n_states; ++s) {
            inv[s] = rsqrtf(whole[s * 5] / (float)a.n_embd + 1e-6f);
            v[s] = whole[s * 5 + 1 + j] * inv[s] * sc;
            m = fmaxf(m, v[s]);
        }
        float tot = 0.0f;
        for (int s = 0; s < a.n_states; ++s) { v[s] = expf(v[s] - m); tot += v[s]; }
        for (int s = 0; s < a.n_states; ++s) coef[s * 4 + j] = (v[s] / tot) * inv[s];
    }
    __syncthreads();

    float ss = 0.0f;
    for (int i = tid; i < a.n_embd; i += (int)blockDim.x) {
        float x[6];
        for (int s = 0; s < a.n_states; ++s) x[s] = ((const float*)(uintptr_t)a.s[s])[row + i];
        for (int j = 0; j < a.nq; ++j) {
            float acc = 0.0f;
            for (int s = 0; s < a.n_states; ++s) acc += coef[s * 4 + j] * x[s];
            ((float*)(uintptr_t)a.out[j])[row + i] = acc;
            if (j == 0 && (a.norm_out || a.q8_out)) ss += acc * acc;
        }
    }
    if (a.norm_out || a.q8_out) {
        __shared__ float npart[32];
        ss = block_sum(ss, npart);
        float scale = rsqrtf(ss / (float)a.n_embd + a.eps);
        const float* out0 = (const float*)(uintptr_t)a.out[0] + row;
        const float* nw = (const float*)(uintptr_t)a.norm_w;
        float* nout = (float*)(uintptr_t)a.norm_out;
        Q81Block* q8 = a.q8_out ? ((Q81Block*)(uintptr_t)a.q8_out + (size_t)row_idx * (a.n_embd >> 5)) : nullptr;
        for (int i = tid; i < a.n_embd; i += (int)blockDim.x) {
            float val = out0[i] * scale * (nw ? nw[i] : 1.0f);
            if (nout) nout[row + i] = val;
            if (q8) q8_1_put_warp(q8, i, val);
        }
    }
}

extern "C" __global__ void ink_ctrl_down_kernel(CtrlKernelArgs c) {
    int j = (int)blockIdx.x / c.rank;
    int o = (int)blockIdx.x % c.rank;
    int r = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (j >= c.count) return;
    size_t row = (size_t)r * c.n_embd;
    const float* cur = (const float*)(uintptr_t)c.cur[j] + row;
    const float* msg = (const float*)(uintptr_t)c.msg[j] + row;
    const uint8_t* wb = (const uint8_t*)(uintptr_t)c.w_down[j] + (size_t)o * 2 * c.n_embd * (c.bf16 ? 2 : 4);
    float dl = 0.0f, dr = 0.0f, cc = 0.0f, mm = 0.0f;
    for (int i = tid; i < c.n_embd; i += (int)blockDim.x) {
        float cv = cur[i], mv = msg[i];
        dl += ctrl_wval(wb, i, c.bf16) * cv;
        dr += ctrl_wval(wb, (size_t)c.n_embd + i, c.bf16) * mv;
        cc += cv * cv;
        mm += mv * mv;
    }
    dl = warp_sum(dl); dr = warp_sum(dr); cc = warp_sum(cc); mm = warp_sum(mm);
    __shared__ float red[8][4];
    if ((tid & 31) == 0) { red[tid >> 5][0] = dl; red[tid >> 5][1] = dr; red[tid >> 5][2] = cc; red[tid >> 5][3] = mm; }
    __syncthreads();
    if (tid == 0) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        for (int w = 0; w < (int)blockDim.x / 32; ++w)
            for (int k = 0; k < 4; ++k) v[k] += red[w][k];
        float ia = rsqrtf(v[2] / (float)c.n_embd + 1e-6f);
        float ib = rsqrtf(v[3] / (float)c.n_embd + 1e-6f);
        ((float*)(uintptr_t)c.ch[j])[(size_t)r * c.rank + o] = v[0] * ia + v[1] * ib;
    }
}

extern "C" __global__ void ink_control3_gate_kernel(CtrlKernelArgs c) {
    int i = (int)blockIdx.x * blockDim.x + threadIdx.x;
    int r = (int)blockIdx.y;
    if (i >= c.n_embd) return;
    size_t row = (size_t)r * c.n_embd;
    size_t elem = c.bf16 ? 2 : 4;
    float cv[3], mv[3];
    for (int j = 0; j < c.count; ++j) {
        cv[j] = ((const float*)(uintptr_t)c.cur[j])[row + i];
        mv[j] = ((const float*)(uintptr_t)c.msg[j])[row + i];
    }
    (void)elem;
    for (int j = 0; j < c.count; ++j) {
        const float* ch = (const float*)(uintptr_t)c.ch[j] + (size_t)r * c.rank;
        const uint8_t* gw = (const uint8_t*)(uintptr_t)c.w_gain[j];
        const uint8_t* fw = (const uint8_t*)(uintptr_t)c.w_forget[j];
        float gsum = 0.0f, fsum = 0.0f;
        for (int k = 0; k < c.rank; ++k) {
            float ck = ch[k];
            size_t idx = (size_t)k * c.n_embd + i;
            gsum += ctrl_wval(gw, idx, c.bf16) * ck;
            fsum += ctrl_wval(fw, idx, c.bf16) * ck;
        }
        ((float*)(uintptr_t)c.out[j])[row + i] = cv[j] - tanhf(fsum) * cv[j] + tanhf(gsum) * mv[j];
    }
}

extern "C" __global__ void __launch_bounds__(256)
ink_control3_gate_rms_q8_kernel(CtrlKernelArgs c) {
    __shared__ float s_ch[64], part[8];
    int j = (int)blockIdx.x, r = (int)blockIdx.y, tid = (int)threadIdx.x;
    if (j >= c.count) return;
    if (tid < c.rank) s_ch[tid] = ((const float*)(uintptr_t)c.ch[j])[(size_t)r * c.rank + tid];
    __syncthreads();
    size_t row = (size_t)r * c.n_embd;
    const float* cur_p = (const float*)(uintptr_t)c.cur[j] + row;
    const float* msg_p = (const float*)(uintptr_t)c.msg[j] + row;
    const uint8_t* gw = (const uint8_t*)(uintptr_t)c.w_gain[j];
    const uint8_t* fw = (const uint8_t*)(uintptr_t)c.w_forget[j];
    const float* nw = (const float*)(uintptr_t)c.norm_w[j];
    float* nout = (float*)(uintptr_t)c.norm_out[j];
    Q81Block* q8 = c.q8_out[j] ? ((Q81Block*)(uintptr_t)c.q8_out[j] + (size_t)r * (c.n_embd >> 5)) : nullptr;
    if (c.n_embd == 2304) {
        float val[9], ss = 0.0f;
#pragma unroll
        for (int e = 0; e < 9; ++e) {
            int i = e * 256 + tid;
            float cv = cur_p[i], mv = msg_p[i], gsum = 0.0f, fsum = 0.0f;
            for (int k = 0; k < c.rank; ++k) {
                float ck = s_ch[k];
                size_t idx = (size_t)k * 2304 + i;
                gsum += ctrl_wval(gw, idx, c.bf16) * ck;
                fsum += ctrl_wval(fw, idx, c.bf16) * ck;
            }
            float v = cv - tanhf(fsum) * cv + tanhf(gsum) * mv;
            val[e] = v; ss += v * v;
        }
        float sc = rsqrtf(block_sum(ss, part) / 2304.0f + c.eps);
#pragma unroll
        for (int e = 0; e < 9; ++e) {
            int i = e * 256 + tid;
            float y = val[e] * sc * (nw ? nw[i] : 1.0f);
            if (nout) nout[row + i] = y;
            if (q8) q8_1_put_warp(q8, i, y);
        }
    } else {
        float* tmp_out = (float*)(uintptr_t)c.out[j] + row;
        float ss = 0.0f;
        for (int i = tid; i < c.n_embd; i += 256) {
            float cv = cur_p[i], mv = msg_p[i], gsum = 0.0f, fsum = 0.0f;
            for (int k = 0; k < c.rank; ++k) {
                float ck = s_ch[k];
                size_t idx = (size_t)k * c.n_embd + i;
                gsum += ctrl_wval(gw, idx, c.bf16) * ck;
                fsum += ctrl_wval(fw, idx, c.bf16) * ck;
            }
            float v = cv - tanhf(fsum) * cv + tanhf(gsum) * mv;
            tmp_out[i] = v; ss += v * v;
        }
        float sc = rsqrtf(block_sum(ss, part) / (float)c.n_embd + c.eps);
        for (int i = tid; i < c.n_embd; i += 256) {
            float y = tmp_out[i] * sc * (nw ? nw[i] : 1.0f);
            if (nout) nout[row + i] = y;
            if (q8) q8_1_put_warp(q8, i, y);
        }
    }
}

__device__ __forceinline__ float conv_val_dev(const float* x, const float* st, const float* w, const float* dyn,
                                              int channels, int heads, int taps, int t, int c, float norm) {
    float past[8];
    for (int k = 0; k < taps; ++k) {
        int u = t - k;
        past[k] = (u >= 0) ? x[(size_t)u * channels + c] : st[(size_t)(taps - 1 + u) * channels + c];
    }
    float acc = 0.0f;
    for (int j = 0; j < taps; ++j) acc += past[taps - 1 - j] * w[(size_t)c * taps + j];
    if (dyn) {
        int h = c / (channels / heads);
        const float* d = dyn + ((size_t)t * heads + h) * taps;
        for (int lag = 0; lag < taps; ++lag) acc += past[lag] * d[lag];
    }
    return (past[0] + acc) * norm;
}

__device__ __forceinline__ void clip_head_dev(float* v, const float* sc, float thr, int dim, float alpha, float floor_, long long p, float* part) {
    float ss = 0.0f;
    for (int i = (int)threadIdx.x; i < dim; i += (int)blockDim.x) {
        float y = v[i] * (sc ? sc[i] : 1.0f);
        v[i] = y;
        ss += y * y;
    }
    float f = fminf(thr / (sqrtf(block_sum(ss, part)) + 1e-6f), 1.0f);
    if (alpha > 0.0f) f *= 1.0f + alpha * logf(fmaxf(1.0f, (float)(p + 1) / floor_));
    for (int i = (int)threadIdx.x; i < dim; i += (int)blockDim.x) v[i] *= f;
}

__device__ __forceinline__ void rms_head_dev(float* v, int dim, float eps, float* part) {
    float ss = 0.0f;
    for (int i = (int)threadIdx.x; i < dim; i += (int)blockDim.x) ss += v[i] * v[i];
    float f = rsqrtf(block_sum(ss, part) / (float)dim + eps);
    for (int i = (int)threadIdx.x; i < dim; i += (int)blockDim.x) v[i] *= f;
}

__device__ __forceinline__ void store_kv_head(const float* v, void* cache, int kv_fmt, long long cell,
                                              int n_kv, int dim, int h, int is_v, float* part) {
    if (!cache) return;
    int tid = (int)threadIdx.x;
    if (kv_fmt == 0) { // FP16
        uint16_t* dst = (uint16_t*)cache + ((size_t)cell * n_kv + h) * dim;
        for (int i = tid; i < dim; i += (int)blockDim.x) dst[i] = f32_to_f16(v[i]);
    } else if (kv_fmt == 1) { // FP8 E4M3
        size_t rb = (size_t)n_kv * dim + (size_t)n_kv * 4;
        uint8_t* row = (uint8_t*)cache + (size_t)cell * rb;
        float a = 0.0f;
        for (int i = tid; i < dim; i += (int)blockDim.x) a = fmaxf(a, fabsf(v[i]));
        a = block_max(a, part);
        float sc = a > 0.0f ? a / 448.0f : 1.0f, inv = 1.0f / sc;
        for (int i = tid; i < dim; i += (int)blockDim.x) row[(size_t)h * dim + i] = e4m3_of(v[i] * inv);
        if (tid == 0) *(float*)(row + (size_t)n_kv * dim + h * 4) = sc;
    } else if (kv_fmt == 4 || (kv_fmt == 3 && is_v)) { // Q4_0 (K&V) or K8V4 V-cache: symmetric 4-bit codes
        __syncthreads();
        size_t rb = (size_t)n_kv * (dim >> 1) + (size_t)n_kv * (dim >> 5) * 2;
        uint8_t* row = (uint8_t*)cache + (size_t)cell * rb;
        uint8_t* codes = row + (size_t)h * (dim >> 1);
        uint16_t* scales = (uint16_t*)(row + (size_t)n_kv * (dim >> 1));
        int lane = tid & 31;
        for (int i = tid; i < dim; i += (int)blockDim.x) {
            float x = v[i], a = warp_max(fabsf(x));
            float d = a > 0.0f ? a / 7.0f : 1.0f, inv = 1.0f / d;
            int q = min(14, max(0, (int)roundf(x * inv) + 7));
            int qn = __shfl_down_sync(0xffffffffu, q, 1);
            if ((lane & 1) == 0) codes[i >> 1] = (uint8_t)(q | (qn << 4));
            if (lane == 0) scales[((size_t)h * dim + i) >> 5] = f32_to_f16(d);
        }
    } else { // Q8_0 (kv_fmt == 2 or K of K8V4)
        size_t rb = (size_t)n_kv * dim + (size_t)n_kv * (dim >> 5) * 2;
        uint8_t* row = (uint8_t*)cache + (size_t)cell * rb;
        for (int i = tid; i < dim; i += (int)blockDim.x) {
            float x = v[i], a = warp_max(fabsf(x));
            float d = a / 127.0f, inv = d != 0.0f ? 1.0f / d : 0.0f;
            ((int8_t*)row)[(size_t)h * dim + i] = (int8_t)roundf(x * inv);
            if ((i & 31) == 0) ((uint16_t*)(row + (size_t)n_kv * dim))[((size_t)h * dim + i) >> 5] = f32_to_f16(d);
        }
    }
}

extern "C" __global__ void ink_qkv_win_kernel(
    float* __restrict__ q, float* __restrict__ r,
    const float* __restrict__ q_scale, const float* __restrict__ r_scale,
    const float* __restrict__ kraw, const float* __restrict__ vraw,
    float* __restrict__ k, float* __restrict__ v,
    float* __restrict__ kstate, float* __restrict__ vstate,
    float* __restrict__ ksnap, float* __restrict__ vsnap,
    const float* __restrict__ kw, const float* __restrict__ vw,
    const float* __restrict__ kdyn, const float* __restrict__ vdyn,
    void* __restrict__ keys_cache, void* __restrict__ vals_cache,
    int n_head, int n_kv, int dim, int n_rel, int taps,
    float qk_thr, float rel_thr, float alpha, float floor_, float eps,
    float k_norm, float v_norm, long long pos0, int rows, int ring, int kv_fmt) {
    __shared__ float part[8];
    int b = (int)blockIdx.x;
    if (b < rows * n_head) {
        int row = b / n_head, head = b % n_head;
        const float* qs = q_scale ? (q_scale + (size_t)head * dim) : nullptr;
        clip_head_dev(q + ((size_t)row * n_head + head) * dim, qs, qk_thr, dim, alpha, floor_, pos0 + row, part);
        return;
    }
    b -= rows * n_head;
    if (b < 2 * n_kv) {
        int is_v = b >= n_kv;
        int h = is_v ? (b - n_kv) : b;
        int channels = n_kv * dim;
        int i = (int)threadIdx.x;
        const float* x = is_v ? vraw : kraw;
        float* st = is_v ? vstate : kstate;
        float* snp = is_v ? vsnap : ksnap;
        const float* cw = is_v ? vw : kw;
        const float* dyn = is_v ? vdyn : kdyn;
        float* out = is_v ? v : k;
        float cn = is_v ? v_norm : k_norm;
        void* cache = is_v ? vals_cache : keys_cache;
        for (int t = 0; t < rows; ++t) {
            if (i < dim) {
                int c = h * dim + i;
                out[(size_t)t * channels + c] = conv_val_dev(x, st, cw, dyn, channels, n_kv, taps, t, c, cn);
            }
            __syncthreads();
            float* head = out + ((size_t)t * n_kv + h) * dim;
            if (is_v) rms_head_dev(head, dim, eps, part);
            else clip_head_dev(head, nullptr, qk_thr, dim, 0.0f, 1.0f, pos0 + t, part);
            long long cell = (ring > 0) ? ((pos0 + t) % ring) : (pos0 + t);
            store_kv_head(head, cache, kv_fmt, cell, n_kv, dim, h, is_v, part);
            __syncthreads();
        }
        if (i < dim) {
            int c = h * dim + i;
            int keep = taps - 1;
            if (snp) {
                for (int t = 0; t < rows; ++t) {
                    float* dst = snp + (size_t)t * keep * channels;
                    for (int kk = 0; kk < keep; ++kk) {
                        int u = t + 1 - keep + kk;
                        dst[(size_t)kk * channels + c] = (u >= 0) ? x[(size_t)u * channels + c] : st[(size_t)(keep + u) * channels + c];
                    }
                }
            }
            for (int kk = 0; kk < keep; ++kk) {
                int u = rows - keep + kk;
                st[(size_t)kk * channels + c] = (u >= 0) ? x[(size_t)u * channels + c] : st[(size_t)(keep + u) * channels + c];
            }
        }
        return;
    }
    b -= 2 * n_kv;
    int row = b / n_head, head = b % n_head;
    const float* rs = r_scale ? (r_scale + (size_t)head * n_rel) : nullptr;
    clip_head_dev(r + ((size_t)row * n_head + head) * n_rel, rs, rel_thr, n_rel, alpha, floor_, pos0 + row, part);
}

extern "C" __global__ void ink_mul_sigmoid_kernel(float* __restrict__ x, const float* __restrict__ gate, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= 1.0f / (1.0f + expf(-gate[i]));
}

extern "C" __global__ void ink_mul_sigmoid_q8_1_kernel(
    const float* __restrict__ x, const float* __restrict__ gate,
    Q81Block* __restrict__ y, int n_in, int rows) {
    int r = (int)blockIdx.x;
    if (r >= rows) return;
    int tid = (int)threadIdx.x;
    int warp = tid >> 5, lane = tid & 31, warps = (int)blockDim.x >> 5;
    int n_blk = n_in >> 5;
    const float* xr = x + (size_t)r * n_in;
    const float* gr = gate + (size_t)r * n_in;
    Q81Block* yr = y + (size_t)r * n_blk;
    for (int bi = warp; bi < n_blk; bi += warps) {
        int idx = bi * 32 + lane;
        float v = xr[idx] / (1.0f + expf(-gr[idx]));
        q8_1_put_warp(yr, idx, v);
    }
}

extern "C" __global__ void ink_conv_update_kernel(const float* __restrict__ x, float* __restrict__ state,
                                                   float* __restrict__ snap,
                                                   const float* __restrict__ w, float* __restrict__ out,
                                                   float* __restrict__ acc, float* __restrict__ keep,
                                                   int channels, int taps, int rows, float norm, int mode) {
    // mode 0: acc += y; mode 1: keep = old_acc, acc = y; mode 2: acc = y
    int c = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    for (int t = 0; t < rows; ++t) {
        float y = conv_val_dev(x, state, w, nullptr, channels, 1, taps, t, c, norm);
        out[(size_t)t * channels + c] = y;
        float old_r = acc[(size_t)t * channels + c];
        if (mode == 0) acc[(size_t)t * channels + c] = old_r + y;
        else {
            if (mode == 1 && keep) keep[(size_t)t * channels + c] = old_r;
            acc[(size_t)t * channels + c] = y;
        }
    }
    int k_keep = taps - 1;
    if (snap) {
        for (int t = 0; t < rows; ++t) {
            float* dst = snap + (size_t)t * k_keep * channels;
            for (int kk = 0; kk < k_keep; ++kk) {
                int u = t + 1 - k_keep + kk;
                dst[(size_t)kk * channels + c] = (u >= 0) ? x[(size_t)u * channels + c] : state[(size_t)(k_keep + u) * channels + c];
            }
        }
    }
    for (int kk = 0; kk < k_keep; ++kk) {
        int u = rows - k_keep + kk;
        state[(size_t)kk * channels + c] = (u >= 0) ? x[(size_t)u * channels + c] : state[(size_t)(k_keep + u) * channels + c];
    }
}

__device__ __forceinline__ void load_kv_elem(const void* cache, int kv_fmt, long long row,
                                             int n_kv, int dim, int g, int lane, int is_v, float out[4]) {
    if (kv_fmt == 0) {
        const uint16_t* p = (const uint16_t*)cache + ((size_t)row * n_kv + g) * dim + lane * 4;
#pragma unroll
        for (int c = 0; c < 4; ++c) out[c] = f16_to_f32(p[c]);
    } else if (kv_fmt == 1) {
        size_t rb = (size_t)n_kv * dim + (size_t)n_kv * 4;
        const uint8_t* r = (const uint8_t*)cache + (size_t)row * rb;
        float sc = *(const float*)(r + (size_t)n_kv * dim + g * 4);
        const uint8_t* p = r + (size_t)g * dim + lane * 4;
#pragma unroll
        for (int c = 0; c < 4; ++c) out[c] = e4m3_val(p[c]) * sc;
    } else if (kv_fmt == 4 || (kv_fmt == 3 && is_v)) {
        size_t rb = (size_t)n_kv * (dim >> 1) + (size_t)n_kv * (dim >> 5) * 2;
        const uint8_t* r = (const uint8_t*)cache + (size_t)row * rb;
        size_t at = (size_t)g * dim + lane * 4;
        float d = f16_to_f32(((const uint16_t*)(r + (size_t)n_kv * (dim >> 1)))[at >> 5]);
        uint16_t w4 = *(const uint16_t*)(r + (at >> 1));
        out[0] = (float)((int)(w4 & 0xFu) - 7) * d;
        out[1] = (float)((int)((w4 >> 4) & 0xFu) - 7) * d;
        out[2] = (float)((int)((w4 >> 8) & 0xFu) - 7) * d;
        out[3] = (float)((int)((w4 >> 12) & 0xFu) - 7) * d;
    } else {
        size_t rb = (size_t)n_kv * dim + (size_t)n_kv * (dim >> 5) * 2;
        const uint8_t* r = (const uint8_t*)cache + (size_t)row * rb;
        size_t at = (size_t)g * dim + lane * 4;
        float d = f16_to_f32(((const uint16_t*)(r + (size_t)n_kv * dim))[at >> 5]);
        uint32_t u = *(const uint32_t*)(r + at);
        out[0] = (float)(int8_t)(u & 0xffu) * d;
        out[1] = (float)(int8_t)((u >> 8) & 0xffu) * d;
        out[2] = (float)(int8_t)((u >> 16) & 0xffu) * d;
        out[3] = (float)(int8_t)(u >> 24) * d;
    }
}

// Fast exact Inkling 2 FlashAttention with rel_bias + sink virtual logit 0.0 (supports decode, 2..8 verify, AND prefill T)
extern "C" __global__ void __launch_bounds__(128)
ink_flash_exact_kernel(const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
                       const float* __restrict__ rel_bias,
                       const void* __restrict__ keys, const void* __restrict__ vals,
                       float* __restrict__ out,
                       int n_head, int n_kv, int dim, int n_rel, int extent, int window,
                       int ring, int kv_fmt, float q_scale, long long pos0, int rows) {
    int h = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    if (h >= n_head || t >= rows) return;
    int g = h / (n_head / n_kv);
    int tid = (int)threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;

    long long p = pos0 + t;
    long long lo = (window > 0 && p - window + 1 > 0) ? (p - window + 1) : 0;
    int nk = (int)(p - lo + 1);

    float ql[4], rl = 0.0f;
    const float* qp = q + ((size_t)t * n_head + h) * dim;
    const float* rp = r + ((size_t)t * n_head + h) * n_rel;
    float sk = sink[(size_t)t * n_head + h];
    for (int c = 0; c < 4; ++c) ql[c] = qp[lane * 4 + c] * q_scale;
    if (lane < n_rel) rl = rp[lane];

    float m_w = 0.0f;   // virtual sink term logit 0.0!
    float l_w = (warp == 0) ? 1.0f : 0.0f; // ONLY warp 0 counts the virtual sink mass exp(0.0 - m_w) = 1.0!
    float o_w[4] = {0.f, 0.f, 0.f, 0.f};

    for (int j = warp; j < nk; j += 4) {
        long long kp = lo + j;
        long long row = (ring > 0) ? (kp % ring) : kp;
        float kv[4], vv[4];
        load_kv_elem(keys, kv_fmt, row, n_kv, dim, g, lane, 0, kv);
        load_kv_elem(vals, kv_fmt, row, n_kv, dim, g, lane, 1, vv);
        long long dist = p - kp;
        float rb = (lane < n_rel && dist < extent) ? rel_bias[(size_t)dist * n_rel + lane] : 0.0f;
        float dot = ql[0] * kv[0] + ql[1] * kv[1] + ql[2] * kv[2] + ql[3] * kv[3] + rb * rl;
        float sc = warp_sum(dot) - sk;
        float m_new = fmaxf(m_w, sc);
        float corr = expf(m_w - m_new);
        float p_w = expf(sc - m_new);
        l_w = l_w * corr + p_w;
        for (int c = 0; c < 4; ++c) o_w[c] = o_w[c] * corr + p_w * vv[c];
        m_w = m_new;
    }

    __shared__ float wm[4], wl[4], wo[4][128];
    if (lane == 0) { wm[warp] = m_w; wl[warp] = l_w; }
    for (int c = 0; c < 4; ++c) wo[warp][lane * 4 + c] = o_w[c];
    __syncthreads();

    if (warp == 0) {
        float m_all = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
        float c0 = expf(wm[0] - m_all), c1 = expf(wm[1] - m_all), c2 = expf(wm[2] - m_all), c3 = expf(wm[3] - m_all);
        float l_all = wl[0] * c0 + wl[1] * c1 + wl[2] * c2 + wl[3] * c3;
        float inv_l = 1.0f / l_all;
        float* op = out + ((size_t)t * n_head + h) * dim;
        for (int c = 0; c < 4; ++c) {
            int d = lane * 4 + c;
            op[d] = (wo[0][d] * c0 + wo[1][d] * c1 + wo[2][d] * c2 + wo[3][d] * c3) * inv_l;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128)
ink_flash_gqa3_kernel(const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
                      const float* __restrict__ rel_bias,
                      const void* __restrict__ keys, const void* __restrict__ vals,
                      float* __restrict__ out,
                      int n_head, int n_kv, int dim, int n_rel, int extent, int window,
                      int ring, int kv_fmt, float q_scale, long long pos0, int rows) {
    int g = (int)blockIdx.x, t = (int)blockIdx.y;
    if (g >= n_kv || t >= rows) return;
    int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    long long p = pos0 + t;
    long long lo = (window > 0 && p - window + 1 > 0) ? (p - window + 1) : 0;
    int nk = (int)(p - lo + 1);

    float ql[3][4], rl[3], sk[3], m_w[3], l_w[3], o_w[3][4];
#pragma unroll
    for (int hp = 0; hp < 3; ++hp) {
        int h = g * 3 + hp;
        const float* qp = q + ((size_t)t * n_head + h) * dim;
        const float* rp = r + ((size_t)t * n_head + h) * n_rel;
        sk[hp] = sink[(size_t)t * n_head + h];
#pragma unroll
        for (int c = 0; c < 4; ++c) { ql[hp][c] = qp[lane * 4 + c] * q_scale; o_w[hp][c] = 0.0f; }
        rl[hp] = (lane < n_rel) ? rp[lane] : 0.0f;
        m_w[hp] = 0.0f;
        l_w[hp] = (warp == 0) ? 1.0f : 0.0f;
    }

    for (int j = warp; j < nk; j += 4) {
        long long kp = lo + j;
        long long row = (ring > 0) ? (kp % ring) : kp;
        float kv[4], vv[4];
        load_kv_elem(keys, kv_fmt, row, n_kv, dim, g, lane, 0, kv);
        load_kv_elem(vals, kv_fmt, row, n_kv, dim, g, lane, 1, vv);
        long long dist = p - kp;
        float rb = (lane < n_rel && dist < extent) ? rel_bias[(size_t)dist * n_rel + lane] : 0.0f;
#pragma unroll
        for (int hp = 0; hp < 3; ++hp) {
            float dot = ql[hp][0] * kv[0] + ql[hp][1] * kv[1] + ql[hp][2] * kv[2] + ql[hp][3] * kv[3] + rb * rl[hp];
            float sc = warp_sum(dot) - sk[hp];
            float mn = fmaxf(m_w[hp], sc), corr = expf(m_w[hp] - mn), pw = expf(sc - mn);
            l_w[hp] = l_w[hp] * corr + pw;
#pragma unroll
            for (int c = 0; c < 4; ++c) o_w[hp][c] = o_w[hp][c] * corr + pw * vv[c];
            m_w[hp] = mn;
        }
    }

    __shared__ float wm[4][3], wl[4][3], wo[4][3][128];
    if (lane == 0) {
#pragma unroll
        for (int hp = 0; hp < 3; ++hp) { wm[warp][hp] = m_w[hp]; wl[warp][hp] = l_w[hp]; }
    }
#pragma unroll
    for (int hp = 0; hp < 3; ++hp)
#pragma unroll
        for (int c = 0; c < 4; ++c) wo[warp][hp][lane * 4 + c] = o_w[hp][c];
    __syncthreads();
    if (warp < 3) {
        int hp = warp;
        float m_all = fmaxf(fmaxf(wm[0][hp], wm[1][hp]), fmaxf(wm[2][hp], wm[3][hp]));
        float c0 = expf(wm[0][hp] - m_all), c1 = expf(wm[1][hp] - m_all), c2 = expf(wm[2][hp] - m_all), c3 = expf(wm[3][hp] - m_all);
        float inv_l = 1.0f / (wl[0][hp] * c0 + wl[1][hp] * c1 + wl[2][hp] * c2 + wl[3][hp] * c3);
        float* op = out + ((size_t)t * n_head + (g * 3 + hp)) * dim;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            int d = lane * 4 + c;
            op[d] = (wo[0][hp][d] * c0 + wo[1][hp][d] * c1 + wo[2][hp][d] * c2 + wo[3][hp][d] * c3) * inv_l;
        }
    }
}

// Tiled prefill attention (issue #22), the port of the reference's tile: one block owns a tile of query rows AND
// one key head, walks the ring in 32-key tiles, and dequantises each key once into shared memory
// (poly/inkling2.cu:2213-2226 ink_flash_kernel does the same with 64 keys of __half and 64 rows).  What today's
// ink_flash_gqa3_kernel does per (row, key head) - one block, whole key range from global - this block does for
// 16 rows at once, so the ring is read once a tile instead of once a row.
// The arithmetic is the SAME, not merely close: each row keeps four partial online-softmax states, partial P takes
// the keys j = P, P+4, ... of that row's [lo_row, p_row] range in increasing j, and the four are merged with the
// same correction factors - which is exactly the four warps of ink_flash_gqa3_kernel.  A 32-key tile only decides
// WHICH j a partial visits next; every key of a row's range is still visited once, in the same order, and no key
// outside the range is ever touched (no -inf padding is added to the sums).  So the output is bit-identical.
// Grid: (row tiles, n_kv), 512 threads = 16 warps = 16 rows a block.
#define INK_FLASH_TILE 32

// One key step of one row for partial P (a literal, so every state stays a register): the body of ink_flash_gqa3_kernel.
#define INK_GQA3T_KEYS(P) \
    for (int jj = jlo + ((P + 4 - ph) & 3); jj < jhi; jj += 4) { \
        const long long kp = lo_row + jj; \
        const int s = (int)(kp - kts); \
        const float4 kf = sK[s][lane]; \
        const float4 vf = sV[s][lane]; \
        const long long dist = p_row - kp; \
        const float rb = (lane < n_rel && dist < extent) ? rel_bias[(size_t)dist * n_rel + lane] : 0.0f; \
        _Pragma("unroll") \
        for (int hp = 0; hp < 3; ++hp) { \
            const float dot = ql[hp][0] * kf.x + ql[hp][1] * kf.y + ql[hp][2] * kf.z + ql[hp][3] * kf.w + rb * rl[hp]; \
            const float sc = warp_sum(dot) - skv[hp]; \
            const float mn = fmaxf(pm[P][hp], sc), corr = expf(pm[P][hp] - mn), pw = expf(sc - mn); \
            pl[P][hp] = pl[P][hp] * corr + pw; \
            po[P][hp][0] = po[P][hp][0] * corr + pw * vf.x; \
            po[P][hp][1] = po[P][hp][1] * corr + pw * vf.y; \
            po[P][hp][2] = po[P][hp][2] * corr + pw * vf.z; \
            po[P][hp][3] = po[P][hp][3] * corr + pw * vf.w; \
            pm[P][hp] = mn; \
        } \
    }

extern "C" __global__ void __launch_bounds__(512, 1)
ink_flash_gqa3_tile_kernel(const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
                           const float* __restrict__ rel_bias,
                           const void* __restrict__ keys, const void* __restrict__ vals,
                           float* __restrict__ out,
                           int n_head, int n_kv, int dim, int n_rel, int extent, int window,
                           int ring, int kv_fmt, float q_scale, long long pos0, int rows) {
    __shared__ __align__(16) float4 sK[INK_FLASH_TILE][32];
    __shared__ __align__(16) float4 sV[INK_FLASH_TILE][32];
    const int g = (int)blockIdx.y;                            // key head: the block covers its 3 query heads
    const int tile_i = (int)gridDim.x - 1 - (int)blockIdx.x;   // the tiles that read the most keys start first
    const int nwarps = (int)(blockDim.x >> 5);
    const int warp = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31);
    const int t0 = tile_i * nwarps;
    const int t = t0 + warp;
    const long long hi = pos0 + (long long)((t0 + nwarps < rows) ? (t0 + nwarps) : rows);
    const long long kend = pos0 + (long long)rows;            // the ring is written up to here, never past it
    const long long lo_min = (window > 0) ? ((long long)pos0 + t0 - window + 1) : 0LL;
    long long kts = (lo_min / INK_FLASH_TILE) * INK_FLASH_TILE;
    if (kts < 0) kts = 0;

    float ql[3][4], rl[3], skv[3];
    float pm[4][3], pl[4][3], po[4][3][4];   // one softmax per (partial, head), as wm/wl/wo are per (warp, head)
#pragma unroll
    for (int pp = 0; pp < 4; ++pp) {
#pragma unroll
        for (int hh = 0; hh < 3; ++hh) {
            pm[pp][hh] = 0.0f;
            pl[pp][hh] = (pp == 0) ? 1.0f : 0.0f;   // partial 0 carries the virtual sink exp(0 - m) = 1, as warp 0 does today
#pragma unroll
            for (int cc = 0; cc < 4; ++cc) po[pp][hh][cc] = 0.0f;
        }
    }
    if (t < rows) {
#pragma unroll
        for (int hp = 0; hp < 3; ++hp) {
            const int h = g * 3 + hp;
            const float* qp = q + ((size_t)t * n_head + h) * dim;
            const float* rp = r + ((size_t)t * n_head + h) * n_rel;
            skv[hp] = sink[(size_t)t * n_head + h];
#pragma unroll
            for (int cc = 0; cc < 4; ++cc) ql[hp][cc] = qp[lane * 4 + cc] * q_scale;
            rl[hp] = (lane < n_rel) ? rp[lane] : 0.0f;
        }
    }
    const long long p_row = pos0 + t;
    const long long lo_row = (window > 0 && p_row - window + 1 > 0) ? (p_row - window + 1) : 0LL;
    const int nk_row = (int)(p_row - lo_row + 1);

    for (; kts < hi; kts += INK_FLASH_TILE) {
        __syncthreads();   // every warp is done with the previous tile
        for (int s = warp; s < INK_FLASH_TILE; s += nwarps) {
            const long long kp = kts + s;
            float kk[4], vv[4];
            if (kp < kend) {
                const long long cell = (ring > 0) ? (kp % ring) : kp;
                load_kv_elem(keys, kv_fmt, cell, n_kv, dim, g, lane, 0, kk);
                load_kv_elem(vals, kv_fmt, cell, n_kv, dim, g, lane, 1, vv);
            } else {
                kk[0] = kk[1] = kk[2] = kk[3] = 0.0f;
                vv[0] = vv[1] = vv[2] = vv[3] = 0.0f;
            }
            sK[s][lane] = make_float4(kk[0], kk[1], kk[2], kk[3]);
            sV[s][lane] = make_float4(vv[0], vv[1], vv[2], vv[3]);
        }
        __syncthreads();   // the tile is ready
        if (t < rows) {
            const int jlo = (kts > lo_row) ? (int)(kts - lo_row) : 0;
            long long jhi_l = kts + INK_FLASH_TILE - lo_row;
            if (jhi_l > (long long)nk_row) jhi_l = (long long)nk_row;
            const int jhi = (jhi_l > 0) ? (int)jhi_l : 0;
            if (jhi > jlo) {
                const int ph = jlo & 3;
                INK_GQA3T_KEYS(0)
                INK_GQA3T_KEYS(1)
                INK_GQA3T_KEYS(2)
                INK_GQA3T_KEYS(3)
            }
        }
    }
    if (t < rows) {
#pragma unroll
        for (int hp = 0; hp < 3; ++hp) {
            const float m_all = fmaxf(fmaxf(pm[0][hp], pm[1][hp]), fmaxf(pm[2][hp], pm[3][hp]));
            const float c0 = expf(pm[0][hp] - m_all), c1 = expf(pm[1][hp] - m_all), c2 = expf(pm[2][hp] - m_all), c3 = expf(pm[3][hp] - m_all);
            const float inv_l = 1.0f / (pl[0][hp] * c0 + pl[1][hp] * c1 + pl[2][hp] * c2 + pl[3][hp] * c3);
            float* op = out + ((size_t)t * n_head + (g * 3 + hp)) * dim + lane * 4;
            op[0] = (po[0][hp][0] * c0 + po[1][hp][0] * c1 + po[2][hp][0] * c2 + po[3][hp][0] * c3) * inv_l;
            op[1] = (po[0][hp][1] * c0 + po[1][hp][1] * c1 + po[2][hp][1] * c2 + po[3][hp][1] * c3) * inv_l;
            op[2] = (po[0][hp][2] * c0 + po[1][hp][2] * c1 + po[2][hp][2] * c2 + po[3][hp][2] * c3) * inv_l;
            op[3] = (po[0][hp][3] * c0 + po[1][hp][3] * c1 + po[2][hp][3] * c2 + po[3][hp][3] * c3) * inv_l;
        }
    }
}
#undef INK_GQA3T_KEYS

// ---------------------------------------------------------------------------------------------
// Tensor-core prefill attention (issue #34): the port of poly/inkling2.cu:2214-2443 ink_flash_kernel
// without LEAN, the shape sm_86 keeps (flash_lean(), poly/inkling2.cu:4284-4293, is sm_80 only).
// A block takes INK_TC_TOKENS (64) rows of one key head, a warp 16 of them for one of the head's 3
// query heads - 4 sub-groups x 3 heads = 12 warps = 384 threads, the reference's
// __launch_bounds__(TOKENS / 16 * G * 32, 1) (poly/inkling2.cu:2214) - and the keys go INK_TC_KEYS
// (64) at a time in two buffers of halves: cp.async for fp16 rows, a dequantising store for the
// quantised ones.  ldmatrix.x4 brings the K and V fragments of mma.m16n8k16 (halves in, floats
// accumulated) and each row's softmax stays in the registers.  The arithmetic is the reference's, in
// its order: the query rounded to halves with NO scale (poly/inkling2.cu:2234-2246), its product with
// the key summed in floats and times q_scale (2387), plus the bias by distance summed in floats in
// the same order and minus the sink (2376-2388), the weight rounded to a half for the values' product
// and summed as that half (2409-2412), and the softmax with one more term of score 0 (2431).
// So the output is NOT bit-identical to ink_flash_exact_kernel: q and the weights are rounded to
// halves.  The self-test prints the gap per KV layout.
// Differences from the reference, both forced by this engine: the KV cache has five layouts here, so
// every fetched tile is dequantised to halves on the way into shared memory (the reference's
// kv8 / kvq8 / kvv4 / fp16 branches, poly/inkling2.cu:2266-2326) and the pull index is the ring's
// cell; and there is no gate argument - ink_mul_sigmoid_kernel applies the gate after attention, as
// it does for the SIMT kernels.  Without LEAN there is no bias table in shared memory, no tile is
// skipped and blocks run in plain order, which is what the reference launches on sm_86.
#define INK_TC_KEYS 64      // kFlashKeys (poly/inkling2.cu:2204)
#define INK_TC_ROW 136      // kFlashRow: 128 halves + 8, so ldmatrix's 8 rows leave one bank group
#define INK_TC_TOKENS 64    // flash_tokens(false) (poly/inkling2.cu:2205)
#define INK_TC_NR 16        // kFlashRel
#define INK_TC_DIM 128
#define INK_TC_WARPS (INK_TC_TOKENS / 16 * 3)
#define INK_TC_THREADS (INK_TC_WARPS * 32)
// a block's shared memory: keys and values of both buffers, then the block's r (flash_smem, 2208-2211,
// for G = 3 without LEAN): 4 * 64 * 136 * 2 + 64 * 3 * 16 * 4 = 81,920 bytes
#define INK_TC_SMEM (4 * INK_TC_KEYS * INK_TC_ROW * 2 + INK_TC_TOKENS * 3 * INK_TC_NR * 4)

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
// two floats rounded to halves, low first (ink_h2, poly/inkling2.cu:2161)
__device__ __forceinline__ uint32_t ink_tc_h2(float lo, float hi) {
    return (uint32_t)f32_to_f16(lo) | ((uint32_t)f32_to_f16(hi) << 16);
}

// c += a * b: halves in, floats accumulated (ink_mma, poly/inkling2.cu:2135-2145, the sm_80 branch)
__device__ __forceinline__ void ink_tc_mma(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// four 8 x 16-byte matrices of shared halves as a thread's fragment (ink_ldsm4, poly/inkling2.cu:2151)
__device__ __forceinline__ void ink_tc_ldsm4(uint32_t* r, const uint16_t* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((uint32_t)__cvta_generic_to_shared(p))
                 : "memory");
}
__device__ __forceinline__ void ink_tc_ldsm4t(uint32_t* r, const uint16_t* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((uint32_t)__cvta_generic_to_shared(p))
                 : "memory");
}

// 16 bytes global -> shared, zeros where whole is false (ink_cp16, poly/inkling2.cu:2170)
__device__ __forceinline__ void ink_tc_cp16(uint16_t* dst, const uint16_t* src, int whole) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src), "r"(whole ? 16 : 0));
}
__device__ __forceinline__ void ink_tc_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int ahead> __device__ __forceinline__ void ink_tc_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(ahead));
}

// Eight halves of one head of a key or a value row, as the four 32-bit words a uint4 store takes:
// load_kv_elem's four values a thread widen to eight (a 16-byte shared store), the same layouts and
// the same dequantisation order the one-row kernels use.  fp16 (kv_fmt 0) does not come here: its
// rows are 16 bytes of the cache and go by cp.async.
__device__ __forceinline__ void ink_tc_kv8(const void* cache, int kv_fmt, long long cell, int n_kv, int g,
                                           int c, int is_v, uint32_t h[4]) {
    h[0] = h[1] = h[2] = h[3] = 0u;
    if (kv_fmt == 1) {   // FP8 E4M3: a float scale a head (load_kv_elem's kv_fmt 1)
        const size_t rb = (size_t)n_kv * INK_TC_DIM + (size_t)n_kv * 4;
        const uint8_t* r = (const uint8_t*)cache + (size_t)cell * rb;
        const float sc = *(const float*)(r + (size_t)n_kv * INK_TC_DIM + g * 4);
        const uint2 q = *(const uint2*)(r + (size_t)g * INK_TC_DIM + c);
        const uint8_t* b = (const uint8_t*)&q;
#pragma unroll
        for (int e = 0; e < 4; ++e) h[e] = ink_tc_h2(e4m3_val(b[2 * e]) * sc, e4m3_val(b[2 * e + 1]) * sc);
    } else if (kv_fmt == 4 || (kv_fmt == 3 && is_v)) {   // 4-bit codes, a half scale a 32 values
        const size_t rb = (size_t)n_kv * (INK_TC_DIM >> 1) + (size_t)n_kv * (INK_TC_DIM >> 5) * 2;
        const uint8_t* r = (const uint8_t*)cache + (size_t)cell * rb;
        const size_t at = (size_t)g * INK_TC_DIM + c;
        const float d = f16_to_f32(((const uint16_t*)(r + (size_t)n_kv * (INK_TC_DIM >> 1)))[at >> 5]);
        const uint32_t w4 = *(const uint32_t*)(r + (at >> 1));
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t by = (w4 >> (8 * e)) & 0xffu;
            h[e] = ink_tc_h2((float)((int)(by & 15u) - 7) * d, (float)((int)((by >> 4) & 15u) - 7) * d);
        }
    } else {   // Q8_0 codes (and K8V4's keys): a half scale a 32 values
        const size_t rb = (size_t)n_kv * INK_TC_DIM + (size_t)n_kv * (INK_TC_DIM >> 5) * 2;
        const uint8_t* r = (const uint8_t*)cache + (size_t)cell * rb;
        const size_t at = (size_t)g * INK_TC_DIM + c;
        const float d = f16_to_f32(((const uint16_t*)(r + (size_t)n_kv * INK_TC_DIM))[at >> 5]);
        const uint2 q = *(const uint2*)(r + at);
        const int8_t* b = (const int8_t*)&q;
#pragma unroll
        for (int e = 0; e < 4; ++e) h[e] = ink_tc_h2((float)b[2 * e] * d, (float)b[2 * e + 1] * d);
    }
}

// The reference's kernel: fragment layouts are PTX's for mma.m16n8k16, a thread holds rows gid and
// gid + 8 and columns 2 tig and 2 tig + 1 of each block of 8 (poly/inkling2.cu:2228-2229).
extern "C" __global__ void __launch_bounds__(INK_TC_THREADS, 1)
ink_flash_tc_kernel(const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
                    const float* __restrict__ rel_bias,
                    const void* __restrict__ keys, const void* __restrict__ vals,
                    float* __restrict__ out,
                    int n_head, int n_kv, int dim, int n_rel, int extent, int window,
                    int ring, int kv_fmt, float q_scale, long long pos0, int rows) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    extern __shared__ __align__(16) uint16_t ink_tc_sm[];
    uint16_t(*ks)[INK_TC_KEYS][INK_TC_ROW] = (uint16_t(*)[INK_TC_KEYS][INK_TC_ROW])ink_tc_sm;
    uint16_t(*vs)[INK_TC_KEYS][INK_TC_ROW] = (uint16_t(*)[INK_TC_KEYS][INK_TC_ROW])(ink_tc_sm + 2 * INK_TC_KEYS * INK_TC_ROW);
    float(*rs)[3][INK_TC_NR] = (float(*)[3][INK_TC_NR])(ink_tc_sm + 4 * INK_TC_KEYS * INK_TC_ROW);
    const int g = (int)blockIdx.y, t0 = (int)blockIdx.x * INK_TC_TOKENS;
    const int lane = (int)(threadIdx.x & 31u), w = (int)(threadIdx.x >> 5);
    const int gid = lane >> 2, tig = lane & 3, hg = w % 3, sub = w / 3, head = g * 3 + hg;
    const int tok[2] = {t0 + 16 * sub + gid, t0 + 16 * sub + gid + 8};
    // the block's r, [token of the block][head of 3][NR] (poly/inkling2.cu:2230-2233)
    for (int i = (int)threadIdx.x; i < INK_TC_TOKENS * 3 * INK_TC_NR; i += INK_TC_THREADS) {
        const int tt = t0 + i / (3 * INK_TC_NR);
        rs[i / (3 * INK_TC_NR)][(i / INK_TC_NR) % 3][i % INK_TC_NR] =
            tt < rows ? r[((size_t)tt * n_head + g * 3 + (i / INK_TC_NR) % 3) * INK_TC_NR + i % INK_TC_NR] : 0.0f;
    }
    uint32_t qa[8][4];   // a block of 16 values a step, the query rounded to halves and NOT scaled
#pragma unroll
    for (int k = 0; k < 8; ++k)
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                float2 x = make_float2(0.0f, 0.0f);
                if (tok[i] < rows)
                    x = *(const float2*)(q + ((size_t)tok[i] * n_head + head) * INK_TC_DIM + 16 * k + 8 * hi + 2 * tig);
                qa[k][i + 2 * hi] = ink_tc_h2(x.x, x.y);
            }
    float skv[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) skv[i] = tok[i] < rows ? sink[(size_t)tok[i] * n_head + head] : 0.0f;
    float o[16][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
#pragma unroll
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    // the block's rows attend positions [lo, hi): from the first row's window edge to the last row (2252-2253)
    const long long hi = pos0 + (long long)((t0 + INK_TC_TOKENS < rows) ? (t0 + INK_TC_TOKENS) : rows);
    const long long lo = (window > 0) ? (((long long)(pos0 + t0 - window + 1) > 0) ? (long long)(pos0 + t0 - window + 1) : 0LL) : 0LL;
    const uint16_t* kc = (const uint16_t*)keys;
    const uint16_t* vc = (const uint16_t*)vals;
    const int tf = (int)threadIdx.x;
    const auto fetch = [&](int buf, long long k0) {
        for (int i = tf; i < INK_TC_KEYS * (INK_TC_DIM / 8); i += INK_TC_THREADS) {
            const int kx = i / (INK_TC_DIM / 8), c = 8 * (i % (INK_TC_DIM / 8));
            const long long key = k0 + kx;
            const int whole = (key >= lo && key < hi) ? 1 : 0;   // the others are zeros, which no weight reads
            if (kv_fmt == 0) {   // fp16: the row's 16 bytes straight from the ring
                const size_t at = whole ? (size_t)(((ring > 0) ? (key % ring) : key) * n_kv + g) * INK_TC_DIM + c : 0;
                ink_tc_cp16(&ks[buf][kx][c], kc + at, whole);
                ink_tc_cp16(&vs[buf][kx][c], vc + at, whole);
                continue;
            }
            uint4 kh = make_uint4(0u, 0u, 0u, 0u), vh = make_uint4(0u, 0u, 0u, 0u);
            if (whole) {
                const long long cell = (ring > 0) ? (key % ring) : key;
                uint32_t hk[4], hv[4];
                ink_tc_kv8(keys, kv_fmt, cell, n_kv, g, c, 0, hk);
                ink_tc_kv8(vals, kv_fmt, cell, n_kv, g, c, 1, hv);
                kh = make_uint4(hk[0], hk[1], hk[2], hk[3]);
                vh = make_uint4(hv[0], hv[1], hv[2], hv[3]);
            }
            *(uint4*)&ks[buf][kx][c] = kh;
            *(uint4*)&vs[buf][kx][c] = vh;
        }
        ink_tc_cp_commit();
    };
    const long long first = (lo / INK_TC_KEYS) * INK_TC_KEYS;
    fetch(0, first);
    int buf = 0;
    for (long long k0 = first; k0 < hi; k0 += INK_TC_KEYS, buf ^= 1) {
        __syncthreads();   // the buffer the last tile was worked on in is free (and rs is written)
        if (k0 + INK_TC_KEYS < hi) {
            fetch(buf ^ 1, k0 + INK_TC_KEYS);
            ink_tc_cp_wait<1>();
        } else {
            ink_tc_cp_wait<0>();
        }
        __syncthreads();
        float s[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; k += 2) {
                uint32_t b[4];   // keys 8 n.., values 16 k.. and 16 (k + 1)..
                ink_tc_ldsm4(b, &ks[buf][8 * n + (lane & 7)][16 * k + 8 * (lane >> 3)]);
                ink_tc_mma(s[n], qa[k], b);
                ink_tc_mma(s[n], qa[k + 1], b + 2);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const long long own = pos0 + tok[i];   // the row's token attends positions (own - window, own]
            const float* rp = &rs[16 * sub + gid + 8 * i][hg][0];
            float rw[INK_TC_NR];
#pragma unroll
            for (int q = 0; q < INK_TC_NR; ++q) rw[q] = rp[q];
            float mx = -INFINITY;
#pragma unroll
            for (int n = 0; n < 8; ++n)
#pragma unroll
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    const long long key = k0 + 8 * n + 2 * tig + (j & 1);
                    // without LEAN every score of every tile takes the test (the reference's `edge` is
                    // true here, poly/inkling2.cu:2345-2346)
                    float v = -INFINITY;
                    if (tok[i] < rows && key <= own && (window <= 0 || key > own - window)) {
                        const long long d = own - key;
                        float add = 0.0f;
                        if (d < extent) {
                            const float* col = rel_bias + (size_t)d * INK_TC_NR;
#pragma unroll
                            for (int qq = 0; qq < INK_TC_NR / 4; ++qq) {
                                const float4 c4 = *(const float4*)(col + 4 * qq);
                                add += c4.x * rw[4 * qq];
                                add += c4.y * rw[4 * qq + 1];
                                add += c4.z * rw[4 * qq + 2];
                                add += c4.w * rw[4 * qq + 3];
                            }
                        }
                        v = s[n][j] * q_scale;
                        v += add - skv[i];
                    }
                    s[n][j] = v;
                    mx = fmaxf(mx, v);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float now = fmaxf(m[i], mx), base = (now == -INFINITY) ? 0.0f : now;
            const float f = expf(m[i] - base);
            m[i] = now;
            l[i] *= f;
#pragma unroll
            for (int n = 0; n < 16; ++n) { o[n][2 * i] *= f; o[n][2 * i + 1] *= f; }
#pragma unroll
            for (int n = 0; n < 8; ++n)
#pragma unroll
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    s[n][j] = f16_to_f32(f32_to_f16(expf(s[n][j] - base)));   // the weight the values get
                    l[i] += s[n][j];
                }
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {   // keys 16 k..: the weights as an A fragment
            const uint32_t pa[4] = {ink_tc_h2(s[2 * k][0], s[2 * k][1]), ink_tc_h2(s[2 * k][2], s[2 * k][3]),
                                    ink_tc_h2(s[2 * k + 1][0], s[2 * k + 1][1]), ink_tc_h2(s[2 * k + 1][2], s[2 * k + 1][3])};
#pragma unroll
            for (int n = 0; n < 16; n += 2) {
                uint32_t b[4];   // keys 16 k.., values 8 n.. and 8 (n + 1)..
                ink_tc_ldsm4t(b, &vs[buf][16 * k + (lane & 7) + 8 * ((lane >> 3) & 1)][8 * n + 8 * (lane >> 4)]);
                ink_tc_mma(o[n], pa, b);
                ink_tc_mma(o[n + 1], pa, b + 2);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        if (tok[i] >= rows) continue;
        const float inv = 1.0f / (l[i] + expf(0.0f - m[i]));   // the term of score 0, against the row's top
        const size_t at = ((size_t)tok[i] * n_head + head) * INK_TC_DIM + 2 * tig;
#pragma unroll
        for (int n = 0; n < 16; ++n)
#pragma unroll
            for (int e = 0; e < 2; ++e) out[at + 8 * n + e] = o[n][2 * i + e] * inv;
    }
#else
    (void)q; (void)r; (void)sink; (void)rel_bias; (void)keys; (void)vals; (void)out;
    (void)n_head; (void)n_kv; (void)dim; (void)n_rel; (void)extent; (void)window;
    (void)ring; (void)kv_fmt; (void)q_scale; (void)pos0; (void)rows;   // below sm_80: no launch site picks it
#endif
}
#endif

extern "C" __global__ void route_rows_ring_kernel(
    const float* __restrict__ logits, int n_expert, int n_used, int rows,
    const float* __restrict__ bias, float w_scale,
    int32_t* __restrict__ ids, float* __restrict__ w,
    const uint64_t* __restrict__ slots, int skip_from, int layer,
    const float* __restrict__ x, float* __restrict__ hx, int n_embd,
    ExpertBell* __restrict__ bell, uint32_t* __restrict__ seq, int32_t* __restrict__ uses) {
    int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (warp < rows) {
        const float* lg = logits + (size_t)warp * n_expert;
        float p[16], pick[16];
        for (int k = 0; k < 16; ++k) {
            int e = lane + k * 32;
            float s = (e < n_expert) ? (1.0f / (1.0f + expf(-lg[e]))) : -INFINITY;
            p[k] = s;
            pick[k] = (e < n_expert) ? (s + (bias ? bias[e] : 0.0f)) : -INFINITY;
        }
        float sum = 0.0f, mine = 0.0f;
        int my_id = 0;
        for (int j = 0; j < n_used; ++j) {
            float best = -INFINITY;
            int at = n_expert;
            for (int k = 0; k < 16; ++k)
                if (pick[k] > best) { best = pick[k]; at = lane + k * 32; }
            for (int o = 16; o > 0; o >>= 1) {
                float b = __shfl_xor_sync(0xffffffffu, best, o);
                int a = __shfl_xor_sync(0xffffffffu, at, o);
                if (b > best || (b == best && a < at)) { best = b; at = a; }
            }
            int none = (at >= n_expert);
            if (none) at = 0;
            float pw = 0.0f;
            for (int k = 0; k < 16; ++k)
                if (lane + k * 32 == at) { pw = p[k]; pick[k] = -INFINITY; }
            pw = __shfl_sync(0xffffffffu, pw, at & 31);
            if (none) pw = 0.0f;
            sum += pw;
            if (lane == j) { mine = pw; my_id = at; }
        }
        if (lane < n_used) {
            ids[warp * n_used + lane] = my_id;
            w[warp * n_used + lane] = (mine / (sum + 1e-20f)) * w_scale;
            if (uses && my_id >= 0 && my_id < n_expert) atomicAdd(&uses[my_id], 1);
        }
    }
    __syncthreads();
    if (!bell || !seq) return;
    __shared__ int jobs;
    __shared__ int32_t se[64];
    __shared__ float sw[64];
    __shared__ int16_t sr[64];
    if (tid == 0) {
        int j = 0;
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < n_used && j < 64; ++k) {
                int id = ids[r * n_used + k];
                if (id >= 0 && id < n_expert && slots[id] == 0 && k < skip_from) {
                    se[j] = id; sw[j] = w[r * n_used + k]; sr[j] = (int16_t)r;
                    ++j;
                }
            }
        }
        jobs = j;
    }
    __syncthreads();
    if (jobs == 0) {
        if (tid == 0) seq[1] = 0;
        return;
    }
    if (tid < jobs) {
        bell->e[tid] = se[tid];
        bell->w[tid] = sw[tid];
        bell->row[tid] = sr[tid];
    }
    int total = rows * n_embd;
    for (int i = tid; i < total; i += (int)blockDim.x) hx[i] = x[i];
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        bell->layer = layer;
        bell->n = jobs;
        bell->rows = rows;
        __threadfence_system();
        uint32_t s = ++seq[0];
        bell->ring = s;
        __threadfence_system();
        seq[1] = s;
    }
}

extern "C" __global__ void bell_sum_add_kernel(
    const float* __restrict__ moe_out, const float* __restrict__ w, float* __restrict__ acc,
    int n, int n_used, int rows, const ExpertBell* bell, const uint32_t* __restrict__ seq, const float* __restrict__ hy) {
    uint32_t s = seq ? seq[1] : 0u;
    if (threadIdx.x == 0 && s != 0u && bell) {
        while (bell->ack < s && !bell->abort_flag) {
            __nanosleep(500);
            __threadfence_system();
        }
    }
    __syncthreads();
    if (s != 0u) __threadfence_system();
    int total = rows * n;
    for (int idx = (int)threadIdx.x; idx < total; idx += (int)blockDim.x) {
        int r = (rows == 1) ? 0 : (idx / n);
        int i = (rows == 1) ? idx : (idx - r * n);
        float t = 0.0f;
        if (moe_out) {
            const float* xr = moe_out + (size_t)r * n_used * n;
            const float* wr = w + (size_t)r * n_used;
            for (int k = 0; k < n_used; ++k) t += wr[k] * xr[(size_t)k * n + i];
        }
        acc[idx] = (s != 0u && hy) ? (t + *(volatile const float*)(hy + idx)) : t;
    }
}

extern "C" __global__ void route_rows_only_kernel(
    const float* __restrict__ logits, int n_expert, int n_used, int rows,
    const float* __restrict__ bias, float w_scale,
    int32_t* __restrict__ ids, float* __restrict__ w, int32_t* __restrict__ uses) {
    int r = (int)blockIdx.x;
    int lane = (int)threadIdx.x & 31;
    if (r >= rows) return;
    const float* lg = logits + (size_t)r * n_expert;
    float p[16], pick[16];
    for (int k = 0; k < 16; ++k) {
        int e = lane + k * 32;
        float s = (e < n_expert) ? (1.0f / (1.0f + expf(-lg[e]))) : -INFINITY;
        p[k] = s;
        pick[k] = (e < n_expert) ? (s + (bias ? bias[e] : 0.0f)) : -INFINITY;
    }
    float sum = 0.0f, mine = 0.0f;
    int my_id = 0;
    for (int j = 0; j < n_used; ++j) {
        float best = -INFINITY;
        int at = n_expert;
        for (int k = 0; k < 16; ++k)
            if (pick[k] > best) { best = pick[k]; at = lane + k * 32; }
        for (int o = 16; o > 0; o >>= 1) {
            float b = __shfl_xor_sync(0xffffffffu, best, o);
            int a = __shfl_xor_sync(0xffffffffu, at, o);
            if (b > best || (b == best && a < at)) { best = b; at = a; }
        }
        int none = (at >= n_expert);
        if (none) at = 0;
        float pw = 0.0f;
        for (int k = 0; k < 16; ++k)
            if (lane + k * 32 == at) { pw = p[k]; pick[k] = -INFINITY; }
        pw = __shfl_sync(0xffffffffu, pw, at & 31);
        if (none) pw = 0.0f;
        sum += pw;
        if (lane == j) { mine = pw; my_id = at; }
    }
    if (lane < n_used) {
        ids[r * n_used + lane] = my_id;
        w[r * n_used + lane] = (mine / (sum + 1e-20f)) * w_scale;
        if (uses && my_id >= 0 && my_id < n_expert) atomicAdd(&uses[my_id], 1);
    }
}

// Issue #10: route+pack in three launches, all on st_main, replacing one 256-thread block that did the
// count, the 128-expert prefix and the emit over every pick, and ended with __threadfence_system()
// after storing the counts and the header straight into host-mapped pinned memory.  The C++ reference
// never fences the routing path to the host: no __threadfence_system appears in any file of
// reference/polystrata-v3speed/engine/src/poly/prefill/ (perf/v3-speed, read here as the local
// snapshot perf500k/engine-src/prefill/) - the routing tables are built once, kernels write them
// where they are, and the host copy is read after a single stream sync (prefill.cpp:1647-1653,
// 5867-5871).  Same here: the counters and the header stay in device memory, the stream orders the
// pack behind the router, and two small cuMemcpyDtoHAsync calls fill the pinned host copies before the
// event the caller already syncs on.
// Each expert is owned by exactly one warp (grid: ceil(n_expert / 8) blocks of 256), so a pick's slot
// is a plain running count in ascending pick order - the same `slot[i] = fill[e]++` the reference
// builds serially (prefill.cpp:6121-6127), and therefore the same array, run to run.  Nothing here is
// an atomic and nothing is order-dependent on block scheduling.
// Layout is unchanged: resident picks (gu_slots[e] != 0) ascending from 0, then miss picks ascending
// from res_total; each expert's picks contiguous; pf_rows/pf_wts/pf_eid in the same positions.
// 1) count: one warp per expert ballots its picks, lane 0 stores the total
extern "C" __global__ void __launch_bounds__(256)
moe_pack_count_kernel(
    const int32_t* __restrict__ ids, int total, int n_expert, int32_t* __restrict__ d_cnt) {
    int warp = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31);
    int e = (int)blockIdx.x * (int)(blockDim.x >> 5) + warp;
    if (e >= n_expert) return;
    int c = 0;
    // Converged loop: lanes that fall past `total` vote with -1, so every ballot sees all 32 lanes.
    for (int i0 = 0; i0 < total; i0 += 32) {
        int i = i0 + lane;
        int ie = (i < total) ? ids[i] : -1;
        c += __popc(__ballot_sync(0xffffffffu, ie == e));
    }
    if (lane == 0) d_cnt[e] = c;
}

// 2) one block: the 128-expert two-segment exclusive scan.  Warp-wide inclusive scan of resident and
// miss counts separately, warp totals combined by one short pass in thread 0 (PR #8's shape, now
// reading the device counters instead of a shared histogram).  d_off[e] is expert e's first slot and
// d_hdr holds the two totals; the counts stay in d_cnt for the host copy.
extern "C" __global__ void __launch_bounds__(256)
moe_pack_prefix_kernel(
    const int32_t* __restrict__ d_cnt, int n_expert,
    const uint64_t* __restrict__ gu_slots,
    int32_t* __restrict__ d_off, int32_t* __restrict__ d_hdr) {
    __shared__ int32_t s_scan[64];
    __shared__ int32_t s_rt;
    int tid = (int)threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nwarp = (int)(blockDim.x >> 5);
    int ec = (tid < n_expert) ? d_cnt[tid] : 0;
    int res = (ec > 0 && tid < n_expert && gu_slots[tid] != 0ull) ? ec : 0;
    int mis = (ec > 0 && res == 0) ? ec : 0;
    int rs = res, ms = mis;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        int r = __shfl_up_sync(0xffffffffu, rs, o);
        int m = __shfl_up_sync(0xffffffffu, ms, o);
        if (lane >= o) { rs += r; ms += m; }
    }
    if (lane == 31) { s_scan[warp * 2] = rs; s_scan[warp * 2 + 1] = ms; }
    __syncthreads();
    if (tid == 0) {
        int ar = 0, am = 0;
        for (int w = 0; w < nwarp; ++w) {
            int t0 = s_scan[w * 2], t1 = s_scan[w * 2 + 1];
            s_scan[w * 2] = ar;
            s_scan[w * 2 + 1] = am;
            ar += t0;
            am += t1;
        }
        s_rt = ar;
        d_hdr[0] = ar;
        d_hdr[1] = am;
    }
    __syncthreads();
    // -1 for an expert this visit has no pick of: the emit never writes it (its ballot is empty).
    if (tid < n_expert) {
        d_off[tid] = (res > 0) ? (s_scan[warp * 2] + rs - res)
                   : (mis > 0) ? (s_rt + s_scan[warp * 2 + 1] + ms - mis) : -1;
    }
}

// 3) emit: the same per-expert ballot, each matching pick writing at d_off[e] + its rank among that
// expert's earlier picks, so within an expert the picks stay in ascending pick order.
extern "C" __global__ void __launch_bounds__(256)
moe_pack_emit_kernel(
    const int32_t* __restrict__ ids, const float* __restrict__ wts,
    int total, int n_used, int n_expert,
    int32_t* __restrict__ pf_rows, float* __restrict__ pf_wts, int32_t* __restrict__ pf_eid,
    const int32_t* __restrict__ d_off) {
    int warp = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31);
    int e = (int)blockIdx.x * (int)(blockDim.x >> 5) + warp;
    if (e >= n_expert) return;
    int pos = d_off[e];
    // Converged loop: lanes past `total` vote with -1 and write nothing, so the ballot always has all 32
    // lanes and `pos` stays the warp's uniform running count.
    for (int i0 = 0; i0 < total; i0 += 32) {
        int i = i0 + lane;
        int ie = (i < total) ? ids[i] : -1;
        unsigned m = __ballot_sync(0xffffffffu, ie == e);
        if (i < total && ((m >> lane) & 1u)) {
            int p = pos + __popc(m & ((1u << lane) - 1u));
            pf_rows[p] = i / n_used;
            pf_wts[p] = wts[i];
            pf_eid[p] = e;
        }
        pos += __popc(m);
    }
}

extern "C" __global__ void moe_sum_add_prefill_kernel(
    const float* __restrict__ moe_out, const float* __restrict__ w,
    const float* __restrict__ hy, float* __restrict__ acc,
    int n, int n_used, int rows) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)rows * n) return;
    int r = (int)(idx / n);
    int i = (int)(idx - (size_t)r * n);
    float t = 0.0f;
    if (moe_out) {
        const float* xr = moe_out + (size_t)r * n_used * n;
        const float* wr = w + (size_t)r * n_used;
        for (int k = 0; k < n_used; ++k) t += wr[k] * xr[(size_t)k * n + i];
    }
    acc[idx] = hy ? (t + hy[idx]) : t;
}

extern "C" __global__ void decay_uses_kernel(int32_t* __restrict__ uses, int n) {
    int i = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) uses[i] >>= 1;
}

extern "C" __global__ void ink_softcap_kernel(float* __restrict__ logits, int n_keep, int n_all, int rows, float cap) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)rows * n_all) return;
    int col = (int)(idx % n_all);
    logits[idx] = (col < n_keep) ? (cap * tanhf(logits[idx] / cap)) : -INFINITY;
}

extern "C" __global__ void argmax_f32_kernel(const float* __restrict__ x, int32_t* __restrict__ out_id, int n, int stride, int rows) {
    int r = (int)blockIdx.x;
    if (r >= rows) return;
    const float* row = x + (size_t)r * stride;
    int tid = (int)threadIdx.x;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = tid; i < n; i += (int)blockDim.x) {
        float v = row[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    __syncthreads();
    if (tid == 0) {
        float v = -INFINITY; int ix = 0;
        for (int w = 0; w < (int)blockDim.x / 32; ++w)
            if (sv[w] > v || (sv[w] == v && si[w] < ix)) { v = sv[w]; ix = si[w]; }
        out_id[r] = ix;
    }
}
"#;

    pub const CUDA_KERNEL_ZHA_DF2: &str = r#"
// ---- ZHA Sparse Long-Context Attention + DFlash2 Block-Diffusion Kernels ----

extern "C" __global__ void zha_store_q4_kernel(
    const float* __restrict__ k, const float* __restrict__ v,
    int8_t* __restrict__ lkc, uint16_t* __restrict__ lks,
    int8_t* __restrict__ lvc, uint16_t* __restrict__ lvs,
    int n_kv, int hd, long long pos0, int rows) {
    // 1 block per (row, kv_head), 128 threads (4 warps of 32 -> 4 q4 blocks per head = 128 dims!)
    int r = (int)blockIdx.x;
    int g = (int)blockIdx.y;
    if (r >= rows || g >= n_kv) return;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int sub = tid >> 5;
    long long pos = pos0 + r;
    const float* kp = k + ((size_t)r * n_kv + g) * hd;
    const float* vp = v + ((size_t)r * n_kv + g) * hd;
    size_t code_off = ((pos * n_kv + g) * hd + tid) >> 1;
    size_t sc_off = ((pos * n_kv + g) * 4) + sub;

    // Quantize K
    float kx = kp[tid], ka = warp_max(fabsf(kx));
    float kd = ka > 0.0f ? ka / 7.0f : 0.0f, kinv = kd > 0.0f ? 1.0f / kd : 0.0f;
    int kq = min(15, max(1, (int)roundf(kx * kinv) + 8));
    int kqn = __shfl_down_sync(0xffffffffu, kq, 1);
    if ((lane & 1) == 0) ((uint8_t*)lkc)[code_off] = (uint8_t)((kq & 15) | ((kqn & 15) << 4));
    if (lane == 0) lks[sc_off] = f32_to_f16(kd);

    // Quantize V
    float vx = vp[tid], va = warp_max(fabsf(vx));
    float vd = va > 0.0f ? va / 7.0f : 0.0f, vinv = vd > 0.0f ? 1.0f / vd : 0.0f;
    int vq = min(15, max(1, (int)roundf(vx * vinv) + 8));
    int vqn = __shfl_down_sync(0xffffffffu, vq, 1);
    if ((lane & 1) == 0) ((uint8_t*)lvc)[code_off] = (uint8_t)((vq & 15) | ((vqn & 15) << 4));
    if (lane == 0) lvs[sc_off] = f32_to_f16(vd);
}

extern "C" __global__ void zha_build_chunk_kernel(
    const uint8_t* __restrict__ lkc, const uint16_t* __restrict__ lks,
    const uint8_t* __restrict__ lvc, const uint16_t* __restrict__ lvs,
    const float* __restrict__ refs, // [n_kv, R, 128]
    uint8_t* __restrict__ khc, uint16_t* __restrict__ khs,
    uint8_t* __restrict__ vhc, uint16_t* __restrict__ vhs,
    float* __restrict__ bhat, // [max_chunks, R, n_kv]
    int n_kv, int hd, int C, int R, int c0, int n_chunks, int max_chunks) {
    // 1 block = 1 chunk c = c0 + blockIdx.x, blockIdx.y = g in [0, n_kv)
    int c = c0 + (int)blockIdx.x;
    int g = (int)blockIdx.y;
    if ((int)blockIdx.x >= n_chunks || g >= n_kv) return;
    int tid = (int)threadIdx.x; // 128 threads -> element d of hd=128
    long long pos0 = (long long)c * C;
    float qscale = rsqrtf((float)hd);

    for (int r = 0; r < R; ++r) {
        const float* qr = refs + ((size_t)g * R + r) * hd;
        float qv = qr[tid] * qscale;
        float scores_local[64];
        // Compute C scores using warp reductions over 128 dims
        for (int t = 0; t < C; ++t) {
            size_t at = ((pos0 + t) * n_kv + g) * hd + tid;
            uint8_t byte = lkc[at >> 1];
            int q = (at & 1) ? (byte >> 4) : (byte & 15);
            float d = f16_to_f32(lks[((pos0 + t) * n_kv + g) * 4 + (tid >> 5)]);
            float kv = (float)(q - 8) * d;
            float p = kv * qv;
            float s = warp_sum(p);
            __shared__ float ws[4];
            if ((tid & 31) == 0) ws[tid >> 5] = s;
            __syncthreads();
            float tot = ws[0] + ws[1] + ws[2] + ws[3];
            scores_local[t] = tot;
            __syncthreads();
        }
        float mx = -INFINITY;
        for (int t = 0; t < C; ++t) mx = fmaxf(mx, scores_local[t]);
        float exps[64], z = 0.0f;
        for (int t = 0; t < C; ++t) { exps[t] = expf(scores_local[t] - mx); z += exps[t]; }
        float inv_z = 1.0f / z;
        float kh = 0.0f, vh = 0.0f;
        for (int t = 0; t < C; ++t) {
            float wt = exps[t] * inv_z;
            size_t at = ((pos0 + t) * n_kv + g) * hd + tid;
            float dk = f16_to_f32(lks[((pos0 + t) * n_kv + g) * 4 + (tid >> 5)]);
            float dv = f16_to_f32(lvs[((pos0 + t) * n_kv + g) * 4 + (tid >> 5)]);
            uint8_t kb = lkc[at >> 1], vb = lvc[at >> 1];
            int kq = (at & 1) ? (kb >> 4) : (kb & 15);
            int vq = (at & 1) ? (vb >> 4) : (vb & 15);
            kh += wt * ((float)(kq - 8) * dk);
            vh += wt * ((float)(vq - 8) * dv);
        }
        // Store kh, vh quantized Q4 and exact dot(qr * qscale, kh) -> bhat = log(z) + mx - dot(qr*qscale, kh)
        int lane = tid & 31, sub = tid >> 5;
        float ka = warp_max(fabsf(kh)), kd = ka > 0.0f ? ka / 7.0f : 0.0f, kinv = kd > 0.0f ? 1.0f / kd : 0.0f;
        int kq4 = min(15, max(1, (int)roundf(kh * kinv) + 8));
        int kq4n = __shfl_down_sync(0xffffffffu, kq4, 1);
        size_t sum_idx = (((size_t)c * R + r) * n_kv + g) * hd + tid;
        if ((lane & 1) == 0) khc[sum_idx >> 1] = (uint8_t)((kq4 & 15) | ((kq4n & 15) << 4));
        if (lane == 0) khs[(((size_t)c * R + r) * n_kv + g) * 4 + sub] = f32_to_f16(kd);

        float va = warp_max(fabsf(vh)), vd = va > 0.0f ? va / 7.0f : 0.0f, vinv = vd > 0.0f ? 1.0f / vd : 0.0f;
        int vq4 = min(15, max(1, (int)roundf(vh * vinv) + 8));
        int vq4n = __shfl_down_sync(0xffffffffu, vq4, 1);
        if ((lane & 1) == 0) vhc[sum_idx >> 1] = (uint8_t)((vq4 & 15) | ((vq4n & 15) << 4));
        if (lane == 0) vhs[(((size_t)c * R + r) * n_kv + g) * 4 + sub] = f32_to_f16(vd);

        float kh_deq = (float)(kq4 - 8) * kd;
        float dot_ref = warp_sum(kh_deq * qv);
        __shared__ float dpart[4];
        if (lane == 0) dpart[sub] = dot_ref;
        __syncthreads();
        if (tid == 0) {
            float full_dot = dpart[0] + dpart[1] + dpart[2] + dpart[3];
            bhat[((size_t)c * R + r) * n_kv + g] = logf(z) + mx - full_dot;
        }
        __syncthreads();
    }
}

extern "C" __global__ void zha_score_select_dec_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ khc, const uint16_t* __restrict__ khs,
    const float* __restrict__ bhat, int32_t* __restrict__ cmap,
    int32_t* __restrict__ sel_ids, int32_t* __restrict__ sel_cnt,
    int n_head, int n_kv, int hd, int R, int n_chunks, int max_chunks, int P, int max_sel, float q_scale) {
    // One block per kv_head g, selects top max_sel chunks over n_chunks using max score across GQA heads and R refs!
    // Uses chunk pool cmap[g * max_chunks + c] >= 0 for stickiness +1.0!
    int g = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (g >= n_kv) return;
    int per = n_head / n_kv;
    __shared__ float sc_buf[2048];
    if (n_chunks > 2048) return; // bounded cleanly; up to 131K context at C=64
    for (int c = tid; c < n_chunks; c += (int)blockDim.x) {
        float best = -INFINITY;
        for (int r = 0; r < R; ++r) {
            float bh = bhat[((size_t)c * R + r) * n_kv + g];
            size_t base = (((size_t)c * R + r) * n_kv + g) * hd;
            for (int hp = 0; hp < per; ++hp) {
                const float* qp = q + (size_t)(g * per + hp) * hd;
                float dot = 0.0f;
                for (int d = 0; d < hd; ++d) {
                    uint8_t kb = khc[(base + d) >> 1];
                    int kq = (d & 1) ? (kb >> 4) : (kb & 15);
                    float kd = f16_to_f32(khs[(((size_t)c * R + r) * n_kv + g) * 4 + (d >> 5)]);
                    dot += qp[d] * q_scale * ((float)(kq - 8) * kd);
                }
                best = fmaxf(best, dot + bh);
            }
        }
        if (cmap[(size_t)g * max_chunks + c] >= 0) best += 1.0f;
        sc_buf[c] = best;
    }
    __syncthreads();
    int k_take = min(max_sel, n_chunks);
    if (tid == 0) sel_cnt[g] = k_take;
    for (int k = 0; k < k_take; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int c = tid; c < n_chunks; c += (int)blockDim.x) {
            if (sc_buf[c] > bv || (sc_buf[c] == bv && c < bi)) { bv = sc_buf[c]; bi = c; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        __shared__ float wv[8];
        __shared__ int wi[8];
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; }
        __syncthreads();
        if (tid == 0) {
            float fv = -INFINITY; int fi = 0;
            for (int w = 0; w < (int)blockDim.x / 32; ++w)
                if (wv[w] > fv || (wv[w] == fv && wi[w] < fi)) { fv = wv[w]; fi = wi[w]; }
            sel_ids[(size_t)g * max_sel + k] = fi;
            sc_buf[fi] = -INFINITY;
        }
        __syncthreads();
    }
}

extern "C" __global__ void zha_pool_fill_kernel(
    const uint8_t* __restrict__ lkc, const uint16_t* __restrict__ lks,
    const uint8_t* __restrict__ lvc, const uint16_t* __restrict__ lvs,
    int32_t* __restrict__ cmap, int32_t* __restrict__ owner, int32_t* __restrict__ hand,
    const int32_t* __restrict__ sel_ids, const int32_t* __restrict__ sel_cnt,
    uint8_t* __restrict__ pkc, uint16_t* __restrict__ pks,
    uint8_t* __restrict__ pvc, uint16_t* __restrict__ pvs,
    int n_kv, int hd, int C, int P, int max_chunks, int max_sel) {
    // 1 block per g: first thread maintains clock cache slots, then all threads copy missed Q4 chunks from pinned host RAM -> VRAM pool!
    int g = (int)blockIdx.x;
    if (g >= n_kv) return;
    int tid = (int)threadIdx.x;
    int cnt = sel_cnt[g];
    __shared__ int miss_c[384];
    __shared__ int miss_s[384];
    __shared__ int n_miss;
    if (tid == 0) {
        int nm = 0;
        int hnd = hand[g];
        for (int k = 0; k < cnt; ++k) {
            int c = sel_ids[(size_t)g * max_sel + k];
            if (cmap[(size_t)g * max_chunks + c] < 0) {
                while (owner[(size_t)g * P + hnd] >= 0) {
                    int old_c = owner[(size_t)g * P + hnd];
                    // check if old_c is wanted in this selection
                    int keep = 0;
                    for (int m = 0; m < cnt; ++m) if (sel_ids[(size_t)g * max_sel + m] == old_c) { keep = 1; break; }
                    if (!keep) {
                        cmap[(size_t)g * max_chunks + old_c] = -1;
                        owner[(size_t)g * P + hnd] = -1;
                        break;
                    }
                    hnd = (hnd + 1) % P;
                }
                int slot = hnd;
                owner[(size_t)g * P + slot] = c;
                cmap[(size_t)g * max_chunks + c] = slot;
                miss_c[nm] = c;
                miss_s[nm] = slot;
                ++nm;
                hnd = (hnd + 1) % P;
            }
        }
        hand[g] = hnd;
        n_miss = nm;
    }
    __syncthreads();
    int nm = n_miss;
    for (int m = 0; m < nm; ++m) {
        int c = miss_c[m], s = miss_s[m];
        long long pos0 = (long long)c * C;
        for (int i = tid; i < C * (hd >> 1); i += (int)blockDim.x) {
            int t = i / (hd >> 1), j = i % (hd >> 1);
            size_t src = (((size_t)(pos0 + t) * n_kv + g) * (hd >> 1)) + j;
            size_t dst = (((size_t)g * P + s) * C + t) * (hd >> 1) + j;
            pkc[dst] = lkc[src];
            pvc[dst] = lvc[src];
        }
        for (int i = tid; i < C * 4; i += (int)blockDim.x) {
            int t = i >> 2, sub = i & 3;
            size_t src = (((size_t)(pos0 + t) * n_kv + g) * 4) + sub;
            size_t dst = (((size_t)g * P + s) * C + t) * 4 + sub;
            pks[dst] = lks[src];
            pvs[dst] = lvs[src];
        }
    }
}

extern "C" __global__ void __launch_bounds__(128)
zha_attend_exact_dec_kernel(
    const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
    const float* __restrict__ rel_bias,
    const uint8_t* __restrict__ pkc, const uint16_t* __restrict__ pks,
    const uint8_t* __restrict__ pvc, const uint16_t* __restrict__ pvs,
    const void* __restrict__ recent_k, const void* __restrict__ recent_v, int ring_slots, int ring_kv_fmt,
    const int32_t* __restrict__ cmap, const int32_t* __restrict__ sel_ids, const int32_t* __restrict__ sel_cnt,
    float* __restrict__ out,
    int n_head, int n_kv, int hd, int n_rel, int extent, int C, int P, int n_chunks, int max_chunks, int max_sel,
    float q_scale, long long pos) {
    int h = (int)blockIdx.x;
    if (h >= n_head) return;
    int g = h / (n_head / n_kv);
    int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;

    float ql[4], rl = 0.0f;
    const float* qp = q + (size_t)h * hd;
    const float* rp = r + (size_t)h * n_rel;
    float sk = sink[h];
    for (int c = 0; c < 4; ++c) ql[c] = qp[lane * 4 + c] * q_scale;
    if (lane < n_rel) rl = rp[lane];

    float m_w = 0.0f, l_w = (warp == 0) ? 1.0f : 0.0f;
    float o_w[4] = {0.f, 0.f, 0.f, 0.f};

    long long tail_lo = (long long)n_chunks * C;
    int cnt = sel_cnt[g];
    for (int m = 0; m < cnt; ++m) {
        int cid = sel_ids[(size_t)g * max_sel + m];
        int slot = cmap[(size_t)g * max_chunks + cid];
        if (slot < 0) continue;
        for (int t = warp; t < C; t += 4) {
            long long kp = (long long)cid * C + t;
            size_t base_c = ((((size_t)g * P + slot) * C + t) * (hd >> 1)) + lane * 2;
            size_t base_s = ((((size_t)g * P + slot) * C + t) * 4) + (lane >> 3);
            float dk = f16_to_f32(pks[base_s]), dv = f16_to_f32(pvs[base_s]);
            uint16_t kb2 = *(const uint16_t*)(pkc + base_c);
            uint16_t vb2 = *(const uint16_t*)(pvc + base_c);
            float kv[4], vv[4];
            kv[0] = (float)((kb2 & 15) - 8) * dk; kv[1] = (float)(((kb2 >> 4) & 15) - 8) * dk;
            kv[2] = (float)(((kb2 >> 8) & 15) - 8) * dk; kv[3] = (float)((kb2 >> 12) - 8) * dk;
            vv[0] = (float)((vb2 & 15) - 8) * dv; vv[1] = (float)(((vb2 >> 4) & 15) - 8) * dv;
            vv[2] = (float)(((vb2 >> 8) & 15) - 8) * dv; vv[3] = (float)((vb2 >> 12) - 8) * dv;
            long long dist = pos - kp;
            float rb = (lane < n_rel && dist < extent) ? rel_bias[(size_t)dist * n_rel + lane] : 0.0f;
            float sc = warp_sum(ql[0] * kv[0] + ql[1] * kv[1] + ql[2] * kv[2] + ql[3] * kv[3] + rb * rl) - sk;
            float m_new = fmaxf(m_w, sc), corr = expf(m_w - m_new), p_w = expf(sc - m_new);
            l_w = l_w * corr + p_w;
            for (int c = 0; c < 4; ++c) o_w[c] = o_w[c] * corr + p_w * vv[c];
            m_w = m_new;
        }
    }

    int n_tail = (int)(pos - tail_lo + 1);
    for (int t = warp; t < n_tail; t += 4) {
        long long kp = tail_lo + t;
        long long rcell = kp % ring_slots;
        float kv[4], vv[4];
        load_kv_elem(recent_k, ring_kv_fmt, rcell, n_kv, hd, g, lane, 0, kv);
        load_kv_elem(recent_v, ring_kv_fmt, rcell, n_kv, hd, g, lane, 1, vv);
        long long dist = pos - kp;
        float rb = (lane < n_rel && dist < extent) ? rel_bias[(size_t)dist * n_rel + lane] : 0.0f;
        float sc = warp_sum(ql[0] * kv[0] + ql[1] * kv[1] + ql[2] * kv[2] + ql[3] * kv[3] + rb * rl) - sk;
        float m_new = fmaxf(m_w, sc), corr = expf(m_w - m_new), p_w = expf(sc - m_new);
        l_w = l_w * corr + p_w;
        for (int c = 0; c < 4; ++c) o_w[c] = o_w[c] * corr + p_w * vv[c];
        m_w = m_new;
    }

    __shared__ float wm[4], wl[4], wo[4][128];
    if (lane == 0) { wm[warp] = m_w; wl[warp] = l_w; }
    for (int c = 0; c < 4; ++c) wo[warp][lane * 4 + c] = o_w[c];
    __syncthreads();
    if (warp == 0) {
        float m_all = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
        float c0 = expf(wm[0] - m_all), c1 = expf(wm[1] - m_all), c2 = expf(wm[2] - m_all), c3 = expf(wm[3] - m_all);
        float inv_l = 1.0f / (wl[0] * c0 + wl[1] * c1 + wl[2] * c2 + wl[3] * c3);
        float* op = out + (size_t)h * hd;
        for (int c = 0; c < 4; ++c) {
            int d = lane * 4 + c;
            op[d] = (wo[0][d] * c0 + wo[1][d] * c1 + wo[2][d] * c2 + wo[3][d] * c3) * inv_l;
        }
    }
}

extern "C" __global__ void zha_cache_evict_from_kernel(
    int32_t* __restrict__ owner, int32_t* __restrict__ cmap,
    int n_kv, int P, int max_chunks, int from_chunk) {
    int g = (int)blockIdx.y;
    int s = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_kv || s >= P) return;
    int32_t* own = owner + (size_t)g * P;
    int32_t c = own[s];
    if (c >= from_chunk) {
        own[s] = -1;
        if (c < max_chunks) cmap[(size_t)g * max_chunks + c] = -1;
    }
}

// 500K multi-row ZHA (patch6 port): reads each (chunk, ref) Q4 summary ONCE across rows (1..8) and per=3 GQA heads.
extern "C" __global__ void __launch_bounds__(128)
zha_score_dec_multi_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ khc, const uint16_t* __restrict__ khs,
    const float* __restrict__ bhat,
    int n_chunks, int max_chunks, int n_head, int n_kv, int R, int rows, float q_scale,
    float* __restrict__ score, uint8_t* __restrict__ rstar) {
    __shared__ float qs[8][3][128];
    int g = (int)blockIdx.y;
    int per = n_head / n_kv;
    int total_q = rows * per * 128;
    for (int i = (int)threadIdx.x; i < total_q; i += 128) {
        int d = i & 127;
        int rem = i >> 7;
        int p = rem % per;
        int t = rem / per;
        qs[t][p][d] = q[((size_t)t * n_head + (size_t)g * per + p) * 128 + d] * q_scale;
    }
    __syncthreads();
    int c = (int)blockIdx.x * 32 + ((int)threadIdx.x >> 2);
    int r = (int)threadIdx.x & 3;
    bool live = (c < n_chunks) && (r < R);
    int c_safe = live ? c : 0;
    int r_safe = live ? r : 0;
    size_t row_id = ((size_t)c_safe * R + r_safe) * n_kv + g;
    const uint4* cr = (const uint4*)(khc + row_id * 64);
    uint4 x0 = cr[0], x1 = cr[1], x2 = cr[2], x3 = cr[3];
    const uint16_t* sc_p = khs + row_id * 4;
    float ds[4] = { f16_to_f32(sc_p[0]), f16_to_f32(sc_p[1]), f16_to_f32(sc_p[2]), f16_to_f32(sc_p[3]) };
    float bb = bhat[row_id];
    uint4 xs[4] = { x0, x1, x2, x3 };

    for (int t = 0; t < rows; ++t) {
        float acc[3] = { 0.f, 0.f, 0.f };
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint32_t w4[4] = { xs[b].x, xs[b].y, xs[b].z, xs[b].w };
            float part[3] = { 0.f, 0.f, 0.f };
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t wk = w4[k];
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    int d0 = 32 * b + 8 * k + n;
                    float a0 = (float)((int)((wk >> (4 * n)) & 15) - 8);
                    for (int p = 0; p < per; ++p) part[p] += a0 * qs[t][p][d0];
                }
            }
            for (int p = 0; p < per; ++p) acc[p] += part[p] * ds[b];
        }
        for (int p = 0; p < per; ++p) {
            float v = live ? (acc[p] + bb) : -INFINITY;
            int arg = r;
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, v, o);
                int oa = __shfl_xor_sync(0xffffffffu, arg, o);
                if (ov > v || (ov == v && oa < arg)) { v = ov; arg = oa; }
            }
            if (live && r == 0) {
                size_t at = ((size_t)(g * per + p) * rows + t) * max_chunks + c;
                score[at] = v;
                rstar[at] = (uint8_t)arg;
            }
        }
    }
}

// 2-level 1024-bin parallel histogram top-B joint group selection (up to 8192 chunks = 524K context, cache stickiness +1.0f).
extern "C" __global__ void __launch_bounds__(1024)
zha_pick_select_dec_multi_kernel(
    const float* __restrict__ score, const int32_t* __restrict__ cmap,
    int n_chunks, int max_chunks, int n_head, int n_kv, int rows,
    float budget, int min_chunks, int max_sel, float stick,
    uint8_t* __restrict__ sel_mask, int32_t* __restrict__ sel_ids, int32_t* __restrict__ sel_cnt) {
    extern __shared__ float pk[];
    __shared__ float red[32], top[8][3];
    __shared__ int hist[1024], sums[32];
    __shared__ int found, above_s, out_cnt;
    int g = (int)blockIdx.x, tid = (int)threadIdx.x, lane = tid & 31, w = tid >> 5, nt = (int)blockDim.x;
    int per = n_head / n_kv;
    const int32_t* cm = cmap + (size_t)g * max_chunks;
    uint8_t* sm = sel_mask + (size_t)g * max_chunks;
    int32_t* sids = sel_ids + (size_t)g * max_sel;

    if (n_chunks <= 0) {
        if (tid == 0) sel_cnt[g] = 0;
        return;
    }
    int nf = (n_chunks > 1) ? (n_chunks - 1) : 0; // chunk 0 always kept as attention sink!
    for (int t = 0; t < rows; ++t) {
        for (int p = 0; p < per; ++p) {
            const float* sc_hp = score + ((size_t)(g * per + p) * rows + t) * max_chunks;
            float m = -INFINITY;
            for (int i = tid; i < nf; i += nt) m = fmaxf(m, sc_hp[1 + i]);
            float mv = block_max(m, red);
            if (tid == 0) top[t][p] = mv;
        }
    }
    __syncthreads();

    float mn = INFINITY, mx = -INFINITY;
    for (int i = tid; i < nf; i += nt) {
        float v = -INFINITY;
        for (int t = 0; t < rows; ++t) {
            for (int p = 0; p < per; ++p) {
                float sc_v = score[((size_t)(g * per + p) * rows + t) * max_chunks + (1 + i)];
                v = fmaxf(v, sc_v - top[t][p]);
            }
        }
        if (cm[1 + i] >= 0) v += stick;
        pk[i] = v;
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
    }
    float lo = -block_max(-mn, red);
    float hi = block_max(mx, red);
    int b_cap = (max_sel > 1) ? (max_sel - 1) : 0;
    int B = (nf > 0 && b_cap > 0) ? min(nf, max(min(min_chunks, b_cap), min(b_cap, (int)lrintf(budget * (float)nf)))) : 0;
    float thr = -INFINITY;
    if (B < nf && hi > lo) {
        float a = lo, width = (hi - lo) / 1024.0f;
        bool top_bin = true;
        float b_end = INFINITY;
        int need = B;
        for (int level = 0; level < 2; ++level) {
            for (int k = tid; k < 1024; k += nt) hist[k] = 0;
            if (tid == 0) { found = 0; above_s = 0; }
            __syncthreads();
            for (int i = tid; i < nf; i += nt) {
                float v = pk[i];
                if (v < a || v >= b_end) continue;
                int bin = min(1023, max(0, (int)((v - a) / width)));
                atomicAdd(&hist[bin], 1);
            }
            __syncthreads();
            int v = hist[1023 - tid];
            for (int o = 1; o < 32; o <<= 1) {
                int t2 = __shfl_up_sync(0xffffffffu, v, o);
                if (lane >= o) v += t2;
            }
            if (lane == 31) sums[w] = v;
            __syncthreads();
            if (w == 0) {
                int s = sums[lane];
                for (int o = 1; o < 32; o <<= 1) {
                    int t2 = __shfl_up_sync(0xffffffffu, s, o);
                    if (lane >= o) s += t2;
                }
                sums[lane] = s;
            }
            __syncthreads();
            int S = v + (w ? sums[w - 1] : 0);
            int Sabove = S - hist[1023 - tid];
            if (S >= need && Sabove < need) { found = 1023 - tid; above_s = Sabove; }
            __syncthreads();
            int k = found;
            need -= above_s;
            a = a + (float)k * width;
            b_end = (top_bin && k == 1023) ? b_end : (a + width);
            top_bin = top_bin && (k == 1023);
            width /= 1024.0f;
            __syncthreads();
        }
        thr = a;
    }

    if (tid == 0) {
        sm[0] = 1;
        sids[0] = 0;
        out_cnt = 1;
    }
    for (int c = 1 + tid; c < n_chunks; c += nt) sm[c] = 0;
    __syncthreads();

    // First take strictly > thr, then ties == thr up to max_sel (guarantees exact cap <= max_sel <= P)
    for (int i = tid; i < nf; i += nt) {
        if (pk[i] > thr) {
            int pos_out = atomicAdd(&out_cnt, 1);
            if (pos_out < max_sel) {
                sm[1 + i] = 1;
                sids[pos_out] = 1 + i;
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < nf; i += nt) {
        if (pk[i] == thr && sm[1 + i] == 0) {
            int pos_out = atomicAdd(&out_cnt, 1);
            if (pos_out < max_sel) {
                sm[1 + i] = 1;
                sids[pos_out] = 1 + i;
            }
        }
    }
    __syncthreads();
    if (tid == 0) sel_cnt[g] = min(out_cnt, max_sel);
}

// Multi-row unselected far-chunk tail approximation using (score, rstar, vhat).
extern "C" __global__ void __launch_bounds__(128)
zha_tail_dec_multi_kernel(
    const float* __restrict__ score, const uint8_t* __restrict__ rstar, const uint8_t* __restrict__ sel_mask,
    const uint8_t* __restrict__ vhc, const uint16_t* __restrict__ vhs,
    int n_chunks, int max_chunks, int n_head, int n_kv, int R, int rows,
    float* __restrict__ tail_part) {
    int h = (int)blockIdx.x, t = (int)blockIdx.y;
    if (h >= n_head || t >= rows) return;
    int g = h / (n_head / n_kv);
    int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* sc_p = score + ((size_t)h * rows + t) * max_chunks;
    const uint8_t* rs_p = rstar + ((size_t)h * rows + t) * max_chunks;
    const uint8_t* sm = sel_mask + (size_t)g * max_chunks;

    float m_w = -INFINITY, l_w = 0.0f;
    float o_w[4] = { 0.f, 0.f, 0.f, 0.f };
    for (int c = warp; c < n_chunks; c += 4) {
        if (sm[c] != 0) continue;
        float sc = sc_p[c];
        int r = (int)rs_p[c];
        size_t row_id = ((size_t)c * R + r) * n_kv + g;
        float dv = f16_to_f32(vhs[row_id * 4 + (lane >> 3)]);
        uint16_t vb2 = *(const uint16_t*)(vhc + row_id * 64 + lane * 2);
        float m_new = fmaxf(m_w, sc);
        float corr = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
        float pw = expf(sc - m_new);
        l_w = l_w * corr + pw;
        o_w[0] = o_w[0] * corr + pw * ((float)((vb2 & 15) - 8) * dv);
        o_w[1] = o_w[1] * corr + pw * ((float)(((vb2 >> 4) & 15) - 8) * dv);
        o_w[2] = o_w[2] * corr + pw * ((float)(((vb2 >> 8) & 15) - 8) * dv);
        o_w[3] = o_w[3] * corr + pw * ((float)((vb2 >> 12) - 8) * dv);
        m_w = m_new;
    }

    __shared__ float wm[4], wl[4], wo[4][128];
    if (lane == 0) { wm[warp] = m_w; wl[warp] = l_w; }
    for (int k = 0; k < 4; ++k) wo[warp][lane * 4 + k] = o_w[k];
    __syncthreads();
    if (warp == 0) {
        float m_all = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
        float c0 = (wm[0] == -INFINITY) ? 0.f : expf(wm[0] - m_all);
        float c1 = (wm[1] == -INFINITY) ? 0.f : expf(wm[1] - m_all);
        float c2 = (wm[2] == -INFINITY) ? 0.f : expf(wm[2] - m_all);
        float c3 = (wm[3] == -INFINITY) ? 0.f : expf(wm[3] - m_all);
        float z_all = wl[0] * c0 + wl[1] * c1 + wl[2] * c2 + wl[3] * c3;
        float* dst = tail_part + ((size_t)t * n_head + h) * 130;
        for (int k = 0; k < 4; ++k) {
            int d = lane * 4 + k;
            dst[d] = wo[0][d] * c0 + wo[1][d] * c1 + wo[2][d] * c2 + wo[3][d] * c3;
        }
        if (lane == 0) { dst[128] = m_all; dst[129] = z_all; }
    }
}

// Multi-row exact pool + recent Q8_0 ring attention merged with unselected tail_part + Inkling virtual sink 0.0.
extern "C" __global__ void __launch_bounds__(128)
zha_exact_dec_multi_kernel(
    const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
    const float* __restrict__ rel_bias,
    const uint8_t* __restrict__ pkc, const uint16_t* __restrict__ pks,
    const uint8_t* __restrict__ pvc, const uint16_t* __restrict__ pvs,
    const void* __restrict__ recent_k, const void* __restrict__ recent_v, int ring_slots, int ring_kv_fmt,
    const int32_t* __restrict__ cmap, const int32_t* __restrict__ sel_ids, const int32_t* __restrict__ sel_cnt,
    const float* __restrict__ tail_part, float* __restrict__ out,
    int n_head, int n_kv, int hd, int n_rel, int extent, int C, int P, int n_chunks, int max_chunks, int max_sel,
    float q_scale, long long pos0, int rows) {
    int h = (int)blockIdx.x, t_row = (int)blockIdx.y;
    if (h >= n_head || t_row >= rows) return;
    int g = h / (n_head / n_kv);
    int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    long long pos = pos0 + t_row;

    float ql[4], rl = 0.0f;
    const float* qp = q + ((size_t)t_row * n_head + h) * hd;
    const float* rp = r + ((size_t)t_row * n_head + h) * n_rel;
    float sk = sink[(size_t)t_row * n_head + h];
    for (int k = 0; k < 4; ++k) ql[k] = qp[lane * 4 + k] * q_scale;
    if (lane < n_rel) rl = rp[lane];

    float m_w = 0.0f, l_w = (warp == 0) ? 1.0f : 0.0f; // virtual sink logit 0.0
    float o_w[4] = { 0.f, 0.f, 0.f, 0.f };

    int cnt = sel_cnt[g];
    for (int m = 0; m < cnt; ++m) {
        int cid = sel_ids[(size_t)g * max_sel + m];
        int slot = cmap[(size_t)g * max_chunks + cid];
        if (slot < 0) continue;
        for (int t = warp; t < C; t += 4) {
            long long kp = (long long)cid * C + t;
            if (kp > pos) continue;
            size_t base_c = ((((size_t)g * P + slot) * C + t) * (hd >> 1)) + lane * 2;
            size_t base_s = ((((size_t)g * P + slot) * C + t) * 4) + (lane >> 3);
            float dk = f16_to_f32(pks[base_s]), dv = f16_to_f32(pvs[base_s]);
            uint16_t kb2 = *(const uint16_t*)(pkc + base_c);
            uint16_t vb2 = *(const uint16_t*)(pvc + base_c);
            float kv[4], vv[4];
            kv[0] = (float)((kb2 & 15) - 8) * dk; kv[1] = (float)(((kb2 >> 4) & 15) - 8) * dk;
            kv[2] = (float)(((kb2 >> 8) & 15) - 8) * dk; kv[3] = (float)((kb2 >> 12) - 8) * dk;
            vv[0] = (float)((vb2 & 15) - 8) * dv; vv[1] = (float)(((vb2 >> 4) & 15) - 8) * dv;
            vv[2] = (float)(((vb2 >> 8) & 15) - 8) * dv; vv[3] = (float)((vb2 >> 12) - 8) * dv;
            long long dist = pos - kp;
            float rb = (lane < n_rel && dist < extent) ? rel_bias[(size_t)dist * n_rel + lane] : 0.0f;
            float sc = warp_sum(ql[0] * kv[0] + ql[1] * kv[1] + ql[2] * kv[2] + ql[3] * kv[3] + rb * rl) - sk;
            float m_new = fmaxf(m_w, sc), corr = expf(m_w - m_new), p_w = expf(sc - m_new);
            l_w = l_w * corr + p_w;
            for (int k = 0; k < 4; ++k) o_w[k] = o_w[k] * corr + p_w * vv[k];
            m_w = m_new;
        }
    }

    long long tail_lo = (long long)n_chunks * C;
    int n_tail = (pos >= tail_lo) ? (int)(pos - tail_lo + 1) : 0;
    for (int t = warp; t < n_tail; t += 4) {
        long long kp = tail_lo + t;
        long long rcell = kp % ring_slots;
        float kv[4], vv[4];
        load_kv_elem(recent_k, ring_kv_fmt, rcell, n_kv, hd, g, lane, 0, kv);
        load_kv_elem(recent_v, ring_kv_fmt, rcell, n_kv, hd, g, lane, 1, vv);
        long long dist = pos - kp;
        float rb = (lane < n_rel && dist < extent) ? rel_bias[(size_t)dist * n_rel + lane] : 0.0f;
        float sc = warp_sum(ql[0] * kv[0] + ql[1] * kv[1] + ql[2] * kv[2] + ql[3] * kv[3] + rb * rl) - sk;
        float m_new = fmaxf(m_w, sc), corr = expf(m_w - m_new), p_w = expf(sc - m_new);
        l_w = l_w * corr + p_w;
        for (int k = 0; k < 4; ++k) o_w[k] = o_w[k] * corr + p_w * vv[k];
        m_w = m_new;
    }

    __shared__ float wm[4], wl[4], wo[4][128];
    if (lane == 0) { wm[warp] = m_w; wl[warp] = l_w; }
    for (int k = 0; k < 4; ++k) wo[warp][lane * 4 + k] = o_w[k];
    __syncthreads();
    if (warp == 0) {
        float m_ex = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
        float c0 = expf(wm[0] - m_ex), c1 = expf(wm[1] - m_ex), c2 = expf(wm[2] - m_ex), c3 = expf(wm[3] - m_ex);
        float l_ex = wl[0] * c0 + wl[1] * c1 + wl[2] * c2 + wl[3] * c3;
        const float* tp = tail_part ? (tail_part + ((size_t)t_row * n_head + h) * 130) : nullptr;
        float z_tl = tp ? tp[129] : 0.0f;
        float m_tl = (z_tl > 0.0f) ? (tp[128] - sk) : -INFINITY;
        float m_fin = (z_tl > 0.0f) ? fmaxf(m_ex, m_tl) : m_ex;
        float cex = expf(m_ex - m_fin);
        float ctl = (z_tl > 0.0f) ? expf(m_tl - m_fin) : 0.0f;
        float inv_l = 1.0f / (l_ex * cex + z_tl * ctl);
        float* op = out + ((size_t)t_row * n_head + h) * hd;
        for (int k = 0; k < 4; ++k) {
            int d = lane * 4 + k;
            float o_ex = wo[0][d] * c0 + wo[1][d] * c1 + wo[2][d] * c2 + wo[3][d] * c3;
            float o_tl = (z_tl > 0.0f) ? tp[d] : 0.0f;
            op[d] = (o_ex * cex + o_tl * ctl) * inv_l;
        }
    }
}

// ---- BasinKV 1M-Context Host/NVMe Offload Megakernels (WHT-INT4 + Quest/Sphere Index + Static GPU Slab) ----

__device__ __forceinline__ void wht_rademacher(float v[4], int lane) {
    uint32_t m = 0x6A09E667u ^ ((uint32_t)lane * 0x9E3779B9u);
    if (m & 1u) v[0] = -v[0];
    if (m & 2u) v[1] = -v[1];
    if (m & 4u) v[2] = -v[2];
    if (m & 8u) v[3] = -v[3];
}

__device__ __forceinline__ void wht128_warp(float v[4], int lane) {
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[1] = a1 + a3;
    v[2] = a0 - a2; v[3] = a1 - a3;
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        int hi = lane & step;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float o = __shfl_xor_sync(0xffffffffu, v[c], step);
            v[c] = hi ? (o - v[c]) : (v[c] + o);
        }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) v[c] *= 0.0883883476f; // 1 / sqrt(128)
}

// Store K/V rows [pos0..pos0+rows) into pinned host WHT-INT4 (68 B/vec = 64B nibbles + 4B f32 scale)
extern "C" __global__ void __launch_bounds__(128)
basin_store_wht4_kernel(
    const float* __restrict__ k, const float* __restrict__ v,
    uint8_t* __restrict__ h_kc, float* __restrict__ h_ks,
    uint8_t* __restrict__ h_vc, float* __restrict__ h_vs,
    int n_kv, long long pos0, int rows, long long host_cap_toks) {
    // 1 warp per (row, kv_head): blockDim.x = 128 (4 warps)
    int w_global = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    int total = rows * n_kv;
    if (w_global >= total) return;
    int r = w_global / n_kv, g = w_global % n_kv, lane = (int)threadIdx.x & 31;
    long long pos = pos0 + r;
    if (pos >= host_cap_toks) return;
    size_t dst_vec = (size_t)pos * n_kv + g;

    const float* kp = k + ((size_t)r * n_kv + g) * 128 + lane * 4;
    float kv[4] = { kp[0], kp[1], kp[2], kp[3] };
    wht_rademacher(kv, lane);
    wht128_warp(kv, lane);
    float ka = fmaxf(fmaxf(fabsf(kv[0]), fabsf(kv[1])), fmaxf(fabsf(kv[2]), fabsf(kv[3])));
    ka = warp_max(ka);
    float kd = ka > 0.0f ? (ka / 7.0f) : 0.0f, kinv = kd > 0.0f ? (1.0f / kd) : 0.0f;
    uint16_t kw = (uint16_t)(
        (min(14, max(0, (int)roundf(kv[0] * kinv) + 7)) << 0) |
        (min(14, max(0, (int)roundf(kv[1] * kinv) + 7)) << 4) |
        (min(14, max(0, (int)roundf(kv[2] * kinv) + 7)) << 8) |
        (min(14, max(0, (int)roundf(kv[3] * kinv) + 7)) << 12));
    *(uint16_t*)(h_kc + dst_vec * 64 + lane * 2) = kw;
    if (lane == 0) h_ks[dst_vec] = kd;

    const float* vp = v + ((size_t)r * n_kv + g) * 128 + lane * 4;
    float vv[4] = { vp[0], vp[1], vp[2], vp[3] };
    wht_rademacher(vv, lane);
    wht128_warp(vv, lane);
    float va = fmaxf(fmaxf(fabsf(vv[0]), fabsf(vv[1])), fmaxf(fabsf(vv[2]), fabsf(vv[3])));
    va = warp_max(va);
    float vd = va > 0.0f ? (va / 7.0f) : 0.0f, vinv = vd > 0.0f ? (1.0f / vd) : 0.0f;
    uint16_t vw = (uint16_t)(
        (min(14, max(0, (int)roundf(vv[0] * vinv) + 7)) << 0) |
        (min(14, max(0, (int)roundf(vv[1] * vinv) + 7)) << 4) |
        (min(14, max(0, (int)roundf(vv[2] * vinv) + 7)) << 8) |
        (min(14, max(0, (int)roundf(vv[3] * vinv) + 7)) << 12));
    *(uint16_t*)(h_vc + dst_vec * 64 + lane * 2) = vw;
    if (lane == 0) h_vs[dst_vec] = vd;
}

// Build GPU block index for blocks [b0..b0+n_blks) of C=64 tokens:
// index_mode==0: SphereIndex (72 B/blk: 64B WHT-INT4 centroid + f32 scale + 2x fp16 radii r_lo, r_hi)
// index_mode==1: Quest Shrunk-Box INT8 (260 B/blk: 128B qmin + 128B qmax + f32 scale)
extern "C" __global__ void __launch_bounds__(32)
basin_build_index_kernel(
    const uint8_t* __restrict__ h_kc, const float* __restrict__ h_ks,
    uint8_t* __restrict__ d_idx,
    int n_kv, int B, int b0, int n_blks, int max_blks, int index_mode) {
    int blk = b0 + (int)blockIdx.x;
    int g = (int)blockIdx.y;
    if ((int)blockIdx.x >= n_blks || g >= n_kv) return;
    int lane = (int)threadIdx.x & 31;
    long long pos0 = (long long)blk * B;

    if (index_mode == 0) { // SphereIndex (72 B/blk in WHT space — keys ALREADY WHT-rotated in h_kc!)
        float cen[4] = { 0.f, 0.f, 0.f, 0.f };
        for (int t = 0; t < B; ++t) {
            size_t vid = (size_t)(pos0 + t) * n_kv + g;
            float d = h_ks[vid];
            uint16_t w = *(const uint16_t*)(h_kc + vid * 64 + lane * 2);
            cen[0] += (float)((int)(w & 15u) - 7) * d;
            cen[1] += (float)((int)((w >> 4) & 15u) - 7) * d;
            cen[2] += (float)((int)((w >> 8) & 15u) - 7) * d;
            cen[3] += (float)((int)((w >> 12) & 15u) - 7) * d;
        }
        float inv_b = 1.0f / (float)B;
        cen[0] *= inv_b; cen[1] *= inv_b; cen[2] *= inv_b; cen[3] *= inv_b;
        float r_lo = 0.0f, r_hi = 0.0f;
        for (int t = 0; t < B; ++t) {
            size_t vid = (size_t)(pos0 + t) * n_kv + g;
            float d = h_ks[vid];
            uint16_t w = *(const uint16_t*)(h_kc + vid * 64 + lane * 2);
            float e0 = (float)((int)(w & 15u) - 7) * d - cen[0];
            float e1 = (float)((int)((w >> 4) & 15u) - 7) * d - cen[1];
            float e2 = (float)((int)((w >> 8) & 15u) - 7) * d - cen[2];
            float e3 = (float)((int)((w >> 12) & 15u) - 7) * d - cen[3];
            float ss = e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3;
            float s_lo = warp_sum(lane < 16 ? ss : 0.0f);
            float s_hi = warp_sum(lane >= 16 ? ss : 0.0f);
            r_lo = fmaxf(r_lo, sqrtf(s_lo));
            r_hi = fmaxf(r_hi, sqrtf(s_hi));
        }
        float ca = warp_max(fmaxf(fmaxf(fabsf(cen[0]), fabsf(cen[1])), fmaxf(fabsf(cen[2]), fabsf(cen[3]))));
        float cd = ca > 0.0f ? (ca / 7.0f) : 0.0f, cinv = cd > 0.0f ? (1.0f / cd) : 0.0f;
        uint16_t cw = (uint16_t)(
            (min(14, max(0, (int)roundf(cen[0] * cinv) + 7)) << 0) |
            (min(14, max(0, (int)roundf(cen[1] * cinv) + 7)) << 4) |
            (min(14, max(0, (int)roundf(cen[2] * cinv) + 7)) << 8) |
            (min(14, max(0, (int)roundf(cen[3] * cinv) + 7)) << 12));
        uint8_t* dst = d_idx + ((size_t)g * max_blks + blk) * 72;
        *(uint16_t*)(dst + lane * 2) = cw;
        if (lane == 0) {
            *(float*)(dst + 64) = cd;
            *(uint16_t*)(dst + 68) = f32_to_f16(r_lo);
            *(uint16_t*)(dst + 70) = f32_to_f16(r_hi);
        }
    } else { // Quest Shrunk-Box INT8 (260 B/blk in original key space -> inverse-WHT each token once)
        float mn[4] = { INFINITY, INFINITY, INFINITY, INFINITY };
        float mx[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
        for (int t = 0; t < B; ++t) {
            size_t vid = (size_t)(pos0 + t) * n_kv + g;
            float d = h_ks[vid];
            uint16_t w = *(const uint16_t*)(h_kc + vid * 64 + lane * 2);
            float kv[4] = {
                (float)((int)(w & 15u) - 7) * d, (float)((int)((w >> 4) & 15u) - 7) * d,
                (float)((int)((w >> 8) & 15u) - 7) * d, (float)((int)((w >> 12) & 15u) - 7) * d,
            };
            wht128_warp(kv, lane);
            wht_rademacher(kv, lane);
            for (int c = 0; c < 4; ++c) { mn[c] = fminf(mn[c], kv[c]); mx[c] = fmaxf(mx[c], kv[c]); }
        }
        float am = 0.0f;
        for (int c = 0; c < 4; ++c) am = fmaxf(am, fmaxf(fabsf(mn[c]), fabsf(mx[c])));
        am = warp_max(am);
        float sd = am > 0.0f ? (am / 127.0f) : 0.0f, sinv = sd > 0.0f ? (1.0f / sd) : 0.0f;
        uint8_t* dst = d_idx + ((size_t)g * max_blks + blk) * 260;
        for (int c = 0; c < 4; ++c) {
            ((int8_t*)dst)[lane * 4 + c] = (int8_t)roundf(mn[c] * sinv);
            ((int8_t*)(dst + 128))[lane * 4 + c] = (int8_t)roundf(mx[c] * sinv);
        }
        if (lane == 0) *(float*)(dst + 256) = sd;
    }
}

// Score ALL evicted blocks (up to 16,384 = 1M context!) across rows (1..8) & GQA heads, pick top-K + 1-hop b+1 co-fetch!
extern "C" __global__ void __launch_bounds__(256)
basin_score_blocks_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ d_idx,
    const int32_t* __restrict__ cmap,
    int n_head, int n_kv, int rows, int n_blks, int max_blks,
    int index_mode, float q_scale, float alpha, float stick,
    float* __restrict__ d_scores) {
    // Grid: (ceil(n_blks / 8), n_kv), Block: 256 (8 warps = 8 blocks/CTA)
    int g = (int)blockIdx.y;
    int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
    int blk = (int)blockIdx.x * 8 + warp;
    if (g >= n_kv || blk >= n_blks) return;
    int per = n_head / n_kv;

    float best = -INFINITY;
    if (index_mode == 0) { // SphereIndex (72 B/blk)
        const uint8_t* p = d_idx + ((size_t)g * max_blks + blk) * 72;
        uint16_t cw = *(const uint16_t*)(p + lane * 2);
        float cd = *(const float*)(p + 64);
        float r_lo = f16_to_f32(*(const uint16_t*)(p + 68));
        float r_hi = f16_to_f32(*(const uint16_t*)(p + 70));
        float cv[4] = {
            (float)((int)(cw & 15u) - 7) * cd, (float)((int)((cw >> 4) & 15u) - 7) * cd,
            (float)((int)((cw >> 8) & 15u) - 7) * cd, (float)((int)((cw >> 12) & 15u) - 7) * cd,
        };
        for (int t = 0; t < rows; ++t) {
            for (int hp = 0; hp < per; ++hp) {
                const float* qp = q + ((size_t)t * n_head + (size_t)g * per + hp) * 128 + lane * 4;
                float qv[4] = { qp[0] * q_scale, qp[1] * q_scale, qp[2] * q_scale, qp[3] * q_scale };
                wht_rademacher(qv, lane);
                wht128_warp(qv, lane);
                float dot = warp_sum(qv[0] * cv[0] + qv[1] * cv[1] + qv[2] * cv[2] + qv[3] * cv[3]);
                float qss = qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2] + qv[3] * qv[3];
                float n_lo = sqrtf(warp_sum(lane < 16 ? qss : 0.0f));
                float n_hi = sqrtf(warp_sum(lane >= 16 ? qss : 0.0f));
                best = fmaxf(best, dot + 0.15f * (n_lo * r_lo + n_hi * r_hi));
            }
        }
    } else { // Quest Shrunk-Box INT8 (alpha = 0.25)
        const uint8_t* p = d_idx + ((size_t)g * max_blks + blk) * 260;
        float sd = *(const float*)(p + 256);
        uint32_t umin = *(const uint32_t*)(p + lane * 4);
        uint32_t umax = *(const uint32_t*)(p + 128 + lane * 4);
        float cen[4], half[4];
        float shrink = 0.5f * (1.0f - alpha);
        for (int c = 0; c < 4; ++c) {
            float lo = (float)(int8_t)((umin >> (8 * c)) & 0xffu) * sd;
            float hi = (float)(int8_t)((umax >> (8 * c)) & 0xffu) * sd;
            cen[c] = 0.5f * (lo + hi);
            half[c] = (hi - lo) * shrink;
        }
        for (int t = 0; t < rows; ++t) {
            for (int hp = 0; hp < per; ++hp) {
                const float* qp = q + ((size_t)t * n_head + (size_t)g * per + hp) * 128 + lane * 4;
                float s = 0.0f;
                for (int c = 0; c < 4; ++c) {
                    float qv = qp[c] * q_scale;
                    s += qv * cen[c] + fabsf(qv) * half[c];
                }
                best = fmaxf(best, warp_sum(s));
            }
        }
    }
    if (lane == 0) {
        if (cmap[(size_t)g * max_blks + blk] >= 0) best += stick;
        d_scores[(size_t)g * max_blks + blk] = best;
    }
}

// Select top-K blocks per KV head + best-effort 1-hop successor (b+1) co-fetch, guaranteed <= W_blocks!
extern "C" __global__ void __launch_bounds__(256)
basin_select_topk_kernel(
    float* __restrict__ d_scores,
    int n_kv, int n_blks, int max_blks, int top_k, int w_blocks,
    int32_t* __restrict__ sel_ids, int32_t* __restrict__ sel_cnt) {
    int g = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (g >= n_kv) return;
    float* sc = d_scores + (size_t)g * max_blks;
    int32_t* out = sel_ids + (size_t)g * w_blocks;
    __shared__ float wv[8];
    __shared__ int wi[8];
    __shared__ int cnt;
    if (tid == 0) {
        cnt = 0;
        if (n_blks > 0) { out[cnt++] = 0; sc[0] = -INFINITY; } // always pin sink block 0
    }
    __syncthreads();
    int target_main = min(top_k, min(w_blocks, n_blks));
    while (cnt < target_main) {
        float bv = -INFINITY; int bi = 0x7fffffff;
        for (int b = tid; b < n_blks; b += 256)
            if (sc[b] > bv || (sc[b] == bv && b < bi)) { bv = sc[b]; bi = b; }
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; }
        __syncthreads();
        if (tid == 0) {
            float fv = -INFINITY; int fi = -1;
            for (int w = 0; w < 8; ++w)
                if (wv[w] > fv || (wv[w] == fv && wi[w] < fi)) { fv = wv[w]; fi = wi[w]; }
            if (fi < 0 || fv == -INFINITY) { cnt = target_main; }
            else {
                out[cnt++] = fi;
                sc[fi] = -INFINITY;
                // 1-hop successor co-fetch (BasinKV b+1 prefetch when budget allows!)
                if (fi + 1 < n_blks && cnt < target_main && sc[fi + 1] > -INFINITY) {
                    out[cnt++] = fi + 1;
                    sc[fi + 1] = -INFINITY;
                }
            }
        }
        __syncthreads();
    }
    if (tid == 0) sel_cnt[g] = min(cnt, w_blocks);
}

// Clock-evict cold slab slots & promote missed WHT-INT4 host blocks -> inverse-WHT -> static GPU Q8_0/Q4_0 slab!
extern "C" __global__ void __launch_bounds__(128)
basin_promote_wht4_kernel(
    const uint8_t* __restrict__ h_kc, const float* __restrict__ h_ks,
    const uint8_t* __restrict__ h_vc, const float* __restrict__ h_vs,
    int32_t* __restrict__ cmap, int32_t* __restrict__ owner, int32_t* __restrict__ hand,
    const int32_t* __restrict__ sel_ids, const int32_t* __restrict__ sel_cnt,
    void* __restrict__ slab_k, void* __restrict__ slab_v,
    int n_kv, int B, int w_blocks, int max_blks, int slab_fmt) {
    int g = (int)blockIdx.x;
    if (g >= n_kv) return;
    int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int cnt = sel_cnt[g];
    __shared__ int miss_b[128], miss_s[128], n_miss;
    if (tid == 0) {
        int nm = 0, hnd = hand[g];
        for (int k = 0; k < cnt && nm < 128; ++k) {
            int b = sel_ids[(size_t)g * w_blocks + k];
            if (cmap[(size_t)g * max_blks + b] < 0) {
                while (owner[(size_t)g * w_blocks + hnd] >= 0) {
                    int old_b = owner[(size_t)g * w_blocks + hnd];
                    int keep = 0;
                    for (int m = 0; m < cnt; ++m) if (sel_ids[(size_t)g * w_blocks + m] == old_b) { keep = 1; break; }
                    if (!keep) {
                        cmap[(size_t)g * max_blks + old_b] = -1;
                        owner[(size_t)g * w_blocks + hnd] = -1;
                        break;
                    }
                    hnd = (hnd + 1) % w_blocks;
                }
                int slot = hnd;
                owner[(size_t)g * w_blocks + slot] = b;
                cmap[(size_t)g * max_blks + b] = slot;
                miss_b[nm] = b; miss_s[nm] = slot; ++nm;
                hnd = (hnd + 1) % w_blocks;
            }
        }
        hand[g] = hnd;
        n_miss = nm;
    }
    __syncthreads();
    int nm = n_miss;
    size_t tok_k_b = (slab_fmt == 4) ? 72 : 136; // 64+8 for Q4_0, 128+8 for Q8_0
    size_t tok_v_b = (slab_fmt == 4 || slab_fmt == 3) ? 72 : 136;
    for (int m = 0; m < nm; ++m) {
        int b = miss_b[m], s = miss_s[m];
        long long pos0 = (long long)b * B;
        for (int t = warp; t < B; t += 4) {
            size_t vid = (size_t)(pos0 + t) * n_kv + g;
            size_t dst_tok = ((size_t)g * w_blocks + s) * B + t;
            // K: load WHT-INT4 over PCIe UVA -> inverse WHT -> quantize into static GPU slab
            float kd = h_ks[vid];
            uint16_t kw = *(const uint16_t*)(h_kc + vid * 64 + lane * 2);
            float kv[4] = {
                (float)((int)(kw & 15u) - 7) * kd, (float)((int)((kw >> 4) & 15u) - 7) * kd,
                (float)((int)((kw >> 8) & 15u) - 7) * kd, (float)((int)((kw >> 12) & 15u) - 7) * kd,
            };
            wht128_warp(kv, lane);
            wht_rademacher(kv, lane);
            uint8_t* dst_k = (uint8_t*)slab_k + dst_tok * tok_k_b;
            // Group of 8 lanes = 32 dims (1 Q8_0 or Q4_0 sub-block!)
            float ka = fmaxf(fmaxf(fabsf(kv[0]), fabsf(kv[1])), fmaxf(fabsf(kv[2]), fabsf(kv[3])));
            ka = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, 1));
            ka = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, 2));
            ka = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, 4));
            if (slab_fmt == 4) {
                float d = ka > 0.0f ? (ka / 7.0f) : 1.0f, inv = 1.0f / d;
                uint16_t q4 = (uint16_t)(
                    (min(14, max(0, (int)roundf(kv[0] * inv) + 7)) << 0) |
                    (min(14, max(0, (int)roundf(kv[1] * inv) + 7)) << 4) |
                    (min(14, max(0, (int)roundf(kv[2] * inv) + 7)) << 8) |
                    (min(14, max(0, (int)roundf(kv[3] * inv) + 7)) << 12));
                *(uint16_t*)(dst_k + lane * 2) = q4;
                if ((lane & 7) == 0) ((uint16_t*)(dst_k + 64))[lane >> 3] = f32_to_f16(d);
            } else {
                float d = ka / 127.0f, inv = d != 0.0f ? (1.0f / d) : 0.0f;
                int8_t* pk = (int8_t*)dst_k + lane * 4;
                pk[0] = (int8_t)roundf(kv[0] * inv); pk[1] = (int8_t)roundf(kv[1] * inv);
                pk[2] = (int8_t)roundf(kv[2] * inv); pk[3] = (int8_t)roundf(kv[3] * inv);
                if ((lane & 7) == 0) ((uint16_t*)(dst_k + 128))[lane >> 3] = f32_to_f16(d);
            }
            // V: identical inverse WHT -> static GPU slab
            float vd = h_vs[vid];
            uint16_t vw = *(const uint16_t*)(h_vc + vid * 64 + lane * 2);
            float vv[4] = {
                (float)((int)(vw & 15u) - 7) * vd, (float)((int)((vw >> 4) & 15u) - 7) * vd,
                (float)((int)((vw >> 8) & 15u) - 7) * vd, (float)((int)((vw >> 12) & 15u) - 7) * vd,
            };
            wht128_warp(vv, lane);
            wht_rademacher(vv, lane);
            uint8_t* dst_v = (uint8_t*)slab_v + dst_tok * tok_v_b;
            float va = fmaxf(fmaxf(fabsf(vv[0]), fabsf(vv[1])), fmaxf(fabsf(vv[2]), fabsf(vv[3])));
            va = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, 1));
            va = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, 2));
            va = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, 4));
            if (slab_fmt == 4 || slab_fmt == 3) {
                float d = va > 0.0f ? (va / 7.0f) : 1.0f, inv = 1.0f / d;
                uint16_t q4 = (uint16_t)(
                    (min(14, max(0, (int)roundf(vv[0] * inv) + 7)) << 0) |
                    (min(14, max(0, (int)roundf(vv[1] * inv) + 7)) << 4) |
                    (min(14, max(0, (int)roundf(vv[2] * inv) + 7)) << 8) |
                    (min(14, max(0, (int)roundf(vv[3] * inv) + 7)) << 12));
                *(uint16_t*)(dst_v + lane * 2) = q4;
                if ((lane & 7) == 0) ((uint16_t*)(dst_v + 64))[lane >> 3] = f32_to_f16(d);
            } else {
                float d = va / 127.0f, inv = d != 0.0f ? (1.0f / d) : 0.0f;
                int8_t* pv = (int8_t*)dst_v + lane * 4;
                pv[0] = (int8_t)roundf(vv[0] * inv); pv[1] = (int8_t)roundf(vv[1] * inv);
                pv[2] = (int8_t)roundf(vv[2] * inv); pv[3] = (int8_t)roundf(vv[3] * inv);
                if ((lane & 7) == 0) ((uint16_t*)(dst_v + 128))[lane >> 3] = f32_to_f16(d);
            }
        }
    }
}

// Multi-row exact attention over static GPU BasinKV slab + recent ring (flat O(W) cost from 2K to 1M tokens!)
extern "C" __global__ void __launch_bounds__(128)
basin_attend_slab_kernel(
    const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
    const float* __restrict__ rel_bias,
    const uint8_t* __restrict__ slab_k, const uint8_t* __restrict__ slab_v, int slab_fmt,
    const void* __restrict__ recent_k, const void* __restrict__ recent_v, int ring_slots, int ring_fmt,
    const int32_t* __restrict__ cmap, const int32_t* __restrict__ sel_ids, const int32_t* __restrict__ sel_cnt,
    float* __restrict__ out,
    int n_head, int n_kv, int dim, int n_rel, int extent, int B, int w_blocks, int n_blks, int max_blks,
    float q_scale, long long pos0, int rows) {
    int h = (int)blockIdx.x, t_row = (int)blockIdx.y;
    if (h >= n_head || t_row >= rows) return;
    int g = h / (n_head / n_kv);
    int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    long long pos = pos0 + t_row;

    float ql[4], rl = 0.0f;
    const float* qp = q + ((size_t)t_row * n_head + h) * dim;
    const float* rp = r + ((size_t)t_row * n_head + h) * n_rel;
    float sk = sink[(size_t)t_row * n_head + h];
    for (int k = 0; k < 4; ++k) ql[k] = qp[lane * 4 + k] * q_scale;
    if (lane < n_rel) rl = rp[lane];

    float m_w = 0.0f, l_w = (warp == 0) ? 1.0f : 0.0f; // Inkling virtual sink 0.0
    float o_w[4] = { 0.f, 0.f, 0.f, 0.f };
    size_t tok_k_b = (slab_fmt == 4) ? 72 : 136;
    size_t tok_v_b = (slab_fmt == 4 || slab_fmt == 3) ? 72 : 136;

    int cnt = sel_cnt[g];
    for (int m = 0; m < cnt; ++m) {
        int bid = sel_ids[(size_t)g * w_blocks + m];
        int slot = cmap[(size_t)g * max_blks + bid];
        if (slot < 0) continue;
        for (int t = warp; t < B; t += 4) {
            long long kp = (long long)bid * B + t;
            if (kp > pos) continue;
            size_t tok_idx = ((size_t)g * w_blocks + slot) * B + t;
            const uint8_t* pk = slab_k + tok_idx * tok_k_b;
            const uint8_t* pv = slab_v + tok_idx * tok_v_b;
            float kv[4], vv[4];
            if (slab_fmt == 4) {
                float dk = f16_to_f32(((const uint16_t*)(pk + 64))[lane >> 3]);
                uint16_t wk = *(const uint16_t*)(pk + lane * 2);
                kv[0] = (float)((int)(wk & 15u) - 7) * dk; kv[1] = (float)((int)((wk >> 4) & 15u) - 7) * dk;
                kv[2] = (float)((int)((wk >> 8) & 15u) - 7) * dk; kv[3] = (float)((int)((wk >> 12) & 15u) - 7) * dk;
            } else {
                float dk = f16_to_f32(((const uint16_t*)(pk + 128))[lane >> 3]);
                uint32_t uk = *(const uint32_t*)(pk + lane * 4);
                kv[0] = (float)(int8_t)(uk & 0xffu) * dk; kv[1] = (float)(int8_t)((uk >> 8) & 0xffu) * dk;
                kv[2] = (float)(int8_t)((uk >> 16) & 0xffu) * dk; kv[3] = (float)(int8_t)(uk >> 24) * dk;
            }
            if (slab_fmt == 4 || slab_fmt == 3) {
                float dv = f16_to_f32(((const uint16_t*)(pv + 64))[lane >> 3]);
                uint16_t wv = *(const uint16_t*)(pv + lane * 2);
                vv[0] = (float)((int)(wv & 15u) - 7) * dv; vv[1] = (float)((int)((wv >> 4) & 15u) - 7) * dv;
                vv[2] = (float)((int)((wv >> 8) & 15u) - 7) * dv; vv[3] = (float)((int)((wv >> 12) & 15u) - 7) * dv;
            } else {
                float dv = f16_to_f32(((const uint16_t*)(pv + 128))[lane >> 3]);
                uint32_t uv = *(const uint32_t*)(pv + lane * 4);
                vv[0] = (float)(int8_t)(uv & 0xffu) * dv; vv[1] = (float)(int8_t)((uv >> 8) & 0xffu) * dv;
                vv[2] = (float)(int8_t)((uv >> 16) & 0xffu) * dv; vv[3] = (float)(int8_t)(uv >> 24) * dv;
            }
            long long dist = pos - kp;
            float rb = (lane < n_rel && dist < extent) ? rel_bias[(size_t)dist * n_rel + lane] : 0.0f;
            float sc = warp_sum(ql[0] * kv[0] + ql[1] * kv[1] + ql[2] * kv[2] + ql[3] * kv[3] + rb * rl) - sk;
            float mn = fmaxf(m_w, sc), corr = expf(m_w - mn), pw = expf(sc - mn);
            l_w = l_w * corr + pw;
            for (int k = 0; k < 4; ++k) o_w[k] = o_w[k] * corr + pw * vv[k];
            m_w = mn;
        }
    }

    long long tail_lo = (long long)n_blks * B;
    int n_tail = (pos >= tail_lo) ? (int)(pos - tail_lo + 1) : 0;
    for (int t = warp; t < n_tail; t += 4) {
        long long kp = tail_lo + t;
        long long rcell = kp % ring_slots;
        float kv[4], vv[4];
        load_kv_elem(recent_k, ring_fmt, rcell, n_kv, dim, g, lane, 0, kv);
        load_kv_elem(recent_v, ring_fmt, rcell, n_kv, dim, g, lane, 1, vv);
        long long dist = pos - kp;
        float rb = (lane < n_rel && dist < extent) ? rel_bias[(size_t)dist * n_rel + lane] : 0.0f;
        float sc = warp_sum(ql[0] * kv[0] + ql[1] * kv[1] + ql[2] * kv[2] + ql[3] * kv[3] + rb * rl) - sk;
        float mn = fmaxf(m_w, sc), corr = expf(m_w - mn), pw = expf(sc - mn);
        l_w = l_w * corr + pw;
        for (int k = 0; k < 4; ++k) o_w[k] = o_w[k] * corr + pw * vv[k];
        m_w = mn;
    }

    __shared__ float wm[4], wl[4], wo[4][128];
    if (lane == 0) { wm[warp] = m_w; wl[warp] = l_w; }
    for (int k = 0; k < 4; ++k) wo[warp][lane * 4 + k] = o_w[k];
    __syncthreads();
    if (warp == 0) {
        float m_all = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
        float c0 = expf(wm[0] - m_all), c1 = expf(wm[1] - m_all), c2 = expf(wm[2] - m_all), c3 = expf(wm[3] - m_all);
        float inv_l = 1.0f / (wl[0] * c0 + wl[1] * c1 + wl[2] * c2 + wl[3] * c3);
        float* op = out + ((size_t)t_row * n_head + h) * dim;
        for (int k = 0; k < 4; ++k) {
            int d = lane * 4 + k;
            op[d] = (wo[0][d] * c0 + wo[1][d] * c1 + wo[2][d] * c2 + wo[3][d] * c3) * inv_l;
        }
    }
}

// ---- DFlash2 Drafter Kernels (SM80+ INT8 MMA Tensor Core + BF16 KV Ring + Top-K Selection) ----
__device__ __forceinline__ int df2_u4x4_to_s8x4(uint32_t bytes) {
    int32_t u = (int32_t)(bytes & 0x0f0f0f0fu);
    return __vsub4(u, 0x08080808);
}

__device__ __forceinline__ void df2_mma_m16n8k32_s8(int32_t c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

extern "C" __global__ void df2_q4_tile_kernel(const uint8_t* __restrict__ src, int8_t* __restrict__ q_out,
                                              uint16_t* __restrict__ d_out, int n_out, int n_in) {
    int row = (int)blockIdx.x * 16 + ((int)threadIdx.x >> 4);
    int b0 = ((int)blockIdx.y * 16) + ((int)threadIdx.x & 15);
    int nb = n_in >> 5;
    if (b0 >= nb || row >= n_out) return;
    int tile = b0 >> 4, b_base = tile * 16, r_in_tile = row & 15, c_in_tile = b0 & 15;
    int n_here = min(16, nb - b_base);
    const uint8_t* blk = src + ((size_t)row * nb + b0) * 18;
    size_t tile_blk_base = ((size_t)(row >> 4) * nb + b_base) * 16;
    size_t d_idx = tile_blk_base + (size_t)r_in_tile * n_here + c_in_tile;
    d_out[d_idx] = *(const uint16_t*)blk;
    size_t q_base = (tile_blk_base + (size_t)r_in_tile * n_here + c_in_tile) * 32;
    for (int j = 0; j < 16; ++j) {
        uint8_t byte = blk[2 + j];
        q_out[q_base + j] = (int8_t)((byte & 0xF) - 8);
        q_out[q_base + 16 + j] = (int8_t)((byte >> 4) - 8);
    }
}

extern "C" __global__ void df2_quant_rows_kernel(const float* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ xd, int K) {
    int r = (int)blockIdx.x, b = (int)blockIdx.y, l = (int)threadIdx.x;
    float v = x[(size_t)r * K + b * 32 + l];
    float amax = warp_max(fabsf(v));
    float d = amax / 127.0f, inv = d != 0.0f ? 1.0f / d : 0.0f;
    xq[((size_t)b * 8 + r) * 32 + l] = (int8_t)roundf(v * inv);
    if (l == 0) xd[(size_t)b * 8 + r] = d;
}

extern "C" __global__ void df2_rms_quant_kernel(const float* __restrict__ h, const float* __restrict__ gamma,
                                                float* __restrict__ xn, int N, float eps,
                                                int8_t* __restrict__ xq, float* __restrict__ xd) {
    int r = (int)blockIdx.x, tid = (int)threadIdx.x;
    int warp = tid >> 5, lane = tid & 31, nb = N >> 5;
    const float* hr = h + (size_t)r * N;
    __shared__ float part[32], sc;
    float ss = 0.0f;
    for (int i = tid; i < N; i += (int)blockDim.x) ss += hr[i] * hr[i];
    ss = block_sum(ss, part);
    if (tid == 0) sc = rsqrtf(ss / (float)N + eps);
    __syncthreads();
    for (int blk = warp; blk < nb; blk += 8) {
        int i = blk * 32 + lane;
        float v = hr[i] * sc * gamma[i];
        if (xn) xn[(size_t)r * N + i] = v;
        float amax = warp_max(fabsf(v));
        float d = amax / 127.0f, inv = d != 0.0f ? 1.0f / d : 0.0f;
        xq[((size_t)blk * 8 + r) * 32 + lane] = (int8_t)roundf(v * inv);
        if (lane == 0) xd[(size_t)blk * 8 + r] = d;
    }
}

extern "C" __global__ void df2_conv_quant_kernel(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride,
                                                 const float* __restrict__ base, int rows, int H, int group,
                                                 int8_t* __restrict__ xq, float* __restrict__ xd) {
    int r = (int)blockIdx.x, tid = (int)threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int blk = (int)blockIdx.y * 8 + warp;
    if (blk * 32 >= H || r >= rows) return;
    int c = blk * 32 + lane, groups = H / group;
    float acc = 0.0f;
    for (int o = 0; o < 2; ++o) {
        if (r >= o) {
            float k = base[(size_t)o * H + c] + dyn[(size_t)r * dyn_stride + (size_t)o * groups + (c / group)];
            acc += k * x[(size_t)(r - o) * H + c];
        }
    }
    float amax = warp_max(fabsf(acc));
    float d = amax / 127.0f, inv = d != 0.0f ? 1.0f / d : 0.0f;
    xq[((size_t)blk * 8 + r) * 32 + lane] = (int8_t)roundf(acc * inv);
    if (lane == 0) xd[(size_t)blk * 8 + r] = d;
}

extern "C" __global__ void df2_swiglu_quant_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                                   int N, int8_t* __restrict__ xq, float* __restrict__ xd) {
    int r = (int)blockIdx.x, tid = (int)threadIdx.x;
    for (int i = tid; i < N; i += (int)blockDim.x) {
        float g = gate[(size_t)r * N + i], u = up[(size_t)r * N + i];
        float v = (g / (1.0f + expf(-g))) * u;
        float amax = warp_max(fabsf(v));
        float d = amax / 127.0f, inv = d != 0.0f ? 1.0f / d : 0.0f;
        int b = i >> 5, l = i & 31;
        xq[((size_t)b * 8 + r) * 32 + l] = (int8_t)roundf(v * inv);
        if (l == 0) xd[(size_t)b * 8 + r] = d;
    }
}

extern "C" __global__ void __launch_bounds__(128)
df2_gemm_tc_kernel(const int8_t* __restrict__ wq, const uint16_t* __restrict__ wd,
                   const int8_t* __restrict__ xq, const float* __restrict__ xd,
                   float* __restrict__ y, int n_in, int n_out, int ncols) {
    // One block of 4 warps = 4 output row tiles of 16 (64 rows total per blockIdx.x!)
    int row_tile = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    int r0 = row_tile * 16;
    if (r0 >= n_out) return;
    int lane = (int)threadIdx.x & 31;
    int group = lane >> 2, tid4 = lane & 3;
    int nb = n_in >> 5, nb_tiles = (nb + 15) >> 4;
    float acc2[4] = {0.f};

    for (int tile = 0; tile < nb_tiles; ++tile) {
        int b_base = tile * 16;
        int n_here = min(16, nb - b_base);
        size_t tile_blk_base = ((size_t)row_tile * nb + b_base) * 16;
        const uint16_t* dbase = wd + tile_blk_base;
        const int8_t* qbase = wq + tile_blk_base * 32;
        for (int b = 0; b < n_here; ++b) {
            int blk_k = b_base + b;
            // Wait: rows 0..15 share m16n8k32 across warp!
            const int8_t* qrow0 = qbase + ((size_t)group * n_here + b) * 32;
            const int8_t* qrow1 = qbase + ((size_t)(group + 8) * n_here + b) * 32;
            uint32_t a0 = *(const uint32_t*)(qrow0 + tid4 * 4);
            uint32_t a1 = *(const uint32_t*)(qrow1 + tid4 * 4);
            uint32_t a2 = *(const uint32_t*)(qrow0 + 16 + tid4 * 4);
            uint32_t a3 = *(const uint32_t*)(qrow1 + 16 + tid4 * 4);
            const int8_t* xb = xq + ((size_t)blk_k * 8 + group) * 32;
            uint32_t b0 = (group < ncols) ? *(const uint32_t*)(xb + tid4 * 4) : 0u;
            uint32_t b1 = (group < ncols) ? *(const uint32_t*)(xb + 16 + tid4 * 4) : 0u;
            int32_t c[4] = {0, 0, 0, 0};
            df2_mma_m16n8k32_s8(c, a0, a1, a2, a3, b0, b1);
            float w_d0 = f16_to_f32(dbase[group * n_here + b]);
            float w_d1 = f16_to_f32(dbase[(group + 8) * n_here + b]);
            int col0 = tid4 * 2, col1 = tid4 * 2 + 1;
            float xd0 = (col0 < ncols) ? xd[(size_t)blk_k * 8 + col0] : 0.0f;
            float xd1 = (col1 < ncols) ? xd[(size_t)blk_k * 8 + col1] : 0.0f;
            acc2[0] += (float)c[0] * (w_d0 * xd0);
            acc2[1] += (float)c[1] * (w_d0 * xd1);
            acc2[2] += (float)c[2] * (w_d1 * xd0);
            acc2[3] += (float)c[3] * (w_d1 * xd1);
        }
    }
    int col0 = tid4 * 2, col1 = tid4 * 2 + 1;
    if (col0 < ncols) {
        if (r0 + group < n_out) y[(size_t)col0 * n_out + r0 + group] = acc2[0];
        if (r0 + group + 8 < n_out) y[(size_t)col0 * n_out + r0 + group + 8] = acc2[2];
    }
    if (col1 < ncols) {
        if (r0 + group < n_out) y[(size_t)col1 * n_out + r0 + group] = acc2[1];
        if (r0 + group + 8 < n_out) y[(size_t)col1 * n_out + r0 + group + 8] = acc2[3];
    }
}

extern "C" __global__ void df2_conv_rms_quant_kernel(
    const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride,
    const float* __restrict__ base, float* __restrict__ h, const float* __restrict__ gamma,
    float* __restrict__ xn, int rows, int H, int group, float eps,
    int8_t* __restrict__ xq, float* __restrict__ xd) {
    int r = (int)blockIdx.x, tid = (int)threadIdx.x;
    int warp = tid >> 5, lane = tid & 31, nb = H >> 5, groups = H / group;
    if (r >= rows) return;
    __shared__ float part[32], sc;
    float v_arr[12];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        int blk = warp + j * 8;
        v_arr[j] = 0.0f;
        if (blk < nb) {
            int c = blk * 32 + lane;
            float acc = 0.0f;
            for (int o = 0; o < 2; ++o) {
                if (r >= o) {
                    float k = base[(size_t)o * H + c] + dyn[(size_t)r * dyn_stride + (size_t)o * groups + (c / group)];
                    acc += k * x[(size_t)(r - o) * H + c];
                }
            }
            float hv = h[(size_t)r * H + c] + acc;
            h[(size_t)r * H + c] = hv;
            v_arr[j] = hv;
            ss += hv * hv;
        }
    }
    ss = block_sum(ss, part);
    if (tid == 0) sc = rsqrtf(ss / (float)H + eps);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        int blk = warp + j * 8;
        if (blk < nb) {
            int c = blk * 32 + lane;
            float y = v_arr[j] * sc * gamma[c];
            if (xn) xn[(size_t)r * H + c] = y;
            float amax = warp_max(fabsf(y));
            float d = amax / 127.0f, inv = d != 0.0f ? 1.0f / d : 0.0f;
            xq[((size_t)blk * 8 + r) * 32 + lane] = (int8_t)roundf(y * inv);
            if (lane == 0) xd[(size_t)blk * 8 + r] = d;
        }
    }
}

extern "C" __global__ void df2_tap_rows_kernel(const float* __restrict__ r0, const float* __restrict__ r1,
                                               const float* __restrict__ r2, const float* __restrict__ r3,
                                               float* __restrict__ out, int H, int rows) {
    int i = (int)blockIdx.x * blockDim.x + threadIdx.x;
    int r = (int)blockIdx.y;
    if (i >= H || r >= rows) return;
    size_t src = (size_t)r * H + i;
    size_t dst = (size_t)r * (4 * (size_t)H) + i;
    out[dst] = r0[src];
    out[dst + H] = r1[src];
    out[dst + 2 * H] = r2[src];
    out[dst + 3 * H] = r3[src];
}

extern "C" __global__ void df2_norm_rope_qk_kernel(
    const float* __restrict__ qin, const float* __restrict__ kin, const float* __restrict__ vin,
    const float* __restrict__ gq, const float* __restrict__ gk,
    int32_t pos0, float theta,
    float* __restrict__ qout, float* __restrict__ kout,
    uint16_t* __restrict__ kring, uint16_t* __restrict__ vring,
    int q_heads, int kv_heads, int ring_slots, int rows, float eps, int write_ring) {
    // blockIdx.x = row, blockIdx.y = b, 128 threads
    int r = (int)blockIdx.x, b = (int)blockIdx.y, d = (int)threadIdx.x;
    int is_k = (write_ring != 0) || (b >= q_heads);
    int h = (write_ring != 0) ? b : (is_k ? (b - q_heads) : b);
    if (r >= rows || (is_k && h >= kv_heads) || (!is_k && h >= q_heads)) return;
    const float* xptr = is_k ? (kin + ((size_t)r * kv_heads + h) * 128) : (qin + ((size_t)r * q_heads + h) * 128);
    const float* g = is_k ? gk : gq;
    __shared__ float y[128], part[4];
    float x = xptr[d];
    float ss = warp_sum(x * x);
    if ((d & 31) == 0) part[d >> 5] = ss;
    __syncthreads();
    float tot = part[0] + part[1] + part[2] + part[3];
    float v = x * rsqrtf(tot / 128.0f + eps) * g[d];
    y[d] = v;
    __syncthreads();
    int i = d & 63;
    int32_t p = pos0 + r;
    double inv_f = pow((double)theta, -2.0 * (double)i / 128.0);
    // PolyStrata range-reduces the angle in DOUBLE and only then takes the float sine and cosine: see
    // kernels/cuda/dflash2.cu, rope_table_inv_kernel, which subtracts two_pi * rint of the angle over two_pi
    // before one sincosf.  Near position 0 the two forms agree to within a bit and the 36-token prompt cannot
    // tell them apart; a float angle already holds 2.4e-4 rad at position 2048 and 0.03 rad at 500000, a tenth
    // of a cycle of the fastest RoPE frequency.
    double ang_d = (double)p * inv_f;
    const double two_pi = 6.283185307179586476925286766559;
    ang_d -= two_pi * floor(ang_d / two_pi + 0.5);
    float ang = (float)ang_d;
    float cs = cosf(ang), sn = sinf(ang);
    float res = (d < 64) ? (v * cs - y[d + 64] * sn) : (v * cs + y[d - 64] * sn);
    if (write_ring != 0) {
        int slot = p % ring_slots;
        size_t at = ((size_t)h * ring_slots + slot) * 128 + d;
        kring[at] = f32_to_bf16(res);
        vring[at] = f32_to_bf16(vin[((size_t)r * kv_heads + h) * 128 + d]);
    } else if (!is_k) {
        qout[((size_t)r * q_heads + h) * 128 + d] = res;
    } else {
        kout[((size_t)r * kv_heads + h) * 128 + d] = res;
    }
}

extern "C" __global__ void __launch_bounds__(128)
df2_attn_bf16_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kring, const uint16_t* __restrict__ vring,
                     const float* __restrict__ kblk, const float* __restrict__ vblk,
                     float* __restrict__ out, int32_t s_ctx, int32_t lo_ctx,
                     int q_heads, int kv_heads, int window, int ring_slots, int rows, int blk_rows) {
    int h = (int)blockIdx.x, r = (int)blockIdx.y;
    if (h >= q_heads || r >= rows) return;
    int g = h / (q_heads / kv_heads);
    int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int nctx = max(0, s_ctx - lo_ctx);
    int nkeys = nctx + blk_rows;
    float sc_q = rsqrtf(128.0f);
    float ql[4];
    const float* qp = q + ((size_t)r * q_heads + h) * 128;
    for (int c = 0; c < 4; ++c) ql[c] = qp[lane * 4 + c] * sc_q;
    float m_w = -INFINITY, l_w = 0.0f, o_w[4] = {0.f, 0.f, 0.f, 0.f};
    for (int j = warp; j < nkeys; j += 4) {
        float kv[4], vv[4];
        if (j < nctx) {
            int kp = lo_ctx + j;
            if (kp <= s_ctx + r - window) continue;
            int slot = kp % ring_slots;
            size_t at = ((size_t)g * ring_slots + slot) * 128 + lane * 4;
            for (int c = 0; c < 4; ++c) {
                kv[c] = bf16_to_f32(kring[at + c]);
                vv[c] = bf16_to_f32(vring[at + c]);
            }
        } else {
            int bi = j - nctx;
            size_t at = ((size_t)bi * kv_heads + g) * 128 + lane * 4;
            for (int c = 0; c < 4; ++c) {
                kv[c] = kblk[at + c];
                vv[c] = vblk[at + c];
            }
        }
        float dot = ql[0] * kv[0] + ql[1] * kv[1] + ql[2] * kv[2] + ql[3] * kv[3];
        float s = warp_sum(dot);
        float m_new = fmaxf(m_w, s), corr = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new), p_w = expf(s - m_new);
        l_w = l_w * corr + p_w;
        for (int c = 0; c < 4; ++c) o_w[c] = o_w[c] * corr + p_w * vv[c];
        m_w = m_new;
    }
    __shared__ float wm[4], wl[4], wo[4][128];
    if (lane == 0) { wm[warp] = m_w; wl[warp] = l_w; }
    for (int c = 0; c < 4; ++c) wo[warp][lane * 4 + c] = o_w[c];
    __syncthreads();
    if (warp == 0) {
        float m_all = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
        float c0 = (wm[0] == -INFINITY) ? 0.f : expf(wm[0] - m_all);
        float c1 = (wm[1] == -INFINITY) ? 0.f : expf(wm[1] - m_all);
        float c2 = (wm[2] == -INFINITY) ? 0.f : expf(wm[2] - m_all);
        float c3 = (wm[3] == -INFINITY) ? 0.f : expf(wm[3] - m_all);
        float l_all = wl[0] * c0 + wl[1] * c1 + wl[2] * c2 + wl[3] * c3;
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        float* op = out + ((size_t)r * q_heads + h) * 128;
        for (int c = 0; c < 4; ++c) {
            int d = lane * 4 + c;
            op[d] = (wo[0][d] * c0 + wo[1][d] * c1 + wo[2][d] * c2 + wo[3][d] * c3) * inv_l;
        }
    }
}

extern "C" __global__ void df2_topk_part_kernel(const float* __restrict__ logits, float* __restrict__ cval,
                                                int32_t* __restrict__ cidx, int n_keep, int stride, int topk, int n_blocks) {
    __shared__ float vals[2048];
    __shared__ float wv[8];
    __shared__ int wi[8];
    int blk = (int)blockIdx.x, row = (int)blockIdx.y, tid = (int)threadIdx.x;
    int chunk = (n_keep + n_blocks - 1) / n_blocks;
    int c0 = blk * chunk, c1 = min(n_keep, c0 + chunk);
    int cs = max(0, c1 - c0);
    const float* lg = logits + (size_t)row * stride;
    for (int i = tid; i < cs && i < 2048; i += 256) vals[i] = lg[c0 + i];
    __syncthreads();
    for (int k = 0; k < topk; ++k) {
        float bv = -INFINITY; int bi = 0x7fffffff;
        for (int i = tid; i < cs && i < 2048; i += 256)
            if (vals[i] > bv || (vals[i] == bv && i < bi)) { bv = vals[i]; bi = i; }
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; }
        __syncthreads();
        if (tid == 0) {
            float v = -INFINITY; int ix = 0x7fffffff;
            for (int w = 0; w < 8; ++w)
                if (wv[w] > v || (wv[w] == v && wi[w] < ix)) { v = wv[w]; ix = wi[w]; }
            size_t o = ((size_t)row * n_blocks + blk) * topk + k;
            cval[o] = v;
            cidx[o] = (v == -INFINITY) ? -1 : (c0 + ix);
            if (v != -INFINITY) vals[ix] = -INFINITY;
        }
        __syncthreads();
    }
}

extern "C" __global__ void df2_topk_merge_kernel(const float* __restrict__ cval, const int32_t* __restrict__ cidx,
                                                 float* __restrict__ val, int32_t* __restrict__ tok, int n_blocks, int topk) {
    __shared__ float sv[4096];
    __shared__ int si[4096];
    __shared__ float wv[8];
    __shared__ int wi[8], wp[8];
    int nc = n_blocks * topk, row = (int)blockIdx.x, tid = (int)threadIdx.x;
    for (int i = tid; i < nc; i += 256) { sv[i] = cval[(size_t)row * nc + i]; si[i] = cidx[(size_t)row * nc + i]; }
    __syncthreads();
    for (int k = 0; k < topk; ++k) {
        float bv = -INFINITY; int bi = 0x7fffffff, bp = -1;
        for (int i = tid; i < nc; i += 256)
            if (si[i] >= 0 && (sv[i] > bv || (sv[i] == bv && si[i] < bi))) { bv = sv[i]; bi = si[i]; bp = i; }
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o), op = __shfl_xor_sync(0xffffffffu, bp, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
        }
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; wp[tid >> 5] = bp; }
        __syncthreads();
        if (tid == 0) {
            float v = -INFINITY; int ix = 0x7fffffff, p = -1;
            for (int w = 0; w < 8; ++w)
                if (wv[w] > v || (wv[w] == v && wi[w] < ix)) { v = wv[w]; ix = wi[w]; p = wp[w]; }
            if (p >= 0) si[p] = -1;
            val[(size_t)row * topk + k] = v;
            tok[(size_t)row * topk + k] = (p >= 0) ? ix : 0;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float df2_q4at(const uint8_t* row, int i) {
    const uint8_t* blk = row + (size_t)(i >> 5) * 18;
    float d = f16_to_f32(*(const uint16_t*)blk);
    int j = i & 31, b = blk[2 + (j & 15)];
    return (float)(((j < 16) ? (b & 15) : (b >> 4)) - 8) * d;
}

extern "C" __global__ void df2_select_q4_kernel(
    const float* __restrict__ hp, const float* __restrict__ unary, const int32_t* __restrict__ tok,
    const uint8_t* __restrict__ pred_cb, const uint8_t* __restrict__ succ_cb,
    int rank, int topk, int rows, int32_t anchor_tok, int32_t* __restrict__ out_tok, float* __restrict__ out_prob) {
    __shared__ float vp[256], sc[16];
    __shared__ int prev;
    int tid = (int)threadIdx.x, w = tid >> 5, lane = tid & 31;
    if (tid == 0) prev = anchor_tok;
    __syncthreads();
    size_t row_b = (size_t)(rank >> 5) * 18;
    for (int i = 0; i < rows; ++i) {
        vp[tid] = df2_q4at(pred_cb + (size_t)prev * row_b, tid) * hp[(size_t)i * rank + tid];
        __syncthreads();
        for (int j = w * 2; j < w * 2 + 2 && j < topk; ++j) {
            int t = tok[i * topk + j];
            const uint8_t* sr = succ_cb + (size_t)t * row_b;
            float acc = 0.0f;
            for (int e = 0; e < 8; ++e) acc += df2_q4at(sr, lane * 8 + e) * vp[lane * 8 + e];
            acc = warp_sum(acc);
            if (lane == 0) sc[j] = unary[i * topk + j] + acc;
        }
        __syncthreads();
        if (tid == 0) {
            int bj = 0; float bv = sc[0];
            for (int j = 1; j < topk; ++j) if (sc[j] > bv) { bv = sc[j]; bj = j; }
            float z = 0.0f;
            for (int j = 0; j < topk; ++j) z += expf(sc[j] - bv);
            out_tok[i] = tok[i * topk + bj];
            out_prob[i] = 1.0f / z;
            prev = out_tok[i];
        }
        __syncthreads();
    }
}
"#;

    // ink_flash_tc_kernel's shared memory (issue #34), the kernel's own INK_TC_SMEM: keys and values of both
    // 64-key buffers, 64 * 136 halves each, then the block's r, 64 tokens * 3 heads * 16 floats
    // = 4 * 64 * 136 * 2 + 64 * 3 * 16 * 4 = 81,920 bytes.  Above 48 KiB, so the kernel needs the opt-in size.
    pub const INK_TC_SMEM_BYTES: u32 = 4 * 64 * 136 * 2 + 64 * 3 * 16 * 4;

    pub struct CudaKernels {
        pub module: CuModule,
        pub quantize_q8_1: CuFunction,
        pub rms_norm: CuFunction,
        pub situ_rows: CuFunction,
        pub moe_gather_f16: CuFunction,
        pub situ_to_f16: CuFunction,
        pub moe_scatter_add: CuFunction,
        pub f32_to_f16: CuFunction,
        pub dequant_to_f16: CuFunction,
        pub mmvq: CuFunction,
        pub mmvq_q8_0_c1: CuFunction,
        pub mmvq_mixed: CuFunction,
        pub mmvq_mixed_c1: CuFunction,
        pub moe_ids_mmvq: CuFunction,
        pub stager_wait: CuFunction,
        pub moe_gather_q8: CuFunction,
        pub moe_group_gpu: CuFunction,
        pub moe_grouped_mmvq: CuFunction,
        pub moe_fused_gu_tc: CuFunction,
        pub moe_fused_dn_tc: CuFunction,
        pub embed_lookup: CuFunction,
        pub ink_mix: CuFunction,
        pub ink_ctrl_down: CuFunction,
        pub ink_control3_gate: CuFunction,
        pub ink_control3_gate_rms_q8: CuFunction,
        pub ink_qkv_win: CuFunction,
        pub ink_mul_sigmoid: CuFunction,
        pub ink_mul_sigmoid_q8_1: CuFunction,
        pub ink_conv_update: CuFunction,
        pub ink_flash_exact: CuFunction,
        pub ink_flash_gqa3: CuFunction,
        pub ink_flash_gqa3_tile: CuFunction,
        pub ink_flash_tc: CuFunction,
        pub route_rows_ring: CuFunction,
        pub bell_sum_add: CuFunction,
        pub route_rows_only: CuFunction,
        pub moe_pack_count: CuFunction,
        pub moe_pack_prefix: CuFunction,
        pub moe_pack_emit: CuFunction,
        pub moe_sum_add_prefill: CuFunction,
        pub decay_uses: CuFunction,
        pub ink_softcap: CuFunction,
        pub argmax_f32: CuFunction,
        pub zha_store_q4: CuFunction,
        pub zha_build_chunk: CuFunction,
        pub zha_score_select_dec: CuFunction,
        pub zha_pool_fill: CuFunction,
        pub zha_attend_exact_dec: CuFunction,
        pub zha_cache_evict_from: CuFunction,
        pub zha_score_dec_multi: CuFunction,
        pub zha_pick_select_dec_multi: CuFunction,
        pub zha_tail_dec_multi: CuFunction,
        pub zha_exact_dec_multi: CuFunction,
        pub basin_store_wht4: CuFunction,
        pub basin_build_index: CuFunction,
        pub basin_score_blocks: CuFunction,
        pub basin_select_topk: CuFunction,
        pub basin_promote_wht4: CuFunction,
        pub basin_attend_slab: CuFunction,
        pub df2_q4_tile: CuFunction,
        pub df2_quant_rows: CuFunction,
        pub df2_rms_quant: CuFunction,
        pub df2_swiglu_quant: CuFunction,
        pub df2_gemm_tc: CuFunction,
        pub df2_conv_quant: CuFunction,
        pub df2_conv_rms_quant: CuFunction,
        pub df2_tap_rows: CuFunction,
        pub df2_norm_rope_qk: CuFunction,
        pub df2_attn_bf16: CuFunction,
        pub df2_topk_part: CuFunction,
        pub df2_topk_merge: CuFunction,
        pub df2_select_q4: CuFunction,
    }

    unsafe impl Send for CudaKernels {}
    unsafe impl Sync for CudaKernels {}

    impl CudaKernels {
        pub fn compile(cu: &CuContextState) -> Result<Self, String> {
            let src = format!("{}\n{}\n{}", CUDA_KERNEL_COMMON, CUDA_KERNEL_MMVQ, CUDA_KERNEL_INKLING);
            let full_src = format!("{}\n{}", src, CUDA_KERNEL_ZHA_DF2);
            let arch = format!("compute_{}{}", cu.sm_major, cu.sm_minor);
            let ptx = cu.api.compile_or_load_ptx(&full_src, &arch, "strata8gb_all")?;
            let mut module = ptr::null_mut();
            unsafe {
                cu.api.ck((cu.api.cu_module_load_data)(&mut module, ptx.as_ptr() as *const c_void), "cuModuleLoadData")?;
            }
            let get_fn = |name: &str| -> Result<CuFunction, String> {
                let cname = CString::new(name).unwrap();
                let mut f = ptr::null_mut();
                unsafe { cu.api.ck((cu.api.cu_module_get_function)(&mut f, module, cname.as_ptr()), name)? };
                Ok(f)
            };
            let set_const = |sym: &str, bytes: &[u8]| -> Result<(), String> {
                let cname = CString::new(sym).unwrap();
                let mut dp = 0u64;
                let mut sz = 0usize;
                unsafe {
                    cu.api.ck((cu.api.cu_module_get_global)(&mut dp, &mut sz, module, cname.as_ptr()), sym)?;
                    if sz < bytes.len() {
                        return Err(format!("Constant {} size {} < {}", sym, sz, bytes.len()));
                    }
                    cu.api.ck((cu.api.cu_memcpy_htod_async)(dp, bytes.as_ptr() as *const c_void, bytes.len(), cu.st_main), sym)?;
                }
                cu.sync()?;
                Ok(())
            };
            let iq3_b = unsafe { std::slice::from_raw_parts(IQ3S_GRID.as_ptr() as *const u8, IQ3S_GRID.len() * 4) };
            let iq2_b = unsafe { std::slice::from_raw_parts(IQ2S_GRID.as_ptr() as *const u8, IQ2S_GRID.len() * 8) };
            let iq4_b = unsafe { std::slice::from_raw_parts(KVALUES_IQ4NL.as_ptr() as *const u8, 16) };
            let fp4_b = unsafe { std::slice::from_raw_parts(KVALUES_FP4.as_ptr() as *const u8, 16) };
            set_const("d_iq3s_grid", iq3_b)?;
            set_const("d_iq2s_grid", iq2_b)?;
            set_const("c_kvalues_iq4nl", iq4_b)?;
            set_const("c_kvalues_fp4", fp4_b)?;

            Ok(Self {
                module,
                quantize_q8_1: get_fn("quantize_q8_1_kernel")?,
                rms_norm: get_fn("rms_norm_kernel")?,
                situ_rows: get_fn("situ_rows_kernel")?,
                moe_gather_f16: get_fn("moe_gather_f16_kernel")?,
                situ_to_f16: get_fn("situ_to_f16_kernel")?,
                moe_scatter_add: get_fn("moe_scatter_add_kernel")?,
                f32_to_f16: get_fn("f32_to_f16_kernel")?,
                dequant_to_f16: get_fn("dequant_to_f16_kernel")?,
                mmvq: get_fn("mmvq_kernel")?,
                mmvq_q8_0_c1: get_fn("mmvq_q8_0_c1_kernel")?,
                mmvq_mixed: get_fn("mmvq_mixed_kernel")?,
                mmvq_mixed_c1: get_fn("mmvq_mixed_c1_kernel")?,
                moe_ids_mmvq: get_fn("moe_ids_mmvq_kernel")?,
                stager_wait: get_fn("stager_wait_kernel")?,
                moe_gather_q8: get_fn("moe_gather_q8_kernel")?,
                moe_group_gpu: get_fn("moe_group_gpu_kernel")?,
                moe_grouped_mmvq: get_fn("moe_grouped_mmvq_kernel")?,
                moe_fused_gu_tc: get_fn("moe_fused_gu_tc_kernel")?,
                moe_fused_dn_tc: get_fn("moe_fused_dn_tc_kernel")?,
                embed_lookup: get_fn("embed_lookup_kernel")?,
                ink_mix: get_fn("ink_mix_kernel")?,
                ink_ctrl_down: get_fn("ink_ctrl_down_kernel")?,
                ink_control3_gate: get_fn("ink_control3_gate_kernel")?,
                ink_control3_gate_rms_q8: get_fn("ink_control3_gate_rms_q8_kernel")?,
                ink_qkv_win: get_fn("ink_qkv_win_kernel")?,
                ink_mul_sigmoid: get_fn("ink_mul_sigmoid_kernel")?,
                ink_mul_sigmoid_q8_1: get_fn("ink_mul_sigmoid_q8_1_kernel")?,
                ink_conv_update: get_fn("ink_conv_update_kernel")?,
                ink_flash_exact: get_fn("ink_flash_exact_kernel")?,
                ink_flash_gqa3: get_fn("ink_flash_gqa3_kernel")?,
                ink_flash_gqa3_tile: get_fn("ink_flash_gqa3_tile_kernel")?,
                ink_flash_tc: {
                    // 81,920 bytes of shared memory a block: the opt-in size of sm_86 (99 KiB), as
                    // zha_pick_select_dec_multi does for its 64 KiB
                    let f = get_fn("ink_flash_tc_kernel")?;
                    unsafe {
                        let rc = (cu.api.cu_func_set_attribute)(
                            f,
                            crate::cu::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            INK_TC_SMEM_BYTES as i32,
                        );
                        if rc != 0 {
                            eprintln!(
                                "[strata8gb] ink_flash_tc: cuFuncSetAttribute({} bytes) failed, CUDA error {}: its launch will be refused",
                                INK_TC_SMEM_BYTES, rc
                            );
                        }
                    }
                    f
                },
                route_rows_ring: get_fn("route_rows_ring_kernel")?,
                bell_sum_add: get_fn("bell_sum_add_kernel")?,
                route_rows_only: get_fn("route_rows_only_kernel")?,
                moe_pack_count: get_fn("moe_pack_count_kernel")?,
                moe_pack_prefix: get_fn("moe_pack_prefix_kernel")?,
                moe_pack_emit: get_fn("moe_pack_emit_kernel")?,
                moe_sum_add_prefill: get_fn("moe_sum_add_prefill_kernel")?,
                decay_uses: get_fn("decay_uses_kernel")?,
                ink_softcap: get_fn("ink_softcap_kernel")?,
                argmax_f32: get_fn("argmax_f32_kernel")?,
                zha_store_q4: get_fn("zha_store_q4_kernel")?,
                zha_build_chunk: get_fn("zha_build_chunk_kernel")?,
                zha_score_select_dec: get_fn("zha_score_select_dec_kernel")?,
                zha_pool_fill: get_fn("zha_pool_fill_kernel")?,
                zha_attend_exact_dec: get_fn("zha_attend_exact_dec_kernel")?,
                zha_cache_evict_from: get_fn("zha_cache_evict_from_kernel")?,
                zha_score_dec_multi: get_fn("zha_score_dec_multi_kernel")?,
                zha_pick_select_dec_multi: {
                    let f = get_fn("zha_pick_select_dec_multi_kernel")?;
                    unsafe {
                        let _ = (cu.api.cu_func_set_attribute)(
                            f,
                            crate::cu::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            65536,
                        );
                    }
                    f
                },
                zha_tail_dec_multi: get_fn("zha_tail_dec_multi_kernel")?,
                zha_exact_dec_multi: get_fn("zha_exact_dec_multi_kernel")?,
                basin_store_wht4: get_fn("basin_store_wht4_kernel")?,
                basin_build_index: get_fn("basin_build_index_kernel")?,
                basin_score_blocks: get_fn("basin_score_blocks_kernel")?,
                basin_select_topk: get_fn("basin_select_topk_kernel")?,
                basin_promote_wht4: get_fn("basin_promote_wht4_kernel")?,
                basin_attend_slab: get_fn("basin_attend_slab_kernel")?,
                df2_q4_tile: get_fn("df2_q4_tile_kernel")?,
                df2_quant_rows: get_fn("df2_quant_rows_kernel")?,
                df2_rms_quant: get_fn("df2_rms_quant_kernel")?,
                df2_swiglu_quant: get_fn("df2_swiglu_quant_kernel")?,
                df2_gemm_tc: get_fn("df2_gemm_tc_kernel")?,
                df2_conv_quant: get_fn("df2_conv_quant_kernel")?,
                df2_conv_rms_quant: get_fn("df2_conv_rms_quant_kernel")?,
                df2_tap_rows: get_fn("df2_tap_rows_kernel")?,
                df2_norm_rope_qk: get_fn("df2_norm_rope_qk_kernel")?,
                df2_attn_bf16: get_fn("df2_attn_bf16_kernel")?,
                df2_topk_part: get_fn("df2_topk_part_kernel")?,
                df2_topk_merge: get_fn("df2_topk_merge_kernel")?,
                df2_select_q4: get_fn("df2_select_q4_kernel")?,
            })
        }

        #[inline]
        pub fn launch(&self, cu: &CuContextState, f: CuFunction, grid: (u32, u32, u32), block: (u32, u32, u32),
                      smem: u32, stream: CuStream, params: &mut [*mut c_void]) -> Result<(), String> {
            unsafe {
                cu.api.ck(
                    (cu.api.cu_launch_kernel)(
                        f, grid.0, grid.1, grid.2, block.0, block.1, block.2, smem, stream,
                        params.as_mut_ptr(), ptr::null_mut(),
                    ),
                    "cuLaunchKernel",
                )
            }
        }
    }
}

// === PART 3 PLACEHOLDER: ENGINE + ZHA + DFLASH2 + CLI/HTTP ===

fn self_test_cpu(model_path: &Path, df2_path: Option<&Path>, zha_path: Option<&Path>) -> Result<(), String> {
    println!("=== strata8gb CPU Self-Test ===");
    let t0 = Instant::now();
    let g = gguf::GgufFile::open(model_path)?;
    println!(
        "Loaded GGUF {} in {:.1} ms (v{}, {} tensors, align={})",
        model_path.display(),
        t0.elapsed().as_secs_f64() * 1000.0,
        g.version,
        g.tensors.len(),
        g.alignment
    );
    let arch = g.meta.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("unknown");
    println!("Architecture: {}", arch);

    // 1. Verify AVX2+FMA quant dot parity against scalar dequant dot on real tensors from the GGUF
    let q8_row_size = quant::GgmlType::Q8_0.row_bytes(2304);
    let q8k_row_size = quant::GgmlType::Q8_K.row_bytes(2304);
    let mut act_f32 = vec![0.0f32; 2304];
    for i in 0..2304 {
        act_f32[i] = ((i as f32 * 0.137).sin()) * 0.8 + ((i as f32 * 0.041).cos()) * 0.3;
    }
    let mut act_q8_0 = vec![0u8; q8_row_size];
    let mut act_q8_k = vec![0u8; q8k_row_size];
    quant::quantize_row_q8_0(&act_f32, &mut act_q8_0);
    quant::quantize_row_q8_K(&act_f32, &mut act_q8_k);

    for tname in [
        "blk.0.ffn_gate_up_exps.weight", // IQ3_S
        "blk.0.ffn_down_exps.weight",    // Q5_0 or IQ4_NL
        "blk.6.ffn_down_exps.weight",    // IQ4_NL
        "blk.0.attn_q.weight",           // Q8_0
    ] {
        if let Some((ti, raw)) = g.tensor_bytes(tname) {
            let n_in = ti.dims[0];
            let need_k = matches!(ti.ty, quant::GgmlType::IQ3_S | quant::GgmlType::IQ2_S | quant::GgmlType::Q5_K | quant::GgmlType::Q6_K);
            let act = if need_k {
                let mut a = vec![0u8; quant::GgmlType::Q8_K.row_bytes(n_in)];
                quant::quantize_row_q8_K(&act_f32[..n_in], &mut a);
                a
            } else {
                let mut a = vec![0u8; quant::GgmlType::Q8_0.row_bytes(n_in)];
                quant::quantize_row_q8_0(&act_f32[..n_in], &mut a);
                a
            };
            let mut simd_out = [0.0f32; 8];
            quant::gemv_rows_cpu(ti.ty, n_in, 8, raw, &act, &mut simd_out);
            let mut max_diff = 0.0f32;
            let mut deq = vec![0.0f32; n_in];
            let rb = ti.ty.row_bytes(n_in);
            for r in 0..8 {
                let s = quant::dot_scalar(ti.ty, n_in, &raw[r * rb..(r + 1) * rb], &act);
                quant::dequant_row(ti.ty, &raw[r * rb..(r + 1) * rb], &mut deq);
                let mut fp_dot = 0.0f32;
                for k in 0..n_in {
                    fp_dot += deq[k] * act_f32[k];
                }
                max_diff = max_diff.max((s - simd_out[r]).abs());
                if r == 0 {
                    println!(
                        "Quant {} ({:?} n_in={} row0): scalar_q={:.6} simd_x4={:.6} fp_ref={:.6}",
                        tname, ti.ty, n_in, s, simd_out[0], fp_dot
                    );
                }
            }
            assert!(max_diff < 1e-4, "{} SIMD vs scalar mismatch {}", tname, max_diff);
            if matches!(ti.ty, quant::GgmlType::IQ3_S | quant::GgmlType::IQ4_NL | quant::GgmlType::Q5_0) {
                let ys = [act.as_ptr(); 5];
                let mut o5 = [0.0f32; 5];
                let mut o2 = [0.0f32; 2];
                quant::gemv_1row_cols_cpu(ti.ty, n_in, &raw[..rb], &ys, act.len(), &mut o5, true);
                quant::gemv_2rows_col1_cpu(ti.ty, n_in, &raw[..2 * rb], rb, &act, &mut o2, true);
                for m in 0..5 {
                    assert!((o5[m] - simd_out[0]).abs() < 1e-4, "{} 1row_cols[{}] mismatch", tname, m);
                }
                assert!((o2[0] - simd_out[0]).abs() < 1e-4 && (o2[1] - simd_out[1]).abs() < 1e-4, "{} 2row_c1 mismatch", tname);
            }
        }
    }

    // 2. Verify Inkling 2 Tokenizer bit-for-bit parity against Python oracle samples
    let tok_start = Instant::now();
    let tok = tok::Tokenizer::from_gguf(&g)?;
    println!(
        "Tokenizer loaded in {:.1} ms ({} tokens, {} merges)",
        tok_start.elapsed().as_secs_f64() * 1000.0,
        tok.tokens.len(),
        tok.ranks.len()
    );
    let oracle: [(&str, bool, &[i32]); 6] = [
        ("Hello, world!", false, &[32269, 11, 150770, 0]),
        ("   multiple   spaces\n\nand tabs\t\there  ", false, &[149859, 151389, 149859, 156465, 68014, 276, 152376, 82, 197, 197, 1653, 149859]),
        ("kwargs def foo_bar(x=1234567): return x**2 # camelCase HTMLParser UTF8_test", false, &[87550, 151560, 173339, 62, 1206, 7, 87, 28, 70904, 81554, 22, 8, 25, 150583, 149924, 145054, 17, 196994, 220, 39907, 4474, 198320, 81082, 199150, 23, 62, 965]),
        ("I'm sure he'S she'd they'RE we'VE you'LL it'T", false, &[40, 6, 76, 151456, 150026, 6, 50, 150295, 6, 67, 150051, 6, 145868, 149961, 6, 146051, 149941, 6, 145896, 149921, 6, 51]),
        ("Combining mark: cafe\u{0301} na\u{00ef}ve \u{4e2d}\u{6587}\u{6d4b}\u{8bd5} \u{1f680}\u{1f9e0} 1234567890", false, &[36592, 279, 152070, 25, 220, 34681, 69195, 149946, 5169, 290, 220, 114903, 116305, 220, 108185, 111773, 220, 70904, 81554, 91927, 15]),
        ("<|message_system|><|content_text|>Thinking effort level: 0.99<|end_message|><|message_user|><|content_text|>What is 17*23?<|end_message|><|message_model|>", true, &[200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 68436, 200010, 200000, 200004, 1775, 149884, 220, 68107, 9, 68169, 30, 200010, 200001]),
    ];
    for (idx, (txt, ps, exp)) in oracle.iter().enumerate() {
        let got = tok.encode(txt, *ps)?;
        if got.as_slice() != *exp {
            return Err(format!("Tokenizer mismatch #{}:\n  got: {:?}\n  exp: {:?}", idx, got, exp));
        }
        let rt = tok.decode(&got);
        if rt != *txt {
            return Err(format!("Tokenizer round-trip mismatch #{}: {:?} != {:?}", idx, rt, txt));
        }
    }
    println!("Tokenizer exact oracle match + lossless round-trip PASSED (6/6)");

    // 3. Verify DF2P + ZHAR loaders
    if let Some(p) = df2_path {
        let df2 = gguf::Df2Pack::open(p)?;
        println!("Loaded DF2P pack: {} tensors", df2.tensors.len());
    }
    if let Some(zp) = zha_path {
        let zr = gguf::ZhaRefsFile::load(zp, 8, 128)?;
        println!("Loaded ZHAR refs: C={} R={} slots={:?}", zr.chunk_size, zr.refs_per_head, zr.slots);
    }

    // 4. Verify CUDA driver + NVRTC + pinned memory + WorkerPool
    let cu_ctx = cu::CuContextState::new(0)?;
    let (h_ptr, d_ptr) = cu_ctx.alloc_pinned(4096)?;
    unsafe { (cu_ctx.api.cu_mem_free_host)(h_ptr); }
    let _ = d_ptr;
    let pool = quant::WorkerPool::new(11);
    let sum = AtomicU64::new(0);
    pool.run(|tid, nt| {
        sum.fetch_add((tid + 1) as u64 + nt as u64 * 0, AtomicOrd::Relaxed);
    });
    println!(
        "CUDA sm_{}{} ({} SMs, {} MiB VRAM, {} MiB free) + WorkerPool({}) sum={} PASSED",
        cu_ctx.sm_major,
        cu_ctx.sm_minor,
        cu_ctx.sm_count,
        cu_ctx.total_vram >> 20,
        cu_ctx.free_vram() >> 20,
        pool.n_threads(),
        sum.load(AtomicOrd::Relaxed)
    );
    Ok(())
}

// =====================================================================================================================
// SECTION 8: Inkling 2 Engine, Hybrid GPU+CPU MoE Doorbell/Swapper, ZHA & Multi-Format KV Cache Manager
// =====================================================================================================================
mod engine {
    use super::*;
    use crate::cu::{CuContextState, CuDevPtr, CudaApi};
    use crate::cuda_src::{CtrlKernelArgs, CudaKernels, ExpertBell, MixKernelArgs, MixedMatDesc};
    use crate::gguf::{GgufFile, ZhaRefsFile};
    use crate::quant::{self, GgmlType, WorkerPool};

    #[inline]
    pub fn cptr<T>(v: &mut T) -> *mut c_void {
        v as *mut T as *mut c_void
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum KvFmt {
        Fp16 = 0,
        Fp8 = 1,
        Q8_0 = 2,
        K8V4 = 3,
        Q4_0 = 4,
    }

    impl KvFmt {
        pub fn parse(s: &str) -> Result<Self, String> {
            match s.trim().to_ascii_lowercase().as_str() {
                "fp16" | "f16" => Ok(Self::Fp16),
                "fp8" | "f8" | "e4m3" => Ok(Self::Fp8),
                "q8" | "q8_0" => Ok(Self::Q8_0),
                "k8v4" => Ok(Self::K8V4),
                "q4" | "q4_0" => Ok(Self::Q4_0),
                _ => Err(format!("Unknown --kv format '{}' (expected fp16, fp8, q8_0, k8v4, or q4_0)", s)),
            }
        }
        pub fn name(self) -> &'static str {
            match self {
                Self::Fp16 => "fp16",
                Self::Fp8 => "fp8",
                Self::Q8_0 => "q8_0",
                Self::K8V4 => "k8v4",
                Self::Q4_0 => "q4_0",
            }
        }
        pub fn k_row_bytes(self, n_kv: usize, dim: usize) -> usize {
            match self {
                Self::Fp16 => n_kv * dim * 2,
                Self::Fp8 => n_kv * dim + n_kv * 4,
                Self::Q8_0 | Self::K8V4 => n_kv * dim + n_kv * (dim >> 5) * 2,
                Self::Q4_0 => n_kv * (dim >> 1) + n_kv * (dim >> 5) * 2,
            }
        }
        pub fn v_row_bytes(self, n_kv: usize, dim: usize) -> usize {
            match self {
                Self::Fp16 => n_kv * dim * 2,
                Self::Fp8 => n_kv * dim + n_kv * 4,
                Self::Q8_0 => n_kv * dim + n_kv * (dim >> 5) * 2,
                Self::K8V4 | Self::Q4_0 => n_kv * (dim >> 1) + n_kv * (dim >> 5) * 2,
            }
        }
    }

    #[derive(Clone, Debug)]
    pub struct RunOptions {
        pub kv_fmt: KvFmt,
        pub max_context: usize,
        pub attn_requant: Option<GgmlType>,
        pub loop_bf16: bool,
        pub vram_reserve_mib: usize,
        pub threads: usize,
        pub zha_pool: usize,
        pub zha_max_sel: usize,
        pub gpu_experts_limit: Option<usize>,
        pub expert_swaps: bool,
        pub session_reuse: bool,
        pub park_mib: usize,
        pub checkpoints: usize,
        pub ckpt_every: usize,
        pub msg_state_mode: usize, // 0: [bl[core_blk], bank] (default), 1: [bl[2], bank], 2: [bl[0], bank]
        pub draft_model: Option<PathBuf>,
        pub draft_conf: f32,
        pub max_draft: usize,
        pub profile: bool,
        pub tail_skip: usize,
        pub freeze_experts: bool,
        pub prefill_batch: usize,
        pub pinned_experts_mib: usize,
        pub parity_dump: bool,
        pub use_basin: bool,
        pub basin_resident: usize,
        pub basin_host_mib: usize,
        pub basin_index: i32, // -1=auto (quest<=256K, sphere>256K), 0=sphere, 1=quest
        pub basin_nvme: Option<PathBuf>,
    }

    impl Default for RunOptions {
        fn default() -> Self {
            Self {
                kv_fmt: KvFmt::Q8_0,
                max_context: 4096,
                attn_requant: None,
                loop_bf16: false,
                vram_reserve_mib: 96,
                threads: 11,
                zha_pool: 320,
                zha_max_sel: 64,
                gpu_experts_limit: None,
                expert_swaps: true,
                session_reuse: true,
                park_mib: 1024,
                checkpoints: 16,
                ckpt_every: 2048,
                msg_state_mode: 0,
                draft_model: None,
                draft_conf: 0.0,
                max_draft: 7,
                profile: false,
                tail_skip: 5,
                freeze_experts: false,
                prefill_batch: 512,
                pinned_experts_mib: 0,
                parity_dump: false,
                use_basin: false,
                basin_resident: 2048,
                basin_host_mib: 12288,
                basin_index: -1,
                basin_nvme: None,
            }
        }
    }

    pub struct BellProfile {
        pub active: AtomicBool,
        pub total_us: AtomicU64,
        pub gu_us: AtomicU64,
        pub quant_us: AtomicU64,
        pub dn_us: AtomicU64,
        pub rings: AtomicU64,
        pub jobs: AtomicU64,
        pub unique_experts: AtomicU64,
    }

    impl BellProfile {
        pub fn new() -> Self {
            Self {
                active: AtomicBool::new(false),
                total_us: AtomicU64::new(0),
                gu_us: AtomicU64::new(0),
                quant_us: AtomicU64::new(0),
                dn_us: AtomicU64::new(0),
                rings: AtomicU64::new(0),
                jobs: AtomicU64::new(0),
                unique_experts: AtomicU64::new(0),
            }
        }
        pub fn reset(&self, active: bool) {
            self.active.store(active, AtomicOrd::Release);
            self.total_us.store(0, AtomicOrd::Relaxed);
            self.gu_us.store(0, AtomicOrd::Relaxed);
            self.quant_us.store(0, AtomicOrd::Relaxed);
            self.dn_us.store(0, AtomicOrd::Relaxed);
            self.rings.store(0, AtomicOrd::Relaxed);
            self.jobs.store(0, AtomicOrd::Relaxed);
            self.unique_experts.store(0, AtomicOrd::Relaxed);
        }
    }

    pub struct TimingEvents {
        api: Arc<CudaApi>,
        pub evs: Vec<crate::cu::CuEvent>,
    }
    impl TimingEvents {
        pub fn new(cu: &CuContextState, count: usize) -> Result<Self, String> {
            let mut evs = Vec::with_capacity(count);
            for _ in 0..count {
                evs.push(cu.create_timing_event()?);
            }
            Ok(Self { api: Arc::clone(&cu.api), evs })
        }
    }
    impl Drop for TimingEvents {
        fn drop(&mut self) {
            for &e in &self.evs {
                if !e.is_null() {
                    unsafe { let _ = (self.api.cu_event_destroy)(e); }
                }
            }
        }
    }
    // Event handles are only recorded/read under the engine lock; the driver API is thread-safe.
    unsafe impl Send for TimingEvents {}
    unsafe impl Sync for TimingEvents {}

    #[derive(Default, Clone, Debug)]
    pub struct ProfileStats {
        pub decode_tokens: usize,
        pub eval_calls: usize,
        pub eval_wall_ms: f64,
        pub attn_proj_ms: f64,
        pub attn_kern_ms: f64,
        pub moe_gpu_ms: f64,
        pub bell_wait_ms: f64,
        pub post_conv_ms: f64,
        pub logits_ms: f64,
        pub draft_ms: f64,
        pub df2_feed_ms: f64,
        pub rewind_ms: f64,
        pub swap_ms: f64,
        pub sample_ms: f64,
        pub decode_wall_ms: f64,
        pub pf_tokens: usize,
        pub pf_chunks: usize,
        pub pf_wall_ms: f64,
        pub pf_route_pack_ms: f64,
        pub pf_res_moe_ms: f64,
        pub pf_miss_copy_ms: f64,
        pub pf_miss_dma_cmp_ms: f64,
        pub pf_df2_feed_ms: f64,
        pub pf_swap_ms: f64,
    }

    pub struct GpuAlloc {
        pub api: Arc<CudaApi>,
        pub ptr: CuDevPtr,
        pub bytes: usize,
    }

    impl GpuAlloc {
        pub fn new(cu: &CuContextState, bytes: usize) -> Result<Self, String> {
            let sz = bytes.max(16);
            let ptr = cu.alloc(sz)?;
            Ok(Self { api: Arc::clone(&cu.api), ptr, bytes: sz })
        }
        pub fn zero(cu: &CuContextState, bytes: usize) -> Result<Self, String> {
            let sz = bytes.max(16);
            let ptr = cu.alloc_zero(sz)?;
            Ok(Self { api: Arc::clone(&cu.api), ptr, bytes: sz })
        }
        pub fn from_bytes(cu: &CuContextState, b: &[u8]) -> Result<Self, String> {
            let g = Self::new(cu, b.len())?;
            cu.htod(g.ptr, b)?;
            Ok(g)
        }
    }

    impl Drop for GpuAlloc {
        fn drop(&mut self) {
            if self.ptr != 0 {
                unsafe {
                    let _ = (self.api.cu_mem_free)(self.ptr);
                }
                self.ptr = 0;
            }
        }
    }

    pub struct PinnedAlloc {
        pub api: Arc<CudaApi>,
        pub host: *mut c_void,
        pub dev: CuDevPtr,
        pub bytes: usize,
    }
    unsafe impl Send for PinnedAlloc {}
    unsafe impl Sync for PinnedAlloc {}

    impl PinnedAlloc {
        pub fn new(cu: &CuContextState, bytes: usize) -> Result<Self, String> {
            let sz = bytes.max(64);
            let (host, dev) = cu.alloc_pinned(sz)?;
            Ok(Self { api: Arc::clone(&cu.api), host, dev, bytes: sz })
        }
        pub fn as_slice(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.host as *const u8, self.bytes) }
        }
        pub fn as_mut_slice(&mut self) -> &mut [u8] {
            unsafe { std::slice::from_raw_parts_mut(self.host as *mut u8, self.bytes) }
        }
    }

    impl Drop for PinnedAlloc {
        fn drop(&mut self) {
            if !self.host.is_null() {
                unsafe {
                    let _ = (self.api.cu_mem_free_host)(self.host);
                }
                self.host = ptr::null_mut();
                self.dev = 0;
            }
        }
    }

    pub struct DenseMat {
        pub gpu: GpuAlloc,
        pub ty: GgmlType,
        pub n_in: usize,
        pub n_out: usize,
    }

    impl DenseMat {
        pub fn load(
            cu: &CuContextState,
            g: &GgufFile,
            name: &str,
            requant_to: Option<GgmlType>,
            to_bf16: bool,
        ) -> Result<Self, String> {
            let (ti, raw) = g.tensor_bytes(name).ok_or_else(|| format!("Missing tensor {}", name))?;
            let n_in = ti.dims[0];
            let nel: usize = ti.dims.iter().product();
            let n_out = nel / n_in;

            if to_bf16 && ti.ty == GgmlType::F32 {
                let src = unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const f32, nel) };
                let mut bf = vec![0u16; nel];
                for i in 0..nel {
                    bf[i] = quant::f32_to_bf16(src[i]);
                }
                let bytes = unsafe { std::slice::from_raw_parts(bf.as_ptr() as *const u8, nel * 2) };
                return Ok(Self { gpu: GpuAlloc::from_bytes(cu, bytes)?, ty: GgmlType::BF16, n_in, n_out });
            }

            if let Some(target_ty) = requant_to {
                if ti.ty == GgmlType::Q8_0 && target_ty == GgmlType::Q5_0 && n_in % 32 == 0 {
                    let src_rb = ti.ty.row_bytes(n_in);
                    let dst_rb = target_ty.row_bytes(n_in);
                    let mut dst = vec![0u8; n_out * dst_rb];
                    let mut deq = vec![0.0f32; n_in];
                    for r in 0..n_out {
                        quant::dequant_row(ti.ty, &raw[r * src_rb..(r + 1) * src_rb], &mut deq);
                        quant::quantize_row_q5_0(&deq, &mut dst[r * dst_rb..(r + 1) * dst_rb]);
                    }
                    return Ok(Self { gpu: GpuAlloc::from_bytes(cu, &dst)?, ty: target_ty, n_in, n_out });
                }
            }

            Ok(Self { gpu: GpuAlloc::from_bytes(cu, raw)?, ty: ti.ty, n_in, n_out })
        }

        pub fn try_load(
            cu: &CuContextState,
            g: &GgufFile,
            name: &str,
            requant_to: Option<GgmlType>,
            to_bf16: bool,
        ) -> Result<Option<Self>, String> {
            if g.by_name.contains_key(name) {
                Ok(Some(Self::load(cu, g, name, requant_to, to_bf16)?))
            } else {
                Ok(None)
            }
        }

        pub fn load_transposed(
            cu: &CuContextState,
            g: &GgufFile,
            name: &str,
            to_bf16: bool,
        ) -> Result<Self, String> {
            let (ti, raw) = g.tensor_bytes(name).ok_or_else(|| format!("Missing tensor {}", name))?;
            let n_in = ti.dims[0];
            let nel: usize = ti.dims.iter().product();
            let n_out = nel / n_in;
            let mut src_f32 = vec![0.0f32; nel];
            let rb = ti.ty.row_bytes(n_in);
            for r in 0..n_out {
                quant::dequant_row(ti.ty, &raw[r * rb..(r + 1) * rb], &mut src_f32[r * n_in..(r + 1) * n_in]);
            }
            if to_bf16 {
                let mut bf = vec![0u16; nel];
                for r in 0..n_out {
                    for k in 0..n_in {
                        bf[k * n_out + r] = quant::f32_to_bf16(src_f32[r * n_in + k]);
                    }
                }
                let bytes = unsafe { std::slice::from_raw_parts(bf.as_ptr() as *const u8, nel * 2) };
                Ok(Self { gpu: GpuAlloc::from_bytes(cu, bytes)?, ty: GgmlType::BF16, n_in: n_out, n_out: n_in })
            } else {
                let mut t_f32 = vec![0.0f32; nel];
                for r in 0..n_out {
                    for k in 0..n_in {
                        t_f32[k * n_out + r] = src_f32[r * n_in + k];
                    }
                }
                let bytes = unsafe { std::slice::from_raw_parts(t_f32.as_ptr() as *const u8, nel * 4) };
                Ok(Self { gpu: GpuAlloc::from_bytes(cu, bytes)?, ty: GgmlType::F32, n_in: n_out, n_out: n_in })
            }
        }
    }

    #[derive(Clone, Debug)]
    pub struct ModelSpec {
        pub n_layer: usize,
        pub n_embd: usize,
        pub n_ff: usize,
        pub n_head: usize,
        pub n_kv: usize,
        pub head_dim: usize,
        pub n_rel: usize,
        pub rel_extent: usize,
        pub swa: usize,
        pub taps: usize,
        pub n_expert: usize,
        pub n_used: usize,
        pub n_vocab: usize,
        pub n_unpadded: usize,
        pub blk_size: usize,
        pub loop_start: usize,
        pub loop_end: usize,
        pub loop_count: usize,
        pub gate_rank: usize,
        pub qk_clip: f32,
        pub rel_clip: f32,
        pub log_scale_alpha: f32,
        pub log_scale_floor: f32,
        pub eps: f32,
        pub w_scale: f32,
        pub situ_beta: f32,
        pub situ_lb: f32,
        pub softcap: f32,
        pub sw_pattern: Vec<bool>,
        pub eos_id: i32,
    }

    impl ModelSpec {
        pub fn from_gguf(g: &GgufFile) -> Result<Self, String> {
            let pfx = g.meta.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("inkling2_loop");
            if !pfx.starts_with("inkling2") {
                return Err(format!("Unsupported architecture '{}' (expected inkling2_loop)", pfx));
            }
            let gi = |k: &str, def: i64| -> usize {
                g.meta.get(&format!("{}.{}", pfx, k)).and_then(|v| v.as_i64()).unwrap_or(def) as usize
            };
            let gi_arr0 = |k: &str, def: i64| -> usize {
                match g.meta.get(&format!("{}.{}", pfx, k)) {
                    Some(v) => {
                        if let Some(a) = v.as_arr() {
                            a.first().and_then(|x| x.as_i64()).unwrap_or(def) as usize
                        } else {
                            v.as_i64().unwrap_or(def) as usize
                        }
                    }
                    None => def as usize,
                }
            };
            let gf = |k: &str, def: f64| -> f32 {
                g.meta.get(&format!("{}.{}", pfx, k)).and_then(|v| v.as_f64()).unwrap_or(def) as f32
            };
            let n_layer = gi("block_count", 24);
            let mut sw_pattern = vec![true; n_layer];
            if let Some(arr) = g.meta.get(&format!("{}.attention.sliding_window_pattern", pfx)).and_then(|v| v.as_arr()) {
                for (i, mv) in arr.iter().enumerate().take(n_layer) {
                    sw_pattern[i] = mv.as_i64().unwrap_or(1) != 0;
                }
            }
            let eos_id = g.meta.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_i64()).unwrap_or(200006) as i32;
            Ok(Self {
                n_layer,
                n_embd: gi("embedding_length", 2304),
                n_ff: gi("expert_feed_forward_length", gi("feed_forward_length", 1152) as i64),
                n_head: gi_arr0("attention.head_count", 24),
                n_kv: gi_arr0("attention.head_count_kv", 8),
                head_dim: gi("attention.key_length", 128),
                n_rel: gi("attention.relative_length", 16),
                rel_extent: gi("attention.relative_extent", 1024),
                swa: gi("attention.sliding_window", 1024),
                taps: gi("shortconv.l_cache", 4),
                n_expert: gi("expert_count", 128),
                n_used: gi("expert_used_count", 8),
                n_vocab: gi("vocab_size", 201024),
                n_unpadded: gi("vocab_size_unpadded", 200058),
                blk_size: gi("attn_res.block_size", 6),
                loop_start: gi("loop.start", 6),
                loop_end: gi("loop.end", 18),
                loop_count: gi("loop.count", 3),
                gate_rank: gi("loop.gate_rank", 64),
                qk_clip: gf("attention.qk_clip", 22.627417),
                rel_clip: gf("attention.relative_clip", 8.0),
                log_scale_alpha: gf("attention.log_scale_alpha", 0.1),
                log_scale_floor: gf("attention.log_scale_floor", 8192.0),
                eps: gf("attention.layer_norm_rms_epsilon", 1e-6),
                w_scale: gf("expert_weights_scale", 8.0),
                situ_beta: gf("activation.situ_beta", 4.0),
                situ_lb: gf("activation.situ_linear_beta", 25.0),
                softcap: gf("final_logit_softcapping", 30.0),
                sw_pattern,
                eos_id,
            })
        }

        pub fn visits(&self) -> Vec<(usize, usize)> {
            let mut v = Vec::new();
            for il in 0..self.loop_start {
                v.push((il, 0));
            }
            for pass in 0..self.loop_count {
                for il in self.loop_start..self.loop_end {
                    v.push((il, pass));
                }
            }
            for il in self.loop_end..self.n_layer {
                v.push((il, 0));
            }
            v
        }
    }

    pub struct LoopCtrlMats {
        pub down: DenseMat,
        pub gain: DenseMat,
        pub forget: DenseMat,
    }

    pub struct LayerWeights {
        pub is_full: bool,
        pub attn_res_query: Option<DenseMat>,
        pub ffn_res_query: DenseMat,
        pub attn_norm: Option<DenseMat>,
        pub attn_q_inp_norm: Option<DenseMat>,
        pub attn_k_inp_norm: Option<DenseMat>,
        pub attn_v_inp_norm: Option<DenseMat>,
        pub attn_k_conv_proj: Option<DenseMat>,
        pub attn_v_conv_proj: Option<DenseMat>,
        pub attn_q: DenseMat,
        pub attn_k: DenseMat,
        pub attn_v: DenseMat,
        pub attn_gate: DenseMat,
        pub attn_output: DenseMat,
        pub attn_rel: DenseMat,
        pub attn_rel_bias: DenseMat,
        pub attn_q_clip: DenseMat,
        pub attn_rel_clip: DenseMat,
        pub attn_sink_proj: DenseMat,
        pub attn_k_conv: DenseMat,
        pub attn_v_conv: DenseMat,
        pub attn_post_conv: DenseMat,
        pub ffn_post_conv: DenseMat,
        pub ffn_norm: DenseMat,
        pub ffn_gate_inp: DenseMat,
        pub exp_probs_b: DenseMat,
        pub loop_msg_query: Option<DenseMat>,
        pub loop_q: Option<LoopCtrlMats>,
        pub loop_k: Option<LoopCtrlMats>,
        pub loop_v: Option<LoopCtrlMats>,
        pub loop_ffn: Option<LoopCtrlMats>,
        // Host-mmap pointers + geometry for MoE experts of this layer
        pub gu_ty: GgmlType,
        pub dn_ty: GgmlType,
        pub gu_exp_bytes: usize,
        pub dn_exp_bytes: usize,
        pub gu_host_ptr: usize,
        pub dn_host_ptr: usize,
    }

    pub struct ZhaLayerCache {
        pub refs_slot_idx: usize,
        pub csz: usize,
        pub rcnt: usize,
        pub max_chunks: usize,
        pub pool_chunks: usize,
        pub max_sel: usize,
        pub recent_ring: usize,
        pub built_chunks: usize,
        pub d_refs: GpuAlloc,
        pub h_lkc: PinnedAlloc,
        pub h_lks: PinnedAlloc,
        pub h_lvc: PinnedAlloc,
        pub h_lvs: PinnedAlloc,
        pub d_khc: GpuAlloc,
        pub d_khs: GpuAlloc,
        pub d_vhc: GpuAlloc,
        pub d_vhs: GpuAlloc,
        pub d_bhat: GpuAlloc,
        pub d_pkc: GpuAlloc,
        pub d_pks: GpuAlloc,
        pub d_pvc: GpuAlloc,
        pub d_pvs: GpuAlloc,
        pub d_cmap: GpuAlloc,
        pub d_owner: GpuAlloc,
        pub d_hand: GpuAlloc,
        pub d_sel_ids: GpuAlloc,
        pub d_sel_cnt: GpuAlloc,
        pub d_recent_k: GpuAlloc,
        pub d_recent_v: GpuAlloc,
    }

    impl ZhaLayerCache {
        pub fn vram_bytes(&self) -> usize {
            self.d_refs.bytes
                + self.d_khc.bytes
                + self.d_khs.bytes
                + self.d_vhc.bytes
                + self.d_vhs.bytes
                + self.d_bhat.bytes
                + self.d_pkc.bytes
                + self.d_pks.bytes
                + self.d_pvc.bytes
                + self.d_pvs.bytes
                + self.d_cmap.bytes
                + self.d_owner.bytes
                + self.d_hand.bytes
                + self.d_sel_ids.bytes
                + self.d_sel_cnt.bytes
                + self.d_recent_k.bytes
                + self.d_recent_v.bytes
        }
        pub fn host_bytes(&self) -> usize {
            self.h_lkc.bytes + self.h_lks.bytes + self.h_lvc.bytes + self.h_lvs.bytes
        }
        pub fn reset(&mut self, cu: &CuContextState) -> Result<(), String> {
            let neg1 = vec![-1i32; self.d_cmap.bytes / 4];
            cu.htod(self.d_cmap.ptr, unsafe { std::slice::from_raw_parts(neg1.as_ptr() as *const u8, self.d_cmap.bytes) })?;
            let neg1_ow = vec![-1i32; self.d_owner.bytes / 4];
            cu.htod(self.d_owner.ptr, unsafe { std::slice::from_raw_parts(neg1_ow.as_ptr() as *const u8, self.d_owner.bytes) })?;
            cu.memset_zero_async(self.d_hand.ptr, self.d_hand.bytes, cu.st_main)?;
            cu.sync()?;
            self.built_chunks = 0;
            Ok(())
        }
        pub fn evict_from(&mut self, cu: &CuContextState, kernels: &CudaKernels, new_pos: usize, n_kv: usize) -> Result<(), String> {
            let new_chunks = new_pos / self.csz;
            if new_chunks >= self.built_chunks {
                return Ok(());
            }
            if new_chunks == 0 {
                return self.reset(cu);
            }
            let (mut pow, mut pcm, mut nkv_i, mut p_i, mut mc_i, mut fc_i) = (
                self.d_owner.ptr, self.d_cmap.ptr,
                n_kv as i32, self.pool_chunks as i32, self.max_chunks as i32, new_chunks as i32,
            );
            kernels.launch(
                cu,
                kernels.zha_cache_evict_from,
                (((self.pool_chunks + 255) / 256) as u32, n_kv as u32, 1),
                (256, 1, 1),
                0,
                cu.st_main,
                &mut [cptr(&mut pow), cptr(&mut pcm), cptr(&mut nkv_i), cptr(&mut p_i), cptr(&mut mc_i), cptr(&mut fc_i)],
            )?;
            self.built_chunks = new_chunks;
            Ok(())
        }
    }

    pub struct BasinLayerCache {
        pub blk_size: usize,
        pub max_blocks: usize,
        pub w_blocks: usize,
        pub top_k: usize,
        pub index_mode: i32, // 0 = SphereIndex (72B/blk), 1 = Quest Shrunk-Box INT8 (260B/blk)
        pub slab_fmt: i32,   // 4 = Q4_0 (72B/vec), 3 = K8V4, 2 = Q8_0 (136B/vec)
        pub ring_fmt: i32,
        pub recent_ring: usize,
        pub host_cap_toks: usize,
        pub built_blocks: usize,
        pub h_kc: PinnedAlloc,
        pub h_ks: PinnedAlloc,
        pub h_vc: PinnedAlloc,
        pub h_vs: PinnedAlloc,
        pub nvme: Option<win::NvmeStore>,
        pub d_idx: GpuAlloc,
        pub d_slab_k: GpuAlloc,
        pub d_slab_v: GpuAlloc,
        pub d_cmap: GpuAlloc,
        pub d_owner: GpuAlloc,
        pub d_hand: GpuAlloc,
        pub d_sel_ids: GpuAlloc,
        pub d_sel_cnt: GpuAlloc,
        pub d_recent_k: GpuAlloc,
        pub d_recent_v: GpuAlloc,
    }

    impl BasinLayerCache {
        pub fn vram_bytes(&self) -> usize {
            self.d_idx.bytes + self.d_slab_k.bytes + self.d_slab_v.bytes
                + self.d_cmap.bytes + self.d_owner.bytes + self.d_hand.bytes
                + self.d_sel_ids.bytes + self.d_sel_cnt.bytes
                + self.d_recent_k.bytes + self.d_recent_v.bytes
        }
        pub fn host_bytes(&self) -> usize {
            self.h_kc.bytes + self.h_ks.bytes + self.h_vc.bytes + self.h_vs.bytes
        }
        pub fn reset(&mut self, cu: &CuContextState) -> Result<(), String> {
            let neg1 = vec![-1i32; self.d_cmap.bytes / 4];
            cu.htod(self.d_cmap.ptr, unsafe { std::slice::from_raw_parts(neg1.as_ptr() as *const u8, self.d_cmap.bytes) })?;
            let neg1_ow = vec![-1i32; self.d_owner.bytes / 4];
            cu.htod(self.d_owner.ptr, unsafe { std::slice::from_raw_parts(neg1_ow.as_ptr() as *const u8, self.d_owner.bytes) })?;
            cu.memset_zero_async(self.d_hand.ptr, self.d_hand.bytes, cu.st_main)?;
            cu.sync()?;
            self.built_blocks = 0;
            Ok(())
        }
        pub fn evict_from(&mut self, cu: &CuContextState, kernels: &CudaKernels, new_pos: usize, n_kv: usize) -> Result<(), String> {
            let new_blks = new_pos / self.blk_size;
            if new_blks >= self.built_blocks {
                return Ok(());
            }
            if new_blks == 0 {
                return self.reset(cu);
            }
            let (mut pow, mut pcm, mut nkv_i, mut w_i, mut mb_i, mut fb_i) = (
                self.d_owner.ptr, self.d_cmap.ptr,
                n_kv as i32, self.w_blocks as i32, self.max_blocks as i32, new_blks as i32,
            );
            kernels.launch(
                cu, kernels.zha_cache_evict_from, (((self.w_blocks + 255) / 256) as u32, n_kv as u32, 1),
                (256, 1, 1), 0, cu.st_main,
                &mut [cptr(&mut pow), cptr(&mut pcm), cptr(&mut nkv_i), cptr(&mut w_i), cptr(&mut mb_i), cptr(&mut fb_i)],
            )?;
            self.built_blocks = new_blks;
            Ok(())
        }
        pub fn spill_block_if_needed(&mut self, blk: usize, n_kv: usize) -> Result<(), String> {
            let host_cap_blks = self.host_cap_toks / self.blk_size;
            if blk < host_cap_blks { return Ok(()); }
            let Some(ref mut nvme) = self.nvme else { return Ok(()); };
            let slot_blk = blk % host_cap_blks;
            let t0 = slot_blk * self.blk_size;
            let n_vecs = self.blk_size * n_kv;
            let cb = n_vecs * 64;
            let sb = n_vecs * 4;
            let mut packed = Vec::with_capacity(2 * (cb + sb));
            packed.extend_from_slice(&self.h_kc.as_slice()[t0 * n_kv * 64..t0 * n_kv * 64 + cb]);
            packed.extend_from_slice(&self.h_ks.as_slice()[t0 * n_kv * 4..t0 * n_kv * 4 + sb]);
            packed.extend_from_slice(&self.h_vc.as_slice()[t0 * n_kv * 64..t0 * n_kv * 64 + cb]);
            packed.extend_from_slice(&self.h_vs.as_slice()[t0 * n_kv * 4..t0 * n_kv * 4 + sb]);
            nvme.write_block(blk - host_cap_blks, &packed)
        }
    }

    pub enum VisitKv {
        Swa {
            k: GpuAlloc,
            v: GpuAlloc,
            ring: usize,
            fmt: KvFmt,
            k_rb: usize,
            v_rb: usize,
        },
        FullDense {
            k: GpuAlloc,
            v: GpuAlloc,
            cap: usize,
            fmt: KvFmt,
            k_rb: usize,
            v_rb: usize,
        },
        Zha(ZhaLayerCache),
        Basin(BasinLayerCache),
    }

    impl VisitKv {
        pub fn vram_bytes(&self) -> usize {
            match self {
                Self::Swa { k, v, .. } | Self::FullDense { k, v, .. } => k.bytes + v.bytes,
                Self::Zha(z) => z.vram_bytes(),
                Self::Basin(b) => b.vram_bytes(),
            }
        }
        pub fn host_bytes(&self) -> usize {
            match self {
                Self::Zha(z) => z.host_bytes(),
                Self::Basin(b) => b.host_bytes(),
                _ => 0,
            }
        }
        pub fn recent_kv_ptr(&self) -> (CuDevPtr, CuDevPtr, usize, i32) {
            match self {
                Self::Swa { k, v, ring, fmt, .. } => (k.ptr, v.ptr, *ring, *fmt as i32),
                Self::FullDense { k, v, .. } => (k.ptr, v.ptr, 0, match self { Self::FullDense { fmt, .. } => *fmt as i32, _ => 2 }),
                Self::Zha(z) => (z.d_recent_k.ptr, z.d_recent_v.ptr, z.recent_ring, KvFmt::Q8_0 as i32),
                Self::Basin(b) => (b.d_recent_k.ptr, b.d_recent_v.ptr, b.recent_ring, b.ring_fmt),
            }
        }
    }

    #[derive(Clone)]
    pub struct ExpertSlotMeta {
        pub layer: i32,
        pub expert: i32,
        pub gu_off: usize,
        pub dn_off: usize,
    }

    pub struct HybridMoECache {
        pub slot_pools: Vec<GpuAlloc>,
        pub slot_addrs: Vec<u64>,
        pub slot_cap: Vec<usize>,
        pub slot_stride: usize,
        pub max_slots: usize,
        pub assigned_slots: usize,
        pub resident: Vec<Vec<i32>>,       // [24][128] -> slot idx or -1
        pub h_gu_slots: Vec<Vec<u64>>,     // [24][128] -> GPU ptr or 0
        pub h_dn_slots: Vec<Vec<u64>>,     // [24][128] -> GPU ptr or 0
        pub d_gu_slots: Vec<GpuAlloc>,     // [24] each 128 * u64
        pub d_dn_slots: Vec<GpuAlloc>,     // [24] each 128 * u64
        pub d_uses: Vec<GpuAlloc>,         // [24] each 128 * i32
        pub slot_meta: Vec<ExpertSlotMeta>,
        pub layer_gpu_count: Vec<usize>,
        pub swap_pin: PinnedAlloc,
        pub swap_pin2: PinnedAlloc,
        pub bell_pin: PinnedAlloc,
        pub hx_pin: PinnedAlloc,
        pub hy_pin: PinnedAlloc,
        pub d_seq: GpuAlloc,
        pub pool: Arc<WorkerPool>,
        pub prof: Arc<BellProfile>,
        pub stop_flag: Arc<AtomicBool>,
        pub bell_handle: Option<std::thread::JoinHandle<()>>,
        pub total_swaps: usize,
        // >0 only while prefill_prompt warms between chunks: the count lead a candidate must show
        // over the coldest slot. 0 keeps the decode rule (1 for a burst >= 64, else 2).
        pub warm_margin: i64,
    }

    impl HybridMoECache {
        pub fn new(
            cu: &CuContextState,
            spec: &ModelSpec,
            layers: &[LayerWeights],
            opts: &RunOptions,
        ) -> Result<Self, String> {
            let core_stride = (spec.loop_start..spec.loop_end)
                .map(|il| (layers[il].gu_exp_bytes + layers[il].dn_exp_bytes + 255) & !255)
                .max()
                .unwrap_or(3_774_208);
            let max_stride = layers
                .iter()
                .map(|l| (l.gu_exp_bytes + l.dn_exp_bytes + 255) & !255)
                .max()
                .unwrap_or(core_stride);
            let slot_stride = core_stride;

            let bell_pin = PinnedAlloc::new(cu, std::mem::size_of::<ExpertBell>())?;
            let hx_pin = PinnedAlloc::new(cu, 8 * spec.n_embd * 4)?;
            let hy_pin = PinnedAlloc::new(cu, 8 * spec.n_embd * 4)?;
            let d_seq = GpuAlloc::zero(cu, 8)?;

            let mut d_gu_slots = Vec::with_capacity(spec.n_layer);
            let mut d_dn_slots = Vec::with_capacity(spec.n_layer);
            let mut d_uses = Vec::with_capacity(spec.n_layer);
            for _ in 0..spec.n_layer {
                d_gu_slots.push(GpuAlloc::zero(cu, spec.n_expert * 8)?);
                d_dn_slots.push(GpuAlloc::zero(cu, spec.n_expert * 8)?);
                d_uses.push(GpuAlloc::zero(cu, spec.n_expert * 4)?);
            }

            let free = cu.free_vram();
            let reserve = opts.vram_reserve_mib.max(64) << 20;
            let avail_for_exps = free.saturating_sub(reserve);
            let total_model_exps = spec.n_layer * spec.n_expert;
            let layer_bytes: Vec<usize> = (0..spec.n_layer)
                .map(|il| layers[il].gu_exp_bytes + layers[il].dn_exp_bytes)
                .collect();
            let big_layers: Vec<usize> = (0..spec.n_layer)
                .filter(|&il| layer_bytes[il] > slot_stride)
                .collect();
            let max_cap_total = opts.gpu_experts_limit.unwrap_or(total_model_exps).min(total_model_exps);

            // ---- Issue #29: traffic-aware split; no fixed big-first 22/layer any more ----
            // Prefill streams EVERY non-resident expert of a visited layer once per visit (stage_visit builds
            // its windows from the resident mask alone and stage_dma copies all of them), so a resident expert
            // of layer il saves visits[il] * exp_stride(il) bytes per prefill chunk and costs one slot. Rank
            // slots by bytes saved per MiB of VRAM and spend the budget down that ranking.
            let mut layer_visits = vec![0usize; spec.n_layer];
            for &(il, _pass) in &spec.visits() {
                if il < spec.n_layer { layer_visits[il] += 1; }
            }
            let is_big = |il: usize| -> bool { layer_bytes[il] > slot_stride };
            let slot_cost = |il: usize| -> usize { if is_big(il) { max_stride } else { slot_stride } };
            // saved bytes per MiB of VRAM = visits * bytes / cost, compared exactly (u128 cross-multiply,
            // no float in the ranking). Ties break to the cheaper slot class, then to the layer index.
            let better = |a: usize, b: usize| -> std::cmp::Ordering {
                let lhs = (layer_visits[a] as u128) * (layer_bytes[a] as u128) * (slot_cost(b) as u128);
                let rhs = (layer_visits[b] as u128) * (layer_bytes[b] as u128) * (slot_cost(a) as u128);
                rhs.cmp(&lhs)
                    .then_with(|| slot_cost(a).cmp(&slot_cost(b)))
                    .then_with(|| a.cmp(&b))
            };
            let same_benefit = |a: usize, b: usize| -> bool {
                (layer_visits[a] as u128) * (layer_bytes[a] as u128) * (slot_cost(b) as u128)
                    == (layer_visits[b] as u128) * (layer_bytes[b] as u128) * (slot_cost(a) as u128)
            };
            let mut rank: Vec<usize> = (0..spec.n_layer).collect();
            rank.sort_by(|a, b| better(*a, *b));
            // The split's one knob: residents every layer keeps whatever its rank. n_used (8) is what one
            // token picks per visit, so no layer loses its GPU MoE path (has_gpu_exps stays true for all 24)
            // and no visit can miss more than n_used experts. 22 reproduces the pre-#29 shape exactly
            // (132 big + 827 tight, core 57.9/layer); 0 squeezes another ~5% of staging at the price of
            // layers with no resident expert at all, which is the decode path this worker cannot measure.
            let floor_per_layer = spec.n_used.min(spec.n_expert);
            let mut plan = vec![0usize; spec.n_layer];
            let mut planned = 0usize;
            let mut spent = 0usize;
            'floors: for _round in 0..floor_per_layer {
                for &il in &rank {
                    if planned >= max_cap_total { break 'floors; }
                    let c = slot_cost(il);
                    if spent + c > avail_for_exps { break 'floors; }
                    plan[il] += 1;
                    spent += c;
                    planned += 1;
                }
            }
            // Top-up by benefit class, best class first, spread EVENLY inside a class (one slot per layer
            // per pass, so a class ends at counts that differ by at most one). Equal-benefit slots are
            // interchangeable for staging, and an even spread keeps every layer's decode hit rate up; the
            // 3x-visited core class therefore takes the whole remainder before any 1x layer passes its floor.
            let mut gi = 0usize;
            while gi < rank.len() {
                let mut gj = gi + 1;
                while gj < rank.len() && same_benefit(rank[gi], rank[gj]) { gj += 1; }
                loop {
                    let mut placed = false;
                    for &il in &rank[gi..gj] {
                        if planned >= max_cap_total || plan[il] >= spec.n_expert { continue; }
                        let c = slot_cost(il);
                        if spent + c > avail_for_exps { continue; }
                        plan[il] += 1;
                        spent += c;
                        planned += 1;
                        placed = true;
                    }
                    if !placed { break; }
                }
                gi = gj;
            }
            let big_planned: usize = (0..spec.n_layer).filter(|&il| is_big(il)).map(|il| plan[il]).sum();
            let tight_planned = planned.saturating_sub(big_planned);
            let mut n_big = if !big_layers.is_empty() && max_stride > slot_stride {
                big_planned
            } else {
                0
            };
            let mut slot_pools: Vec<GpuAlloc> = Vec::new();
            let mut slot_addrs: Vec<u64> = Vec::new();
            let mut slot_cap: Vec<usize> = Vec::new();
            if n_big > 0 {
                while n_big >= 16 {
                    if let Ok(p) = GpuAlloc::new(cu, n_big * max_stride) {
                        for s in 0..n_big {
                            slot_addrs.push(p.ptr + (s * max_stride) as u64);
                            slot_cap.push(max_stride);
                        }
                        slot_pools.push(p);
                        break;
                    }
                    n_big = n_big.saturating_sub(16);
                }
            }
            let n_big_alloc = slot_addrs.len();
            let free_after_big = cu.free_vram();
            let rem_cap = tight_planned.min(max_cap_total.saturating_sub(n_big_alloc));
            let mut n_small = (free_after_big.saturating_sub(reserve) / slot_stride).min(rem_cap);
            while n_small >= 16 {
                match GpuAlloc::new(cu, n_small * slot_stride) {
                    Ok(p) => {
                        for s in 0..n_small {
                            slot_addrs.push(p.ptr + (s * slot_stride) as u64);
                            slot_cap.push(slot_stride);
                        }
                        slot_pools.push(p);
                        break;
                    }
                    Err(_) if n_small > 64 => n_small = n_small.saturating_sub(64),
                    Err(e) => if slot_addrs.is_empty() { return Err(e); } else { break; },
                }
            }
            // WDDM second-pass reclaim after first big alloc evicts idle desktop pages
            if opts.gpu_experts_limit.is_none() && slot_addrs.len() < total_model_exps {
                let free2 = cu.free_vram();
                if free2 > reserve + (128 << 20) {
                    let mut n_extra = ((free2 - reserve) / slot_stride).min(total_model_exps - slot_addrs.len());
                    while n_extra >= 16 {
                        if let Ok(p2) = GpuAlloc::new(cu, n_extra * slot_stride) {
                            for s in 0..n_extra {
                                slot_addrs.push(p2.ptr + (s * slot_stride) as u64);
                                slot_cap.push(slot_stride);
                            }
                            slot_pools.push(p2);
                            break;
                        }
                        n_extra = n_extra.saturating_sub(32);
                    }
                }
            }
            let n_slots = slot_addrs.len();
            eprintln!(
                "[strata8gb] MoE planner: avail={:.1} MiB (after={:.1} MiB), reserve={} MiB -> {} slots ({} big @{:.2} MiB + {} tight @{:.2} MiB)",
                free as f64 / (1u64 << 20) as f64,
                cu.free_vram() as f64 / (1u64 << 20) as f64,
                opts.vram_reserve_mib,
                n_slots,
                n_big_alloc,
                max_stride as f64 / (1u64 << 20) as f64,
                n_slots - n_big_alloc,
                slot_stride as f64 / (1u64 << 20) as f64
            );
            let mut resident = vec![vec![-1i32; spec.n_expert]; spec.n_layer];
            let mut h_gu_slots = vec![vec![0u64; spec.n_expert]; spec.n_layer];
            let mut h_dn_slots = vec![vec![0u64; spec.n_expert]; spec.n_layer];
            let mut slot_meta = vec![ExpertSlotMeta { layer: -1, expert: -1, gu_off: 0, dn_off: 0 }; n_slots];
            let mut layer_gpu_count = vec![0usize; spec.n_layer];
            let swap_pin = PinnedAlloc::new(cu, max_stride)?;
            let swap_pin2 = PinnedAlloc::new(cu, max_stride)?;
            let prof = Arc::new(BellProfile::new());

            let mut seed_slot = |si: usize, il: usize, e: usize| -> Result<(), String> {
                let lw = &layers[il];
                let p_gu = slot_addrs[si];
                let p_dn = p_gu + lw.gu_exp_bytes as u64;
                let gu_b = unsafe { std::slice::from_raw_parts((lw.gu_host_ptr as *const u8).add(e * lw.gu_exp_bytes), lw.gu_exp_bytes) };
                let dn_b = unsafe { std::slice::from_raw_parts((lw.dn_host_ptr as *const u8).add(e * lw.dn_exp_bytes), lw.dn_exp_bytes) };
                cu.htod_async(p_gu, gu_b, cu.st_main)?;
                cu.htod_async(p_dn, dn_b, cu.st_main)?;
                resident[il][e] = si as i32;
                h_gu_slots[il][e] = p_gu;
                h_dn_slots[il][e] = p_dn;
                slot_meta[si] = ExpertSlotMeta { layer: il as i32, expert: e as i32, gu_off: 0, dn_off: lw.gu_exp_bytes };
                layer_gpu_count[il] += 1;
                Ok(())
            };

            // 1) Seed in rank order: big-class layers into the big pool [0, n_big_alloc), each to its plan.
            let mut plan_seeded = vec![0usize; spec.n_layer];
            let mut cur_big = 0usize;
            for &il in &rank {
                if !is_big(il) { continue; }
                for e in 0..plan[il].min(spec.n_expert) {
                    if cur_big >= n_big_alloc { break; }
                    seed_slot(cur_big, il, e)?;
                    cur_big += 1;
                    plan_seeded[il] += 1;
                    if (cur_big & 15) == 0 { cu.sync()?; }
                }
            }
            // 2) Tight layers into the tight pool [n_big_alloc, n_slots), each to its plan, rank order.
            let mut cur_small = n_big_alloc;
            for &il in &rank {
                if is_big(il) { continue; }
                for e in 0..plan[il].min(spec.n_expert) {
                    if cur_small >= n_slots { break; }
                    seed_slot(cur_small, il, e)?;
                    cur_small += 1;
                    plan_seeded[il] += 1;
                    if (cur_small & 15) == 0 { cu.sync()?; }
                }
            }
            // 3) Spare tight slots (WDDM reclaim, rounding) go round-robin by rank, up to n_expert per layer.
            while cur_small < n_slots {
                let mut progress = false;
                for &il in &rank {
                    if cur_small >= n_slots { break; }
                    if is_big(il) { continue; }
                    let e = plan_seeded[il];
                    if e >= spec.n_expert { continue; }
                    seed_slot(cur_small, il, e)?;
                    cur_small += 1;
                    plan_seeded[il] += 1;
                    progress = true;
                    if (cur_small & 15) == 0 { cu.sync()?; }
                }
                if !progress { break; }
            }
            let cur_slot = cur_big + (cur_small - n_big_alloc);
            if big_planned > 0 && n_big_alloc == 0 {
                eprintln!(
                    "[strata8gb] MoE split: {} big-class slots planned but the big pool is not allocated (the pool builder needs >= 16 slots); those layers keep no resident expert",
                    big_planned
                );
            }
            // Expected staging of the seeded plan: every visit streams its non-resident experts once.
            {
                let (mut copies, mut bytes) = (0usize, 0u64);
                let (mut core_res, mut core_n) = (0usize, 0usize);
                let (mut out_res, mut out_n) = (0usize, 0usize);
                let (mut big_res, mut big_n) = (0usize, 0usize);
                for il in 0..spec.n_layer {
                    let miss = spec.n_expert.saturating_sub(plan_seeded[il]);
                    let stride = (layer_bytes[il] + 255) & !255;
                    copies += layer_visits[il] * miss;
                    bytes += (layer_visits[il] * miss) as u64 * stride as u64;
                    if il >= spec.loop_start && il < spec.loop_end {
                        core_res += plan_seeded[il];
                        core_n += 1;
                    } else if is_big(il) {
                        big_res += plan_seeded[il];
                        big_n += 1;
                    } else {
                        out_res += plan_seeded[il];
                        out_n += 1;
                    }
                }
                eprintln!(
                    "[strata8gb] MoE split (issue #29): rank = visits x bytes/MiB, floor={}/layer -> {}/{} slots seeded, core {:.1}/layer ({} layers x {} visits), outer {:.1}/layer, big {:.1}/layer | est staging {:.2} GiB + {} expert copies per {}-token prefill chunk",
                    floor_per_layer,
                    cur_slot,
                    n_slots,
                    core_res as f64 / core_n.max(1) as f64,
                    core_n,
                    spec.loop_count,
                    out_res as f64 / out_n.max(1) as f64,
                    big_res as f64 / big_n.max(1) as f64,
                    bytes as f64 / (1u64 << 30) as f64,
                    copies,
                    opts.prefill_batch.clamp(8, 2048)
                );
            }
            cu.sync()?;
            for il in 0..spec.n_layer {
                let gu_b = unsafe { std::slice::from_raw_parts(h_gu_slots[il].as_ptr() as *const u8, spec.n_expert * 8) };
                let dn_b = unsafe { std::slice::from_raw_parts(h_dn_slots[il].as_ptr() as *const u8, spec.n_expert * 8) };
                cu.htod_async(d_gu_slots[il].ptr, gu_b, cu.st_main)?;
                cu.htod_async(d_dn_slots[il].ptr, dn_b, cu.st_main)?;
            }
            cu.sync()?;

            // Start live host Bell thread using AVX2+FMA WorkerPool
            let stop_flag = Arc::new(AtomicBool::new(false));
            let stop_c = Arc::clone(&stop_flag);
            let prof_c = Arc::clone(&prof);
            let bell_addr = bell_pin.host as usize;
            let hx_addr = hx_pin.host as usize;
            let hy_addr = hy_pin.host as usize;
            let n_embd = spec.n_embd;
            let n_ff = spec.n_ff;
            let situ_beta = spec.situ_beta;
            let situ_lb = spec.situ_lb;
            let n_threads = opts.threads.max(1);
            let layer_descs: Vec<(usize, usize, GgmlType, usize, GgmlType)> = layers
                .iter()
                .map(|l| (l.gu_host_ptr, l.gu_exp_bytes, l.gu_ty, l.dn_host_ptr, l.dn_ty))
                .collect();
            let dn_sizes: Vec<usize> = layers.iter().map(|l| l.dn_exp_bytes).collect();

            let pool_arc = Arc::new(WorkerPool::new(n_threads));
            let pool = Arc::clone(&pool_arc);
            let bell_handle = Some(std::thread::spawn(move || {
                let _ = quant::f16_lut_ptr();
                let _ = quant::iq3_luts();
                #[cfg(target_arch = "x86_64")]
                let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
                #[cfg(not(target_arch = "x86_64"))]
                let use_avx2 = false;
                let bell = unsafe { &mut *(bell_addr as *mut ExpertBell) };
                let hx = unsafe { std::slice::from_raw_parts(hx_addr as *const f32, 8 * n_embd) };
                let hy = unsafe { std::slice::from_raw_parts_mut(hy_addr as *mut f32, 8 * n_embd) };
                let mut xq_buf = vec![0u8; 8 * GgmlType::Q8_K.row_bytes(n_embd).max(n_embd * 4)];
                let qrb_dn_max = (((n_ff + 255) / 256) * 292).max(GgmlType::Q8_0.row_bytes(n_ff)).max(n_ff * 4);
                let mut aq_all = vec![0u8; 64 * qrb_dn_max];
                let mut h_all = vec![0.0f32; 64 * n_ff];
                let mut last = 0u32;
                let mut idle_spins = 0u32;

                while !stop_c.load(AtomicOrd::Acquire) {
                    let r = unsafe { ptr::read_volatile(&bell.ring) };
                    if r == last {
                        idle_spins += 1;
                        if idle_spins < 250_000 {
                            std::hint::spin_loop();
                        } else {
                            std::thread::yield_now();
                        }
                        continue;
                    }
                    idle_spins = 0;
                    last = r;
                    std::sync::atomic::fence(AtomicOrd::Acquire);

                    let do_p = prof_c.active.load(AtomicOrd::Relaxed);
                    let t_all = if do_p { Some(Instant::now()) } else { None };

                    let il = bell.layer as usize;
                    let nj = (bell.n as usize).min(64);
                    let nr = bell.rows as usize;
                    if il >= layer_descs.len() || nr == 0 || nr > 8 || nj == 0 {
                        std::sync::atomic::fence(AtomicOrd::Release);
                        unsafe { ptr::write_volatile(&mut bell.ack, r) };
                        continue;
                    }
                    let (gu_base, gu_bytes, gu_ty, dn_base, dn_ty) = layer_descs[il];
                    let dn_bytes = dn_sizes[il];
                    let qrb_in = gu_ty.q8_act_type().row_bytes(n_embd);
                    let qrb_dn = dn_ty.q8_act_type().row_bytes(n_ff);
                    let dn_is_q8_0 = dn_ty.q8_act_type() == GgmlType::Q8_0 && (n_ff % 32 == 0);

                    let t_q0 = if do_p { Some(Instant::now()) } else { None };
                    for rr in 0..nr {
                        quant::quantize_for_type(gu_ty, &hx[rr * n_embd..(rr + 1) * n_embd], &mut xq_buf[rr * qrb_in..(rr + 1) * qrb_in]);
                    }
                    hy[..nr * n_embd].fill(0.0);
                    let q_in_us = t_q0.map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);

                    let eids = &bell.e[..nj];
                    let wgts = &bell.w[..nj];
                    let rows_arr = &bell.row[..nj];

                    // Group duplicate expert picks across rows so each 4-row weight strip streams once from DDR5 into L1D
                    let mut uniq_e = [0usize; 64];
                    let mut grp_len = [0usize; 64];
                    let mut grp_jobs = [[0usize; 8]; 64];
                    let mut n_uniq = 0usize;
                    for j in 0..nj {
                        let eid = eids[j] as usize;
                        let mut found = None;
                        for u in 0..n_uniq {
                            if uniq_e[u] == eid {
                                found = Some(u);
                                break;
                            }
                        }
                        let u = match found {
                            Some(u) => u,
                            None => {
                                let u = n_uniq;
                                uniq_e[u] = eid;
                                n_uniq += 1;
                                u
                            }
                        };
                        let gl = grp_len[u];
                        if gl < 8 {
                            grp_jobs[u][gl] = j;
                            grp_len[u] = gl + 1;
                        }
                    }

                    let h_all_addr = h_all.as_mut_ptr() as usize;
                    let aq_all_addr = aq_all.as_mut_ptr() as usize;
                    let hy_addr_mut = hy.as_mut_ptr() as usize;
                    let xq_ref = &xq_buf[..nr * qrb_in];
                    let rb_gu_row = gu_ty.row_bytes(n_embd);

                    // Barrier 1: Dynamic atomic work-stealing over 32-row tiles (eliminates 36/11 & SMT stragglers)
                    let t_gu = if do_p { Some(Instant::now()) } else { None };
                    let tiles_gu = n_ff / 32;
                    let total_gu_tasks = n_uniq * tiles_gu;
                    let next_gu = AtomicUsize::new(0);
                    pool.run(|_tid, _nt| {
                        let ha = unsafe { std::slice::from_raw_parts_mut(h_all_addr as *mut f32, nj * n_ff) };
                        let aqa = unsafe { std::slice::from_raw_parts_mut(aq_all_addr as *mut u8, nj * qrb_dn) };
                        let mut g2 = [0.0f32; 2];
                        let mut u2 = [0.0f32; 2];
                        let mut g_col = [0.0f32; 8];
                        let mut u_col = [0.0f32; 8];
                        let mut ys = [ptr::null::<u8>(); 8];
                        loop {
                            let task = next_gu.fetch_add(1, AtomicOrd::Relaxed);
                            if task >= total_gu_tasks { break; }
                            let u = task / tiles_gu;
                            let t_blk = task % tiles_gu;
                            let r0 = t_blk * 32;
                            let r1 = r0 + 32;
                            let eid = uniq_e[u];
                            let gl = grp_len[u];
                            let gu_sl = unsafe { std::slice::from_raw_parts((gu_base as *const u8).add(eid * gu_bytes), gu_bytes) };
                            if gl == 1 {
                                let j = grp_jobs[u][0];
                                let row = rows_arr[j] as usize;
                                let xq_r = &xq_ref[row * qrb_in..(row + 1) * qrb_in];
                                let mut rr = r0;
                                while rr < r1 {
                                    let gw = &gu_sl[rr * rb_gu_row..(rr + 2) * rb_gu_row];
                                    let uw = &gu_sl[(n_ff + rr) * rb_gu_row..(n_ff + rr + 2) * rb_gu_row];
                                    quant::gemv_2rows_col1_cpu(gu_ty, n_embd, gw, rb_gu_row, xq_r, &mut g2, use_avx2);
                                    quant::gemv_2rows_col1_cpu(gu_ty, n_embd, uw, rb_gu_row, xq_r, &mut u2, use_avx2);
                                    ha[j * n_ff + rr] = quant::situ(g2[0], u2[0], situ_beta, situ_lb);
                                    ha[j * n_ff + rr + 1] = quant::situ(g2[1], u2[1], situ_beta, situ_lb);
                                    rr += 2;
                                }
                            } else {
                                for m in 0..gl {
                                    ys[m] = xq_ref[rows_arr[grp_jobs[u][m]] as usize * qrb_in..].as_ptr();
                                }
                                for rr in r0..r1 {
                                    let gw = &gu_sl[rr * rb_gu_row..(rr + 1) * rb_gu_row];
                                    let uw = &gu_sl[(n_ff + rr) * rb_gu_row..(n_ff + rr + 1) * rb_gu_row];
                                    quant::gemv_1row_cols_cpu(gu_ty, n_embd, gw, &ys[..gl], qrb_in, &mut g_col[..gl], use_avx2);
                                    quant::gemv_1row_cols_cpu(gu_ty, n_embd, uw, &ys[..gl], qrb_in, &mut u_col[..gl], use_avx2);
                                    for m in 0..gl {
                                        ha[grp_jobs[u][m] * n_ff + rr] = quant::situ(g_col[m], u_col[m], situ_beta, situ_lb);
                                    }
                                }
                            }
                            if dn_is_q8_0 {
                                let q0 = t_blk * 34;
                                for m in 0..gl {
                                    let j = grp_jobs[u][m];
                                    quant::quantize_row_q8_0(&ha[j * n_ff + r0..j * n_ff + r1], &mut aqa[j * qrb_dn + q0..j * qrb_dn + q0 + 34]);
                                }
                            }
                        }
                    });
                    let gu_us = t_gu.map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);

                    let t_q1 = if do_p { Some(Instant::now()) } else { None };
                    if !dn_is_q8_0 {
                        for j in 0..nj {
                            quant::quantize_for_type(dn_ty, &h_all[j * n_ff..(j + 1) * n_ff], &mut aq_all[j * qrb_dn..(j + 1) * qrb_dn]);
                        }
                    }
                    let q_dn_us = t_q1.map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);

                    // Barrier 2: Dynamic atomic work-stealing over 32-row (128B cache-line-aligned) output tiles
                    let t_dn = if do_p { Some(Instant::now()) } else { None };
                    let rb_dn_row = dn_ty.row_bytes(n_ff);
                    let tiles_dn = n_embd / 32;
                    let next_dn = AtomicUsize::new(0);
                    pool.run(|_tid, _nt| {
                        let aqa = unsafe { std::slice::from_raw_parts(aq_all_addr as *const u8, nj * qrb_dn) };
                        let hy_m = unsafe { std::slice::from_raw_parts_mut(hy_addr_mut as *mut f32, nr * n_embd) };
                        let mut d4 = [0.0f32; 4];
                        let mut d_col = [0.0f32; 8];
                        let mut ys = [ptr::null::<u8>(); 8];
                        loop {
                            let tile = next_dn.fetch_add(1, AtomicOrd::Relaxed);
                            if tile >= tiles_dn { break; }
                            let r0 = tile * 32;
                            let r1 = r0 + 32;
                            for u in 0..n_uniq {
                                let eid = uniq_e[u];
                                let gl = grp_len[u];
                                let dn_sl = unsafe { std::slice::from_raw_parts((dn_base as *const u8).add(eid * dn_bytes), dn_bytes) };
                                if gl == 1 {
                                    let j = grp_jobs[u][0];
                                    let wgt = wgts[j];
                                    let row = rows_arr[j] as usize;
                                    let aq_sl = &aqa[j * qrb_dn..(j + 1) * qrb_dn];
                                    let mut rr = r0;
                                    while rr < r1 {
                                        let dw = &dn_sl[rr * rb_dn_row..(rr + 4) * rb_dn_row];
                                        quant::gemv_4rows_cpu(dn_ty, n_ff, dw, rb_dn_row, aq_sl, &mut d4, use_avx2);
                                        let dst = &mut hy_m[row * n_embd + rr..row * n_embd + rr + 4];
                                        dst[0] += wgt * d4[0];
                                        dst[1] += wgt * d4[1];
                                        dst[2] += wgt * d4[2];
                                        dst[3] += wgt * d4[3];
                                        rr += 4;
                                    }
                                } else {
                                    for m in 0..gl { ys[m] = aqa[grp_jobs[u][m] * qrb_dn..].as_ptr(); }
                                    for rr in r0..r1 {
                                        let dw = &dn_sl[rr * rb_dn_row..(rr + 1) * rb_dn_row];
                                        quant::gemv_1row_cols_cpu(dn_ty, n_ff, dw, &ys[..gl], qrb_dn, &mut d_col[..gl], use_avx2);
                                        for m in 0..gl {
                                            let j = grp_jobs[u][m];
                                            hy_m[rows_arr[j] as usize * n_embd + rr] += wgts[j] * d_col[m];
                                        }
                                    }
                                }
                            }
                        }
                    });
                    let dn_us = t_dn.map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);

                    if let Some(ta) = t_all {
                        prof_c.total_us.fetch_add(ta.elapsed().as_micros() as u64, AtomicOrd::Relaxed);
                        prof_c.gu_us.fetch_add(gu_us, AtomicOrd::Relaxed);
                        prof_c.quant_us.fetch_add(q_in_us + q_dn_us, AtomicOrd::Relaxed);
                        prof_c.dn_us.fetch_add(dn_us, AtomicOrd::Relaxed);
                        prof_c.rings.fetch_add(1, AtomicOrd::Relaxed);
                        prof_c.jobs.fetch_add(nj as u64, AtomicOrd::Relaxed);
                        prof_c.unique_experts.fetch_add(n_uniq as u64, AtomicOrd::Relaxed);
                    }

                    std::sync::atomic::fence(AtomicOrd::Release);
                    unsafe { ptr::write_volatile(&mut bell.ack, r) };
                }
            }));

            Ok(Self {
                slot_pools,
                slot_addrs,
                slot_cap,
                slot_stride,
                max_slots: n_slots,
                assigned_slots: cur_slot,
                resident,
                h_gu_slots,
                h_dn_slots,
                d_gu_slots,
                d_dn_slots,
                d_uses,
                slot_meta,
                layer_gpu_count,
                swap_pin,
                swap_pin2,
                bell_pin,
                hx_pin,
                hy_pin,
                d_seq,
                pool: pool_arc,
                prof,
                stop_flag,
                bell_handle,
                total_swaps: 0,
                warm_margin: 0,
            })
        }

        fn place_expert(
            cu: &CuContextState,
            pool_base: CuDevPtr,
            slot_stride: usize,
            slot_idx: usize,
            il: usize,
            e: usize,
            lw: &LayerWeights,
            resident: &mut [Vec<i32>],
            h_gu: &mut [Vec<u64>],
            h_dn: &mut [Vec<u64>],
            meta: &mut Vec<ExpertSlotMeta>,
        ) -> Result<(), String> {
            let p_gu = pool_base + (slot_idx * slot_stride) as u64;
            let p_dn = p_gu + lw.gu_exp_bytes as u64;
            let gu_b = unsafe { std::slice::from_raw_parts((lw.gu_host_ptr as *const u8).add(e * lw.gu_exp_bytes), lw.gu_exp_bytes) };
            let dn_b = unsafe { std::slice::from_raw_parts((lw.dn_host_ptr as *const u8).add(e * lw.dn_exp_bytes), lw.dn_exp_bytes) };
            cu.htod_async(p_gu, gu_b, cu.st_main)?;
            cu.htod_async(p_dn, dn_b, cu.st_main)?;
            cu.sync()?;
            resident[il][e] = slot_idx as i32;
            h_gu[il][e] = p_gu;
            h_dn[il][e] = p_dn;
            meta.push(ExpertSlotMeta { layer: il as i32, expert: e as i32, gu_off: slot_idx * slot_stride, dn_off: slot_idx * slot_stride + lw.gu_exp_bytes });
            Ok(())
        }

        /// Grouped batched CPU MoE for 64-row prefill (handles up to 64*8=512 misses in one pass per layer).
        pub fn run_prefill_cpu_moe(
            &self,
            spec: &ModelSpec,
            lw: &LayerWeights,
            il: usize,
            rows: usize,
            ids: &[i32],
            wts: &[f32],
            hx: &[f32],
            skip_from: usize,
            hy_out: &mut [f32],
        ) -> bool {
            let n_embd = spec.n_embd;
            let n_ff = spec.n_ff;
            let n_used = spec.n_used;
            let mut grp_jobs: Vec<Vec<(usize, f32)>> = vec![Vec::new(); spec.n_expert];
            let mut active_eids: Vec<usize> = Vec::with_capacity(spec.n_expert);
            let mut total_jobs = 0usize;
            for r in 0..rows {
                for k in 0..n_used.min(skip_from) {
                    let e = ids[r * n_used + k];
                    if e >= 0 && (e as usize) < spec.n_expert && self.resident[il][e as usize] < 0 {
                        let eu = e as usize;
                        if grp_jobs[eu].is_empty() { active_eids.push(eu); }
                        grp_jobs[eu].push((r, wts[r * n_used + k]));
                        total_jobs += 1;
                    }
                }
            }
            if total_jobs == 0 {
                return false;
            }
            let _ = quant::f16_lut_ptr();
            let _ = quant::iq3_luts();
            #[cfg(target_arch = "x86_64")]
            let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
            #[cfg(not(target_arch = "x86_64"))]
            let use_avx2 = false;

            let qrb_in = lw.gu_ty.q8_act_type().row_bytes(n_embd);
            let qrb_dn = lw.dn_ty.q8_act_type().row_bytes(n_ff);
            let mut xq_buf = vec![0u8; rows * qrb_in];
            for r in 0..rows {
                quant::quantize_for_type(lw.gu_ty, &hx[r * n_embd..(r + 1) * n_embd], &mut xq_buf[r * qrb_in..(r + 1) * qrb_in]);
            }
            hy_out[..rows * n_embd].fill(0.0);

            // Flatten job table so each active expert owns a contiguous range [job_off[u]..job_off[u]+gl)
            let mut job_off = Vec::with_capacity(active_eids.len());
            let mut job_row = Vec::with_capacity(total_jobs);
            let mut job_wt = Vec::with_capacity(total_jobs);
            for &eu in &active_eids {
                job_off.push(job_row.len());
                for &(r, w) in &grp_jobs[eu] {
                    job_row.push(r);
                    job_wt.push(w);
                }
            }
            let mut h_all = vec![0.0f32; total_jobs * n_ff];
            let mut aq_all = vec![0u8; total_jobs * qrb_dn];
            let dn_is_q8_0 = lw.dn_ty.q8_act_type() == GgmlType::Q8_0 && (n_ff % 32 == 0);

            let gu_base = lw.gu_host_ptr;
            let gu_bytes = lw.gu_exp_bytes;
            let gu_ty = lw.gu_ty;
            let rb_gu = gu_ty.row_bytes(n_embd);
            let dn_base = lw.dn_host_ptr;
            let dn_bytes = lw.dn_exp_bytes;
            let dn_ty = lw.dn_ty;
            let rb_dn = dn_ty.row_bytes(n_ff);
            let beta = spec.situ_beta;
            let lb = spec.situ_lb;
            let h_addr = h_all.as_mut_ptr() as usize;
            let aq_addr = aq_all.as_mut_ptr() as usize;
            let hy_addr = hy_out.as_mut_ptr() as usize;

            let tiles_gu = n_ff / 32;
            let total_gu_tasks = active_eids.len() * tiles_gu;
            let next_gu = AtomicUsize::new(0);
            self.pool.run(|_, _| {
                let ha = unsafe { std::slice::from_raw_parts_mut(h_addr as *mut f32, total_jobs * n_ff) };
                let aqa = unsafe { std::slice::from_raw_parts_mut(aq_addr as *mut u8, total_jobs * qrb_dn) };
                let mut g_col = [0.0f32; 64];
                let mut u_col = [0.0f32; 64];
                let mut ys = [ptr::null::<u8>(); 64];
                loop {
                    let task = next_gu.fetch_add(1, AtomicOrd::Relaxed);
                    if task >= total_gu_tasks { break; }
                    let u = task / tiles_gu;
                    let t_blk = task % tiles_gu;
                    let r0 = t_blk * 32;
                    let r1 = r0 + 32;
                    let eid = active_eids[u];
                    let j0 = job_off[u];
                    let gl = grp_jobs[eid].len().min(64);
                    let gu_sl = unsafe { std::slice::from_raw_parts((gu_base as *const u8).add(eid * gu_bytes), gu_bytes) };
                    for m in 0..gl {
                        ys[m] = xq_buf[job_row[j0 + m] * qrb_in..].as_ptr();
                    }
                    for rr in r0..r1 {
                        let gw = &gu_sl[rr * rb_gu..(rr + 1) * rb_gu];
                        let uw = &gu_sl[(n_ff + rr) * rb_gu..(n_ff + rr + 1) * rb_gu];
                        quant::gemv_1row_cols_cpu(gu_ty, n_embd, gw, &ys[..gl], qrb_in, &mut g_col[..gl], use_avx2);
                        quant::gemv_1row_cols_cpu(gu_ty, n_embd, uw, &ys[..gl], qrb_in, &mut u_col[..gl], use_avx2);
                        for m in 0..gl {
                            ha[(j0 + m) * n_ff + rr] = quant::situ(g_col[m], u_col[m], beta, lb);
                        }
                    }
                    if dn_is_q8_0 {
                        let q0 = t_blk * 34;
                        for m in 0..gl {
                            let j = j0 + m;
                            quant::quantize_row_q8_0(&ha[j * n_ff + r0..j * n_ff + r1], &mut aqa[j * qrb_dn + q0..j * qrb_dn + q0 + 34]);
                        }
                    }
                }
            });
            if !dn_is_q8_0 {
                for j in 0..total_jobs {
                    quant::quantize_for_type(dn_ty, &h_all[j * n_ff..(j + 1) * n_ff], &mut aq_all[j * qrb_dn..(j + 1) * qrb_dn]);
                }
            }
            let tiles_dn = n_embd / 32;
            let next_dn = AtomicUsize::new(0);
            self.pool.run(|_, _| {
                let aqa = unsafe { std::slice::from_raw_parts(aq_addr as *const u8, total_jobs * qrb_dn) };
                let hy_m = unsafe { std::slice::from_raw_parts_mut(hy_addr as *mut f32, rows * n_embd) };
                let mut d_col = [0.0f32; 64];
                let mut ys = [ptr::null::<u8>(); 64];
                loop {
                    let tile = next_dn.fetch_add(1, AtomicOrd::Relaxed);
                    if tile >= tiles_dn { break; }
                    let r0 = tile * 32;
                    let r1 = r0 + 32;
                    for (u, &eid) in active_eids.iter().enumerate() {
                        let j0 = job_off[u];
                        let gl = grp_jobs[eid].len().min(64);
                        let dn_sl = unsafe { std::slice::from_raw_parts((dn_base as *const u8).add(eid * dn_bytes), dn_bytes) };
                        for m in 0..gl {
                            ys[m] = aqa[(j0 + m) * qrb_dn..].as_ptr();
                        }
                        for rr in r0..r1 {
                            let dw = &dn_sl[rr * rb_dn..(rr + 1) * rb_dn];
                            quant::gemv_1row_cols_cpu(dn_ty, n_ff, dw, &ys[..gl], qrb_dn, &mut d_col[..gl], use_avx2);
                            for m in 0..gl {
                                hy_m[job_row[j0 + m] * n_embd + rr] += job_wt[j0 + m] * d_col[m];
                            }
                        }
                    }
                }
            });
            true
        }

        /// Promotes the hottest uncached core/dense expert into the coldest GPU slot between decode steps.
        pub fn maybe_swap_hot(&mut self, cu: &CuContextState, spec: &ModelSpec, layers: &[LayerWeights], max_swaps: usize) -> Result<usize, String> {
            if self.assigned_slots == 0 || max_swaps == 0 {
                return Ok(0);
            }
            // Pull live expert usage histograms asynchronously -> sync
            let mut h_uses = vec![vec![0i32; spec.n_expert]; spec.n_layer];
            for il in 0..spec.n_layer {
                cu.dtoh_async(
                    unsafe { std::slice::from_raw_parts_mut(h_uses[il].as_mut_ptr() as *mut u8, spec.n_expert * 4) },
                    self.d_uses[il].ptr,
                    cu.st_swap,
                )?;
            }
            cu.sync_swap()?;

            let max_slot_cap = self.slot_cap.iter().copied().max().unwrap_or(0);
            let mut cands: Vec<(i64, usize, usize, usize)> = Vec::with_capacity(512);
            for il in 0..spec.n_layer {
                let need = layers[il].gu_exp_bytes + layers[il].dn_exp_bytes;
                if need > max_slot_cap { continue; }
                let mult = if il >= spec.loop_start && il < spec.loop_end { spec.loop_count as i64 } else { 1 };
                for e in 0..spec.n_expert {
                    if self.resident[il][e] < 0 {
                        let sc = h_uses[il][e] as i64 * mult;
                        if sc >= 2 { cands.push((sc, il, e, need)); }
                    }
                }
            }
            cands.sort_unstable_by(|a, b| b.0.cmp(&a.0));

            let (mut cold_big, mut cold_small): (Vec<(i64, usize)>, Vec<(i64, usize)>) = (Vec::new(), Vec::new());
            for (si, m) in self.slot_meta.iter().enumerate() {
                if m.layer >= 0 {
                    let (il, e) = (m.layer as usize, m.expert as usize);
                    let mult = if il >= spec.loop_start && il < spec.loop_end { spec.loop_count as i64 } else { 1 };
                    let sc = h_uses[il][e] as i64 * mult;
                    if self.slot_cap[si] > self.slot_stride { cold_big.push((sc, si)); } else { cold_small.push((sc, si)); }
                }
            }
            cold_big.sort_unstable_by_key(|x| x.0);
            cold_small.sort_unstable_by_key(|x| x.0);

            let (mut ib, mut is) = (0usize, 0usize);
            let mut plan: Vec<(usize, usize, usize)> = Vec::with_capacity(max_swaps);
            for (best_u, nil, ne, need) in cands {
                if plan.len() >= max_swaps { break; }
                let pick = if need > self.slot_stride {
                    cold_big.get(ib).map(|&(sc, si)| (sc, si, true))
                } else {
                    match (cold_small.get(is), cold_big.get(ib)) {
                        (Some(&(ss, si)), Some(&(sb, bi))) => if ss <= sb { Some((ss, si, false)) } else { Some((sb, bi, true)) },
                        (Some(&(ss, si)), None) => Some((ss, si, false)),
                        (None, Some(&(sb, bi))) => Some((sb, bi, true)),
                        (None, None) => None,
                    }
                };
                let Some((cold_u, cold_slot, from_big)) = pick else { continue; };
                // Prefill tightens the lead a candidate needs as its chunks left shrink
                // (chunks_done / chunks_remaining); decode leaves warm_margin at 0 and is unchanged.
                let margin = if self.warm_margin > 0 {
                    self.warm_margin
                } else if max_swaps >= 64 {
                    1
                } else {
                    2
                };
                if best_u < cold_u + margin {
                    if need <= self.slot_stride { break; }
                    continue;
                }
                if from_big { ib += 1; } else { is += 1; }
                plan.push((cold_slot, nil, ne));
            }

            let mut swaps = 0usize;
            let mut dirty = vec![false; spec.n_layer];
            let mut ev_buf = [ptr::null_mut(); 2];
            if !plan.is_empty() {
                unsafe {
                    cu.api.ck((cu.api.cu_event_create)(&mut ev_buf[0], crate::cu::CU_EVENT_DISABLE_TIMING), "ev_sw0")?;
                    cu.api.ck((cu.api.cu_event_create)(&mut ev_buf[1], crate::cu::CU_EVENT_DISABLE_TIMING), "ev_sw1")?;
                }
            }
            for (k, &(cold_slot, nil, ne)) in plan.iter().enumerate() {
                let bank = k & 1;
                if k >= 2 {
                    unsafe { cu.api.ck((cu.api.cu_event_sync)(ev_buf[bank]), "ev_sw_sync")?; }
                }
                let (oil, oe) = (self.slot_meta[cold_slot].layer as usize, self.slot_meta[cold_slot].expert as usize);
                let (p_gu, gu_len, dn_len) = (self.slot_addrs[cold_slot], layers[nil].gu_exp_bytes, layers[nil].dn_exp_bytes);
                let p_dn = p_gu + gu_len as u64;
                let gu_b = unsafe { std::slice::from_raw_parts((layers[nil].gu_host_ptr as *const u8).add(ne * gu_len), gu_len) };
                let dn_b = unsafe { std::slice::from_raw_parts((layers[nil].dn_host_ptr as *const u8).add(ne * dn_len), dn_len) };
                let pin = if bank == 0 { &mut self.swap_pin } else { &mut self.swap_pin2 };
                {
                    let st = pin.as_mut_slice();
                    st[..gu_len].copy_from_slice(gu_b);
                    st[gu_len..gu_len + dn_len].copy_from_slice(dn_b);
                }
                let st_ro = pin.as_slice();
                cu.htod_async(p_gu, &st_ro[..gu_len], cu.st_swap)?;
                cu.htod_async(p_dn, &st_ro[gu_len..gu_len + dn_len], cu.st_swap)?;
                unsafe { cu.api.ck((cu.api.cu_event_record)(ev_buf[bank], cu.st_swap), "ev_sw_rec")?; }

                self.resident[oil][oe] = -1; self.h_gu_slots[oil][oe] = 0; self.h_dn_slots[oil][oe] = 0;
                self.layer_gpu_count[oil] = self.layer_gpu_count[oil].saturating_sub(1);
                self.resident[nil][ne] = cold_slot as i32; self.h_gu_slots[nil][ne] = p_gu; self.h_dn_slots[nil][ne] = p_dn;
                self.layer_gpu_count[nil] += 1;
                self.slot_meta[cold_slot] = ExpertSlotMeta { layer: nil as i32, expert: ne as i32, gu_off: 0, dn_off: gu_len };
                dirty[oil] = true; dirty[nil] = true;
                swaps += 1; self.total_swaps += 1;
            }
            if !plan.is_empty() {
                cu.sync_swap()?;
                unsafe { let _ = (cu.api.cu_event_destroy)(ev_buf[0]); let _ = (cu.api.cu_event_destroy)(ev_buf[1]); }
            }
            if swaps > 0 {
                for il in 0..spec.n_layer {
                    if dirty[il] {
                        cu.htod_async(self.d_gu_slots[il].ptr, unsafe {
                            std::slice::from_raw_parts(self.h_gu_slots[il].as_ptr() as *const u8, spec.n_expert * 8)
                        }, cu.st_main)?;
                        cu.htod_async(self.d_dn_slots[il].ptr, unsafe {
                            std::slice::from_raw_parts(self.h_dn_slots[il].as_ptr() as *const u8, spec.n_expert * 8)
                        }, cu.st_main)?;
                    }
                }
                cu.sync()?;
            }
            Ok(swaps)
        }
    }

    impl Drop for HybridMoECache {
        fn drop(&mut self) {
            self.stop_flag.store(true, AtomicOrd::Release);
            unsafe {
                let bell = &mut *(self.bell_pin.host as *mut ExpertBell);
                ptr::write_volatile(&mut bell.abort_flag, 1);
            }
            std::sync::atomic::fence(AtomicOrd::SeqCst);
            if let Some(h) = self.bell_handle.take() {
                let _ = h.join();
            }
        }
    }

    // ---- Prefix / Session KV Cache Checkpoints + Parking ----
    #[derive(Clone)]
    pub struct Checkpoint {
        pub pos: usize,
        pub conv_states: Vec<u8>,
        pub swa_k: Vec<Vec<u8>>, // per SWA visit active rows [lo..pos)
        pub swa_v: Vec<Vec<u8>>,
        pub zha_rec_k: Vec<Vec<u8>>, // per ZHA visit recent tail [(pos/csz)*csz .. pos)
        pub zha_rec_v: Vec<Vec<u8>>,
        pub df2_kv: Option<Vec<u8>>,
        pub last_logits: Option<Vec<f32>>, // populated at prompt-end for zero-recompute exact-prefix hit
        pub last_argmax: Option<i32>,
    }

    #[derive(Clone)]
    pub struct ParkedSession {
        pub tokens: Vec<i32>,
        pub ckpts: Vec<Checkpoint>,
        pub full_k: Vec<Vec<u8>>, // 8 full visits, [0..tokens.len()]
        pub full_v: Vec<Vec<u8>>,
        pub last_used: u64,
        pub bytes: usize,
    }

    pub struct KvSessionStore {
        pub active_tokens: Vec<i32>,
        pub active_ckpts: Vec<Checkpoint>,
        pub parked: Vec<ParkedSession>,
        pub clock: u64,
        pub max_ckpts: usize,
        pub ckpt_every: usize,
        pub max_park_bytes: usize,
        pub prefix_hits: usize,
        pub prefix_tokens_saved: usize,
    }

    impl KvSessionStore {
        pub fn new(opts: &RunOptions) -> Self {
            Self {
                active_tokens: Vec::new(),
                active_ckpts: Vec::new(),
                parked: Vec::new(),
                clock: 0,
                max_ckpts: opts.checkpoints.max(1),
                ckpt_every: opts.ckpt_every,
                max_park_bytes: opts.park_mib << 20,
                prefix_hits: 0,
                prefix_tokens_saved: 0,
            }
        }

        pub fn common_prefix(a: &[i32], b: &[i32]) -> usize {
            a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
        }

        pub fn push_ckpt(&mut self, ck: Checkpoint) {
            if let Some(existing) = self.active_ckpts.iter_mut().find(|c| c.pos == ck.pos) {
                if ck.last_logits.is_some() || existing.last_logits.is_none() {
                    *existing = ck;
                }
                return;
            }
            self.active_ckpts.push(ck);
            self.active_ckpts.sort_by_key(|c| c.pos);
            while self.active_ckpts.len() > self.max_ckpts {
                // Keep index 0 (earliest shared prefix) and the latest checkpoint; drop tightest interior gap
                let mut drop_i = 1usize;
                let mut min_gap = usize::MAX;
                for i in 1..(self.active_ckpts.len() - 1) {
                    let gap = self.active_ckpts[i + 1].pos.saturating_sub(self.active_ckpts[i - 1].pos);
                    if gap < min_gap {
                        min_gap = gap;
                        drop_i = i;
                    }
                }
                self.active_ckpts.remove(drop_i);
            }
        }

        pub fn clear(&mut self) {
            self.active_tokens.clear();
            self.active_ckpts.clear();
            self.parked.clear();
        }
    }

    // ---- DFlash2 Speculative Block-Diffusion Drafter (DF2P v1 + SM80 INT8 MMA + Q4 Codebooks) ----
    pub struct Df2TiledMat {
        pub d_wq: GpuAlloc,
        pub d_wd: GpuAlloc,
        pub n_out: usize,
        pub n_in: usize,
    }

    pub struct Df2LayerWeights {
        pub in_ln: GpuAlloc,
        pub post_ln: GpuAlloc,
        pub attn_conv_kp: Df2TiledMat,
        pub attn_conv_base: GpuAlloc,
        pub mlp_conv_kp: Df2TiledMat,
        pub mlp_conv_base: GpuAlloc,
        pub q_proj: Df2TiledMat,
        pub k_proj: Df2TiledMat,
        pub v_proj: Df2TiledMat,
        pub o_proj: Df2TiledMat,
        pub q_norm: GpuAlloc,
        pub k_norm: GpuAlloc,
        pub gate_proj: Df2TiledMat,
        pub up_proj: Df2TiledMat,
        pub down_proj: Df2TiledMat,
    }

    pub struct Dflash2Drafter {
        pub n_embd: usize,
        pub n_layer: usize,
        pub n_head: usize,
        pub n_kv: usize,
        pub head_dim: usize,
        pub n_ff: usize,
        pub window: usize,
        pub ring_slots: usize,
        pub block: usize,
        pub ndraft: usize,
        pub conv_group: usize,
        pub dyn_stride: usize,
        pub rank: usize,
        pub top_k: usize,
        pub mask_token: i32,
        pub theta: f32,
        pub eps: f32,
        pub n_unpadded: usize,
        pub n_vocab: usize,

        pub fc: Df2TiledMat,
        pub hidden_norm: GpuAlloc,
        pub final_norm: GpuAlloc,
        pub hidden_proj: Df2TiledMat,
        pub layers: Vec<Df2LayerWeights>,
        pub pred_cb: PinnedAlloc,
        pub succ_cb: PinnedAlloc,
        pub h_xq_pin: PinnedAlloc,
        pub h_xd_pin: PinnedAlloc,

        pub kring: Vec<GpuAlloc>,
        pub vring: Vec<GpuAlloc>,
        pub slot_pos: Vec<i64>,
        pub log_q: Vec<u8>,
        pub log_d: Vec<f32>,
        pub log_pos_start: usize,

        pub d_xqc: GpuAlloc,
        pub d_xdc: GpuAlloc,
        pub d_xqp: GpuAlloc,
        pub d_xdp: GpuAlloc,
        pub d_hq8: GpuAlloc,
        pub d_fcy: GpuAlloc,
        pub d_kc: GpuAlloc,
        pub d_vc: GpuAlloc,
        pub d_blk_ids: GpuAlloc,
        pub d_emb_tmp: GpuAlloc,
        pub d_h: GpuAlloc,
        pub d_xn: GpuAlloc,
        pub d_dyn: GpuAlloc,
        pub d_q: GpuAlloc,
        pub d_qn: GpuAlloc,
        pub d_k: GpuAlloc,
        pub d_v: GpuAlloc,
        pub d_kblk: GpuAlloc,
        pub d_o: GpuAlloc,
        pub d_ao: GpuAlloc,
        pub d_gate: GpuAlloc,
        pub d_up: GpuAlloc,
        pub d_mlp: GpuAlloc,
        pub d_fn: GpuAlloc,
        pub d_hsel: GpuAlloc,
        pub d_cv: GpuAlloc,
        pub d_ci: GpuAlloc,
        pub d_topv: GpuAlloc,
        pub d_toptok: GpuAlloc,
        pub d_out_tok: GpuAlloc,
        pub d_out_prob: GpuAlloc,

        pub vram_bytes: usize,
        pub total_drafts: usize,
        pub total_accepted: usize,
        pub total_rounds: usize,
        pub total_draft_ms: f64,
    }

    impl Dflash2Drafter {
        fn load_tiled_q4(
            cu: &CuContextState,
            kernels: &CudaKernels,
            pack: &gguf::Df2Pack,
            name: &str,
            stage: &GpuAlloc,
            vram: &mut usize,
        ) -> Result<Df2TiledMat, String> {
            let (t, bytes) = pack.tensor_slice(name)?;
            if t.dtype != "q4_0" {
                return Err(format!("DF2 expected q4_0 for {}, got {}", name, t.dtype));
            }
            if t.cols % 32 != 0 || t.rows % 16 != 0 {
                return Err(format!("DF2 bad shape for {}: {}x{}", name, t.rows, t.cols));
            }
            cu.htod(stage.ptr, bytes)?;
            let nb = t.cols / 32;
            let out_pad = ((t.rows + 15) / 16) * 16;
            let d_wq = GpuAlloc::new(cu, out_pad * nb * 32)?;
            let d_wd = GpuAlloc::new(cu, out_pad * nb * 2)?;
            *vram += d_wq.bytes + d_wd.bytes;
            let (mut ps, mut pq, mut pd, mut no_i, mut ni_i) =
                (stage.ptr, d_wq.ptr, d_wd.ptr, t.rows as i32, t.cols as i32);
            kernels.launch(
                cu,
                kernels.df2_q4_tile,
                (((t.rows + 15) / 16) as u32, ((nb + 15) / 16) as u32, 1),
                (256, 1, 1),
                0,
                cu.st_main,
                &mut [cptr(&mut ps), cptr(&mut pq), cptr(&mut pd), cptr(&mut no_i), cptr(&mut ni_i)],
            )?;
            cu.sync()?;
            Ok(Df2TiledMat { d_wq, d_wd, n_out: t.rows, n_in: t.cols })
        }

        fn load_f32(cu: &CuContextState, pack: &gguf::Df2Pack, name: &str, vram: &mut usize) -> Result<GpuAlloc, String> {
            let (_t, bytes) = pack.tensor_slice(name)?;
            let g = GpuAlloc::from_bytes(cu, bytes)?;
            *vram += g.bytes;
            Ok(g)
        }

        pub fn load(
            cu: &Arc<CuContextState>,
            kernels: &CudaKernels,
            path: &Path,
            n_unpadded: usize,
            n_vocab: usize,
        ) -> Result<Self, String> {
            let pack = gguf::Df2Pack::open(path)?;
            let n_embd = pack.cfg_usize("hidden", 2304);
            let n_layer = pack.cfg_usize("layers", 5);
            let n_head = pack.cfg_usize("heads", 32);
            let n_kv = pack.cfg_usize("kv_heads", 8);
            let head_dim = pack.cfg_usize("head_dim", 128);
            let n_ff = pack.cfg_usize("inter", 6912);
            let window = pack.cfg_usize("window", 2048);
            let block = pack.cfg_usize("block", 8);
            let conv_group = pack.cfg_usize("conv_group", 16);
            let rank = pack.cfg_usize("rank", 256);
            let top_k = pack.cfg_usize("top_k", 16);
            let mask_token = pack.cfg_usize("mask_token", 200056) as i32;
            let theta = pack.cfg_f32("rope_theta", pack.cfg_f32("theta", 10000.0));
            let eps = pack.cfg_f32("eps", 1e-6);
            eprintln!("[strata8gb] DF2 cfg: window={} block={} theta={} eps={} mask={}", window, block, theta, eps, mask_token);
            if n_embd != 2304 || n_head != 32 || n_kv != 8 || head_dim != 128 || block != 8 || rank != 256 || top_k != 16 {
                return Err(format!(
                    "DF2 unsupported config H={} L={} NH={} NKV={} HD={} block={} rank={}",
                    n_embd, n_layer, n_head, n_kv, head_dim, block, rank
                ));
            }
            let ring_slots = window + 16;
            let ndraft = block - 1;
            let dyn_stride = 4 * (n_embd / conv_group);
            let mut vram = 0usize;

            let max_stage = pack
                .tensors
                .values()
                .filter(|t| !t.name.contains("codebook"))
                .map(|t| t.bytes)
                .max()
                .unwrap_or(1 << 20);
            let d_stage = GpuAlloc::new(cu, max_stage)?;

            let fc = Self::load_tiled_q4(cu, kernels, &pack, "fc.weight", &d_stage, &mut vram)?;
            let hidden_norm = Self::load_f32(cu, &pack, "hidden_norm.weight", &mut vram)?;
            let final_norm = Self::load_f32(cu, &pack, "norm.weight", &mut vram)?;
            let hidden_proj = Self::load_tiled_q4(cu, kernels, &pack, "candidate_selector.hidden_projection.weight", &d_stage, &mut vram)?;

            let mut layers = Vec::with_capacity(n_layer);
            for l in 0..n_layer {
                let p = |s: &str| format!("layers.{}.{}", l, s);
                layers.push(Df2LayerWeights {
                    in_ln: Self::load_f32(cu, &pack, &p("input_layernorm.weight"), &mut vram)?,
                    post_ln: Self::load_f32(cu, &pack, &p("post_attention_layernorm.weight"), &mut vram)?,
                    attn_conv_kp: Self::load_tiled_q4(cu, kernels, &pack, &p("attention_conv.kernel_projection.weight"), &d_stage, &mut vram)?,
                    attn_conv_base: Self::load_f32(cu, &pack, &p("attention_conv.base_kernel"), &mut vram)?,
                    mlp_conv_kp: Self::load_tiled_q4(cu, kernels, &pack, &p("mlp_conv.kernel_projection.weight"), &d_stage, &mut vram)?,
                    mlp_conv_base: Self::load_f32(cu, &pack, &p("mlp_conv.base_kernel"), &mut vram)?,
                    q_proj: Self::load_tiled_q4(cu, kernels, &pack, &p("self_attn.q_proj.weight"), &d_stage, &mut vram)?,
                    k_proj: Self::load_tiled_q4(cu, kernels, &pack, &p("self_attn.k_proj.weight"), &d_stage, &mut vram)?,
                    v_proj: Self::load_tiled_q4(cu, kernels, &pack, &p("self_attn.v_proj.weight"), &d_stage, &mut vram)?,
                    o_proj: Self::load_tiled_q4(cu, kernels, &pack, &p("self_attn.o_proj.weight"), &d_stage, &mut vram)?,
                    q_norm: Self::load_f32(cu, &pack, &p("self_attn.q_norm.weight"), &mut vram)?,
                    k_norm: Self::load_f32(cu, &pack, &p("self_attn.k_norm.weight"), &mut vram)?,
                    gate_proj: Self::load_tiled_q4(cu, kernels, &pack, &p("mlp.gate_proj.weight"), &d_stage, &mut vram)?,
                    up_proj: Self::load_tiled_q4(cu, kernels, &pack, &p("mlp.up_proj.weight"), &d_stage, &mut vram)?,
                    down_proj: Self::load_tiled_q4(cu, kernels, &pack, &p("mlp.down_proj.weight"), &d_stage, &mut vram)?,
                });
            }
            drop(d_stage);

            let (_, pred_bytes) = pack.tensor_slice("candidate_selector.predecessor_codebook")?;
            let (_, succ_bytes) = pack.tensor_slice("candidate_selector.successor_codebook")?;
            let mut pred_cb = PinnedAlloc::new(cu, pred_bytes.len())?;
            let mut succ_cb = PinnedAlloc::new(cu, succ_bytes.len())?;
            pred_cb.as_mut_slice().copy_from_slice(pred_bytes);
            succ_cb.as_mut_slice().copy_from_slice(succ_bytes);
            let h_xq_pin = PinnedAlloc::new(cu, (n_embd / 32) * 8 * 32)?;
            let h_xd_pin = PinnedAlloc::new(cu, (n_embd / 32) * 8 * 4)?;

            let ring_bytes = n_kv * ring_slots * head_dim * 2;
            let mut kring = Vec::with_capacity(n_layer);
            let mut vring = Vec::with_capacity(n_layer);
            for _ in 0..n_layer {
                let k = GpuAlloc::zero(cu, ring_bytes)?;
                let v = GpuAlloc::zero(cu, ring_bytes)?;
                vram += k.bytes + v.bytes;
                kring.push(k);
                vring.push(v);
            }

            let tap_cols = fc.n_in; // 4 * 2304 = 9216
            let max_q_blocks = tap_cols.max(n_ff).max(n_head * head_dim) / 32;
            let n_blocks_tk = (n_unpadded + 2047) / 2048;
            let alloc_sz = |bytes: usize, total: &mut usize| -> Result<GpuAlloc, String> {
                let g = GpuAlloc::zero(cu, bytes)?;
                *total += g.bytes;
                Ok(g)
            };

            let d_xqc = alloc_sz(max_q_blocks * 8 * 32, &mut vram)?;
            let d_xdc = alloc_sz(max_q_blocks * 8 * 4, &mut vram)?;
            let d_xqp = alloc_sz(max_q_blocks * 8 * 32, &mut vram)?;
            let d_xdp = alloc_sz(max_q_blocks * 8 * 4, &mut vram)?;
            let d_hq8 = alloc_sz(ndraft * (n_embd / 32) * 36, &mut vram)?;
            let d_fcy = alloc_sz(8 * n_embd * 4, &mut vram)?;
            let d_kc = alloc_sz(8 * n_kv * head_dim * 4, &mut vram)?;
            let d_vc = alloc_sz(8 * n_kv * head_dim * 4, &mut vram)?;
            let d_blk_ids = alloc_sz(8 * 4, &mut vram)?;
            let d_emb_tmp = alloc_sz(8 * n_embd * 4, &mut vram)?;
            let d_h = alloc_sz(8 * n_embd * 4, &mut vram)?;
            let d_xn = alloc_sz(8 * n_embd * 4, &mut vram)?;
            let d_dyn = alloc_sz(8 * dyn_stride * 4, &mut vram)?;
            let d_q = alloc_sz(8 * n_head * head_dim * 4, &mut vram)?;
            let d_qn = alloc_sz(8 * n_head * head_dim * 4, &mut vram)?;
            let d_k = alloc_sz(8 * n_kv * head_dim * 4, &mut vram)?;
            let d_v = alloc_sz(8 * n_kv * head_dim * 4, &mut vram)?;
            let d_kblk = alloc_sz(8 * n_kv * head_dim * 4, &mut vram)?;
            let d_o = alloc_sz(8 * n_embd * 4, &mut vram)?;
            let d_ao = alloc_sz(8 * n_head * head_dim * 4, &mut vram)?;
            let d_gate = alloc_sz(8 * n_ff * 4, &mut vram)?;
            let d_up = alloc_sz(8 * n_ff * 4, &mut vram)?;
            let d_mlp = alloc_sz(8 * n_embd * 4, &mut vram)?;
            let d_fn = alloc_sz(8 * n_embd * 4, &mut vram)?;
            let d_hsel = alloc_sz(ndraft * rank * 4, &mut vram)?;
            let d_cv = alloc_sz(ndraft * n_blocks_tk * top_k * 4, &mut vram)?;
            let d_ci = alloc_sz(ndraft * n_blocks_tk * top_k * 4, &mut vram)?;
            let d_topv = alloc_sz(ndraft * top_k * 4, &mut vram)?;
            let d_toptok = alloc_sz(ndraft * top_k * 4, &mut vram)?;
            let d_out_tok = alloc_sz(ndraft * 4, &mut vram)?;
            let d_out_prob = alloc_sz(ndraft * 4, &mut vram)?;

            Ok(Self {
                n_embd,
                n_layer,
                n_head,
                n_kv,
                head_dim,
                n_ff,
                window,
                ring_slots,
                block,
                ndraft,
                conv_group,
                dyn_stride,
                rank,
                top_k,
                mask_token,
                theta,
                eps,
                n_unpadded,
                n_vocab,
                fc,
                hidden_norm,
                final_norm,
                hidden_proj,
                layers,
                pred_cb,
                succ_cb,
                h_xq_pin,
                h_xd_pin,
                kring,
                vring,
                slot_pos: vec![-1i64; ring_slots],
                log_q: Vec::new(),
                log_d: Vec::new(),
                log_pos_start: 0,
                d_xqc,
                d_xdc,
                d_xqp,
                d_xdp,
                d_hq8,
                d_fcy,
                d_kc,
                d_vc,
                d_blk_ids,
                d_emb_tmp,
                d_h,
                d_xn,
                d_dyn,
                d_q,
                d_qn,
                d_k,
                d_v,
                d_kblk,
                d_o,
                d_ao,
                d_gate,
                d_up,
                d_mlp,
                d_fn,
                d_hsel,
                d_cv,
                d_ci,
                d_topv,
                d_toptok,
                d_out_tok,
                d_out_prob,
                vram_bytes: vram,
                total_drafts: 0,
                total_accepted: 0,
                total_rounds: 0,
                total_draft_ms: 0.0,
            })
        }

        fn gemm(
            cu: &CuContextState,
            kernels: &CudaKernels,
            w: &Df2TiledMat,
            xq: CuDevPtr,
            xd: CuDevPtr,
            y: CuDevPtr,
            ncols: usize,
        ) -> Result<(), String> {
            let (mut pwq, mut pwd, mut pxq, mut pxd, mut py, mut ni, mut no, mut nc) =
                (w.d_wq.ptr, w.d_wd.ptr, xq, xd, y, w.n_in as i32, w.n_out as i32, ncols as i32);
            kernels.launch(
                cu,
                kernels.df2_gemm_tc,
                (((w.n_out + 63) / 64) as u32, 1, 1),
                (128, 1, 1),
                0,
                cu.st_main,
                &mut [cptr(&mut pwq), cptr(&mut pwd), cptr(&mut pxq), cptr(&mut pxd), cptr(&mut py), cptr(&mut ni), cptr(&mut no), cptr(&mut nc)],
            )
        }

        fn record_kv(&mut self, cu: &CuContextState, kernels: &CudaKernels, pos0: usize, rows: usize) -> Result<(), String> {
            for l in 0..self.n_layer {
                Self::gemm(cu, kernels, &self.layers[l].k_proj, self.d_xqc.ptr, self.d_xdc.ptr, self.d_kc.ptr, rows)?;
                Self::gemm(cu, kernels, &self.layers[l].v_proj, self.d_xqc.ptr, self.d_xdc.ptr, self.d_vc.ptr, rows)?;
                let (mut pq, mut pk, mut pv, mut pgq, mut pgk, mut p0_i, mut th_f) =
                    (0u64, self.d_kc.ptr, self.d_vc.ptr, self.layers[l].q_norm.ptr, self.layers[l].k_norm.ptr, pos0 as i32, self.theta);
                let (mut pqo, mut pko, mut pkr, mut pvr, mut nq_i, mut nkv_i, mut rs_i, mut nr_i, mut ep_f, mut wr_i) =
                    (0u64, 0u64, self.kring[l].ptr, self.vring[l].ptr, self.n_head as i32, self.n_kv as i32, self.ring_slots as i32, rows as i32, self.eps, 1i32);
                kernels.launch(
                    cu,
                    kernels.df2_norm_rope_qk,
                    (rows as u32, self.n_kv as u32, 1),
                    (128, 1, 1),
                    0,
                    cu.st_main,
                    &mut [
                        cptr(&mut pq), cptr(&mut pk), cptr(&mut pv), cptr(&mut pgq), cptr(&mut pgk), cptr(&mut p0_i), cptr(&mut th_f),
                        cptr(&mut pqo), cptr(&mut pko), cptr(&mut pkr), cptr(&mut pvr),
                        cptr(&mut nq_i), cptr(&mut nkv_i), cptr(&mut rs_i), cptr(&mut nr_i), cptr(&mut ep_f), cptr(&mut wr_i),
                    ],
                )?;
            }
            for r in 0..rows {
                let p = pos0 + r;
                self.slot_pos[p % self.ring_slots] = p as i64;
            }
            Ok(())
        }

        pub fn reset(&mut self) {
            self.slot_pos.fill(-1);
            self.log_q.clear();
            self.log_d.clear();
            self.log_pos_start = 0;
        }

        pub fn truncate_log(&mut self, new_pos: usize) {
            if new_pos <= self.log_pos_start {
                self.log_q.clear();
                self.log_d.clear();
                self.log_pos_start = new_pos;
                return;
            }
            let keep = new_pos - self.log_pos_start;
            let nb = self.n_embd / 32;
            let cur_rows = self.log_d.len() / nb;
            if keep < cur_rows {
                self.log_q.truncate(keep * self.n_embd);
                self.log_d.truncate(keep * nb);
            }
        }

        pub fn pack_tail_log(&self, pos: usize) -> Option<Vec<u8>> {
            let lo = pos.saturating_sub(self.window);
            let hi = pos;
            if hi <= lo || lo < self.log_pos_start {
                return None;
            }
            let nb = self.n_embd / 32;
            let cur_end = self.log_pos_start + (self.log_d.len() / nb);
            if hi > cur_end {
                return None;
            }
            let cnt = hi - lo;
            let off_rows = lo - self.log_pos_start;
            let q_bytes = cnt * self.n_embd;
            let d_floats = cnt * nb;
            let mut out = Vec::with_capacity(8 + q_bytes + d_floats * 4);
            out.extend_from_slice(&(lo as u32).to_le_bytes());
            out.extend_from_slice(&(cnt as u32).to_le_bytes());
            out.extend_from_slice(&self.log_q[off_rows * self.n_embd..(off_rows + cnt) * self.n_embd]);
            let ds = &self.log_d[off_rows * nb..(off_rows + cnt) * nb];
            out.extend_from_slice(unsafe { std::slice::from_raw_parts(ds.as_ptr() as *const u8, ds.len() * 4) });
            Some(out)
        }

        pub fn restore_tail_log(&mut self, data: Option<&[u8]>, target_pos: usize) {
            self.slot_pos.fill(-1);
            let Some(b) = data else {
                self.truncate_log(target_pos);
                return;
            };
            if b.len() < 8 {
                self.truncate_log(target_pos);
                return;
            }
            let lo = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
            let cnt = u32::from_le_bytes([b[4], b[5], b[6], b[7]]) as usize;
            let nb = self.n_embd / 32;
            let q_bytes = cnt * self.n_embd;
            let d_bytes = cnt * nb * 4;
            if b.len() < 8 + q_bytes + d_bytes {
                return;
            }
            self.log_pos_start = lo;
            self.log_q.clear();
            self.log_q.extend_from_slice(&b[8..8 + q_bytes]);
            self.log_d.resize(cnt * nb, 0.0);
            unsafe {
                ptr::copy_nonoverlapping(b[8 + q_bytes..].as_ptr(), self.log_d.as_mut_ptr() as *mut u8, d_bytes);
            }
        }

        pub fn ensure_ring_window(&mut self, cu: &CuContextState, kernels: &CudaKernels, s_ctx: usize) -> Result<usize, String> {
            let lo = s_ctx.saturating_sub(self.window - 1);
            let nb = self.n_embd / 32;
            let log_end = self.log_pos_start + (self.log_d.len() / nb);
            let mut rebuilt_from = s_ctx;
            // Walk window [lo..s_ctx) in order and rebuild any missing/stale slots if logged.
            let mut p = lo;
            while p < s_ctx {
                if self.slot_pos[p % self.ring_slots] == p as i64 {
                    p += 1;
                    continue;
                }
                if p < self.log_pos_start || p >= log_end {
                    p += 1;
                    rebuilt_from = p;
                    continue;
                }
                let batch = (s_ctx - p).min(8).min(log_end - p);
                let mut hq = vec![0u8; nb * 8 * 32];
                let mut hd = vec![0.0f32; nb * 8];
                for r in 0..batch {
                    let row = (p + r) - self.log_pos_start;
                    let qs = &self.log_q[row * self.n_embd..(row + 1) * self.n_embd];
                    let ds = &self.log_d[row * nb..(row + 1) * nb];
                    for blk in 0..nb {
                        hq[(blk * 8 + r) * 32..(blk * 8 + r + 1) * 32].copy_from_slice(&qs[blk * 32..(blk + 1) * 32]);
                        hd[blk * 8 + r] = ds[blk];
                    }
                }
                cu.htod_async(self.d_xqc.ptr, &hq, cu.st_main)?;
                cu.htod_async(self.d_xdc.ptr, unsafe { std::slice::from_raw_parts(hd.as_ptr() as *const u8, hd.len() * 4) }, cu.st_main)?;
                self.record_kv(cu, kernels, p, batch)?;
                p += batch;
            }
            cu.sync()?;
            // Find earliest contiguous valid position up to s_ctx
            let mut lo_valid = lo;
            while lo_valid < s_ctx && self.slot_pos[lo_valid % self.ring_slots] != lo_valid as i64 {
                lo_valid += 1;
            }
            Ok(lo_valid.max(rebuilt_from.min(lo_valid)))
        }

        pub fn feed_context_dev(
            &mut self,
            cu: &CuContextState,
            kernels: &CudaKernels,
            taps_dev: CuDevPtr,
            rows: usize,
            pos0: usize,
        ) -> Result<(), String> {
            if rows == 0 {
                return Ok(());
            }
            let nb = self.n_embd / 32;
            let tap_cols = self.fc.n_in;
            let tap_nb = tap_cols / 32;
            let mut off = 0usize;

            while off < rows {
                let chunk = (rows - off).min(8);
                let cur_pos = pos0 + off;
                let t_ptr = taps_dev + (off * tap_cols * 4) as u64;

                let (mut px, mut pxq, mut pxd, mut nk) = (t_ptr, self.d_xqc.ptr, self.d_xdc.ptr, tap_cols as i32);
                kernels.launch(
                    cu,
                    kernels.df2_quant_rows,
                    (chunk as u32, tap_nb as u32, 1),
                    (32, 1, 1),
                    0,
                    cu.st_main,
                    &mut [cptr(&mut px), cptr(&mut pxq), cptr(&mut pxd), cptr(&mut nk)],
                )?;
                Self::gemm(cu, kernels, &self.fc, self.d_xqc.ptr, self.d_xdc.ptr, self.d_fcy.ptr, chunk)?;

                let (mut ph, mut pg, mut pxn, mut ni_r, mut ep_r, mut pxq2, mut pxd2) =
                    (self.d_fcy.ptr, self.hidden_norm.ptr, 0u64, self.n_embd as i32, self.eps, self.d_xqc.ptr, self.d_xdc.ptr);
                kernels.launch(
                    cu,
                    kernels.df2_rms_quant,
                    (chunk as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    cu.st_main,
                    &mut [cptr(&mut ph), cptr(&mut pg), cptr(&mut pxn), cptr(&mut ni_r), cptr(&mut ep_r), cptr(&mut pxq2), cptr(&mut pxd2)],
                )?;

                self.record_kv(cu, kernels, cur_pos, chunk)?;
                cu.dtoh_async(&mut self.h_xq_pin.as_mut_slice()[..nb * 8 * 32], self.d_xqc.ptr, cu.st_main)?;
                cu.dtoh_async(&mut self.h_xd_pin.as_mut_slice()[..nb * 8 * 4], self.d_xdc.ptr, cu.st_main)?;
                cu.sync()?;

                // Any position that does not continue the log restarts it here: behind its start, or past its end
                // after a restored checkpoint whose tail log was missing - restore_tail_log truncates but does not
                // move log_pos_start forward.  The old code restarted only on a backward move and let resize() pad a
                // forward gap with zeros; ensure_ring_window then rebuilt those positions from a zero hidden row,
                // and a key of zeros scores 0 against every query, so the window at 2K gained bogus keys instead of
                // being shorter.
                let log_end = self.log_pos_start + (self.log_d.len() / nb);
                if self.log_d.is_empty() || cur_pos < self.log_pos_start || cur_pos > log_end {
                    self.log_pos_start = cur_pos;
                    self.log_q.clear();
                    self.log_d.clear();
                }
                let rel = cur_pos - self.log_pos_start;
                self.log_q.resize((rel + chunk) * self.n_embd, 0);
                self.log_d.resize((rel + chunk) * nb, 0.0);
                let hq_sl = self.h_xq_pin.as_slice();
                let hd_sl = unsafe { std::slice::from_raw_parts(self.h_xd_pin.host as *const f32, nb * 8) };
                for r in 0..chunk {
                    let dst_r = rel + r;
                    let dst_q = &mut self.log_q[dst_r * self.n_embd..(dst_r + 1) * self.n_embd];
                    let dst_d = &mut self.log_d[dst_r * nb..(dst_r + 1) * nb];
                    for blk in 0..nb {
                        dst_q[blk * 32..(blk + 1) * 32].copy_from_slice(&hq_sl[(blk * 8 + r) * 32..(blk * 8 + r + 1) * 32]);
                        dst_d[blk] = hd_sl[blk * 8 + r];
                    }
                }
                off += chunk;
            }
            Ok(())
        }

        pub fn draft_block(
            &mut self,
            cu: &CuContextState,
            kernels: &CudaKernels,
            tok_embd: &DenseMat,
            tok_embd_norm: &DenseMat,
            output_w: &DenseMat,
            d_logits_shared: CuDevPtr,
            anchor_pos: usize,
            anchor_tok: i32,
            want_cands: bool,
        ) -> Result<(Vec<i32>, Vec<f32>, Vec<Vec<(f32, i32)>>), String> {
            let t0 = Instant::now();
            let lo_ctx = self.ensure_ring_window(cu, kernels, anchor_pos)?;
            let b = self.block;
            let ndraft = self.ndraft;
            let h = self.n_embd;

            let mut blk_ids = [self.mask_token; 8];
            blk_ids[0] = anchor_tok;
            cu.htod_async(
                self.d_blk_ids.ptr,
                unsafe { std::slice::from_raw_parts(blk_ids.as_ptr() as *const u8, b * 4) },
                cu.st_main,
            )?;

            // Embed + tok_embd_norm into d_h[0..8]
            {
                let (mut ew, mut ty_i, mut idp, mut outp, mut ne, mut nr) =
                    (tok_embd.gpu.ptr, tok_embd.ty as i32, self.d_blk_ids.ptr, self.d_emb_tmp.ptr, h as i32, b as i32);
                kernels.launch(cu, kernels.embed_lookup, (b as u32, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut ew), cptr(&mut ty_i), cptr(&mut idp), cptr(&mut outp), cptr(&mut ne), cptr(&mut nr)])?;
                let (mut rx, mut rw, mut ro, mut rq, mut rn, mut rr, mut re) =
                    (self.d_emb_tmp.ptr, tok_embd_norm.gpu.ptr, self.d_h.ptr, 0u64, h as i32, b as i32, self.eps);
                kernels.launch(cu, kernels.rms_norm, (b as u32, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut rx), cptr(&mut rw), cptr(&mut ro), cptr(&mut rq), cptr(&mut rn), cptr(&mut rr), cptr(&mut re)])?;
            }

            // Initial layers.0.input_layernorm -> d_xn + (d_xqp, d_xdp)
            {
                let (mut ph, mut pg, mut pxn, mut ni_r, mut ep_r, mut pxq, mut pxd) =
                    (self.d_h.ptr, self.layers[0].in_ln.ptr, self.d_xn.ptr, h as i32, self.eps, self.d_xqp.ptr, self.d_xdp.ptr);
                kernels.launch(cu, kernels.df2_rms_quant, (b as u32, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut ph), cptr(&mut pg), cptr(&mut pxn), cptr(&mut ni_r), cptr(&mut ep_r), cptr(&mut pxq), cptr(&mut pxd)])?;
            }

            let h_nb = h / 32;
            let qk_nb = (self.n_head * self.head_dim) / 32;
            let q_cols = self.n_head * self.head_dim;
            let groups = h / self.conv_group;
            let half_dyn_bytes = (2 * groups * 4) as u64;
            let half_base_bytes = (2 * h * 4) as u64;

            for l in 0..self.n_layer {
                let lw = &self.layers[l];
                // 1) attention_conv pre
                Self::gemm(cu, kernels, &lw.attn_conv_kp, self.d_xqp.ptr, self.d_xdp.ptr, self.d_dyn.ptr, b)?;
                {
                    let (mut px, mut pdyn, mut ds_i, mut pbase, mut br_i, mut hh_i, mut gr_i, mut pxq, mut pxd) =
                        (self.d_xn.ptr, self.d_dyn.ptr, self.dyn_stride as i32, lw.attn_conv_base.ptr, b as i32, h as i32, self.conv_group as i32, self.d_xqp.ptr, self.d_xdp.ptr);
                    kernels.launch(cu, kernels.df2_conv_quant, (b as u32, ((h_nb + 7) / 8) as u32, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut px), cptr(&mut pdyn), cptr(&mut ds_i), cptr(&mut pbase), cptr(&mut br_i), cptr(&mut hh_i), cptr(&mut gr_i), cptr(&mut pxq), cptr(&mut pxd)])?;
                }
                // 2) Q, K, V
                Self::gemm(cu, kernels, &lw.q_proj, self.d_xqp.ptr, self.d_xdp.ptr, self.d_q.ptr, b)?;
                Self::gemm(cu, kernels, &lw.k_proj, self.d_xqp.ptr, self.d_xdp.ptr, self.d_k.ptr, b)?;
                Self::gemm(cu, kernels, &lw.v_proj, self.d_xqp.ptr, self.d_xdp.ptr, self.d_v.ptr, b)?;
                // 3) norm + RoPE (block mode, write_ring=0)
                {
                    let (mut pq, mut pk, mut pv, mut pgq, mut pgk, mut p0_i, mut th_f) =
                        (self.d_q.ptr, self.d_k.ptr, self.d_v.ptr, lw.q_norm.ptr, lw.k_norm.ptr, anchor_pos as i32, self.theta);
                    let (mut pqo, mut pko, mut pkr, mut pvr, mut nq_i, mut nkv_i, mut rs_i, mut nr_i, mut ep_f, mut wr_i) =
                        (self.d_qn.ptr, self.d_kblk.ptr, 0u64, 0u64, self.n_head as i32, self.n_kv as i32, self.ring_slots as i32, b as i32, self.eps, 0i32);
                    kernels.launch(
                        cu,
                        kernels.df2_norm_rope_qk,
                        (b as u32, (self.n_head + self.n_kv) as u32, 1),
                        (128, 1, 1),
                        0,
                        cu.st_main,
                        &mut [
                            cptr(&mut pq), cptr(&mut pk), cptr(&mut pv), cptr(&mut pgq), cptr(&mut pgk), cptr(&mut p0_i), cptr(&mut th_f),
                            cptr(&mut pqo), cptr(&mut pko), cptr(&mut pkr), cptr(&mut pvr),
                            cptr(&mut nq_i), cptr(&mut nkv_i), cptr(&mut rs_i), cptr(&mut nr_i), cptr(&mut ep_f), cptr(&mut wr_i),
                        ],
                    )?;
                }
                // 4) Bidirectional block + ring context attention
                {
                    let (mut pq, mut pkr, mut pvr, mut pkb, mut pvb, mut pout) =
                        (self.d_qn.ptr, self.kring[l].ptr, self.vring[l].ptr, self.d_kblk.ptr, self.d_v.ptr, self.d_ao.ptr);
                    let (mut s_i, mut lo_i, mut nq_i, mut nkv_i, mut win_i, mut rs_i, mut br_i, mut blk_i) =
                        (anchor_pos as i32, lo_ctx as i32, self.n_head as i32, self.n_kv as i32, self.window as i32, self.ring_slots as i32, b as i32, b as i32);
                    kernels.launch(
                        cu,
                        kernels.df2_attn_bf16,
                        (self.n_head as u32, b as u32, 1),
                        (128, 1, 1),
                        0,
                        cu.st_main,
                        &mut [
                            cptr(&mut pq), cptr(&mut pkr), cptr(&mut pvr), cptr(&mut pkb), cptr(&mut pvb), cptr(&mut pout),
                            cptr(&mut s_i), cptr(&mut lo_i), cptr(&mut nq_i), cptr(&mut nkv_i), cptr(&mut win_i), cptr(&mut rs_i), cptr(&mut br_i), cptr(&mut blk_i),
                        ],
                    )?;
                }
                // 5) o_proj + attn_conv_post_rms
                {
                    let (mut px, mut pxq, mut pxd, mut nk) = (self.d_ao.ptr, self.d_xqp.ptr, self.d_xdp.ptr, q_cols as i32);
                    kernels.launch(cu, kernels.df2_quant_rows, (b as u32, qk_nb as u32, 1), (32, 1, 1), 0, cu.st_main, &mut [cptr(&mut px), cptr(&mut pxq), cptr(&mut pxd), cptr(&mut nk)])?;
                }
                Self::gemm(cu, kernels, &lw.o_proj, self.d_xqp.ptr, self.d_xdp.ptr, self.d_o.ptr, b)?;
                {
                    let (mut px, mut pdyn, mut ds_i, mut pbase, mut ph, mut pg, mut pxn) =
                        (self.d_o.ptr, self.d_dyn.ptr + half_dyn_bytes, self.dyn_stride as i32, lw.attn_conv_base.ptr + half_base_bytes, self.d_h.ptr, lw.post_ln.ptr, self.d_xn.ptr);
                    let (mut br_i, mut hh_i, mut gr_i, mut ep_f, mut pxq, mut pxd) =
                        (b as i32, h as i32, self.conv_group as i32, self.eps, self.d_xqp.ptr, self.d_xdp.ptr);
                    kernels.launch(cu, kernels.df2_conv_rms_quant, (b as u32, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut px), cptr(&mut pdyn), cptr(&mut ds_i), cptr(&mut pbase), cptr(&mut ph), cptr(&mut pg), cptr(&mut pxn), cptr(&mut br_i), cptr(&mut hh_i), cptr(&mut gr_i), cptr(&mut ep_f), cptr(&mut pxq), cptr(&mut pxd)])?;
                }
                // 6) mlp_conv pre + gate/up + swiglu + down + mlp_conv post_rms
                Self::gemm(cu, kernels, &lw.mlp_conv_kp, self.d_xqp.ptr, self.d_xdp.ptr, self.d_dyn.ptr, b)?;
                {
                    let (mut px, mut pdyn, mut ds_i, mut pbase, mut br_i, mut hh_i, mut gr_i, mut pxq, mut pxd) =
                        (self.d_xn.ptr, self.d_dyn.ptr, self.dyn_stride as i32, lw.mlp_conv_base.ptr, b as i32, h as i32, self.conv_group as i32, self.d_xqp.ptr, self.d_xdp.ptr);
                    kernels.launch(cu, kernels.df2_conv_quant, (b as u32, ((h_nb + 7) / 8) as u32, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut px), cptr(&mut pdyn), cptr(&mut ds_i), cptr(&mut pbase), cptr(&mut br_i), cptr(&mut hh_i), cptr(&mut gr_i), cptr(&mut pxq), cptr(&mut pxd)])?;
                }
                Self::gemm(cu, kernels, &lw.gate_proj, self.d_xqp.ptr, self.d_xdp.ptr, self.d_gate.ptr, b)?;
                Self::gemm(cu, kernels, &lw.up_proj, self.d_xqp.ptr, self.d_xdp.ptr, self.d_up.ptr, b)?;
                {
                    let (mut pgt, mut pup, mut nf_i, mut pxq, mut pxd) =
                        (self.d_gate.ptr, self.d_up.ptr, self.n_ff as i32, self.d_xqp.ptr, self.d_xdp.ptr);
                    kernels.launch(cu, kernels.df2_swiglu_quant, (b as u32, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut pgt), cptr(&mut pup), cptr(&mut nf_i), cptr(&mut pxq), cptr(&mut pxd)])?;
                }
                Self::gemm(cu, kernels, &lw.down_proj, self.d_xqp.ptr, self.d_xdp.ptr, self.d_mlp.ptr, b)?;
                let (next_ln, next_xn) = if l + 1 < self.n_layer {
                    (self.layers[l + 1].in_ln.ptr, self.d_xn.ptr)
                } else {
                    (self.final_norm.ptr, self.d_fn.ptr)
                };
                {
                    let (mut px, mut pdyn, mut ds_i, mut pbase, mut ph, mut pg, mut pxn) =
                        (self.d_mlp.ptr, self.d_dyn.ptr + half_dyn_bytes, self.dyn_stride as i32, lw.mlp_conv_base.ptr + half_base_bytes, self.d_h.ptr, next_ln, next_xn);
                    let (mut br_i, mut hh_i, mut gr_i, mut ep_f, mut pxq, mut pxd) =
                        (b as i32, h as i32, self.conv_group as i32, self.eps, self.d_xqp.ptr, self.d_xdp.ptr);
                    kernels.launch(cu, kernels.df2_conv_rms_quant, (b as u32, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut px), cptr(&mut pdyn), cptr(&mut ds_i), cptr(&mut pbase), cptr(&mut ph), cptr(&mut pg), cptr(&mut pxn), cptr(&mut br_i), cptr(&mut hh_i), cptr(&mut gr_i), cptr(&mut ep_f), cptr(&mut pxq), cptr(&mut pxd)])?;
                }
            }

            // Rows 1..7 -> Target output_w MMVQ (Q8_1) + candidate selector
            let fn_rows_ptr = self.d_fn.ptr + (h * 4) as u64;
            {
                let (mut px, mut pq8, mut ni, mut nr) = (fn_rows_ptr, self.d_hq8.ptr, h as i32, ndraft as i32);
                kernels.launch(cu, kernels.quantize_q8_1, (ndraft as u32, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut px), cptr(&mut pq8), cptr(&mut ni), cptr(&mut nr)])?;
                let (mut ty_i, mut wp, mut xp, mut yp, mut ni2, mut no2, mut nc2) =
                    (output_w.ty as i32, output_w.gpu.ptr, self.d_hq8.ptr, d_logits_shared, output_w.n_in as i32, output_w.n_out as i32, ndraft as i32);
                kernels.launch(cu, kernels.mmvq, (((output_w.n_out + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, cu.st_main, &mut [cptr(&mut ty_i), cptr(&mut wp), cptr(&mut xp), cptr(&mut yp), cptr(&mut ni2), cptr(&mut no2), cptr(&mut nc2)])?;
            }
            {
                let (mut px, mut pxq, mut pxd, mut nk) = (fn_rows_ptr, self.d_xqp.ptr, self.d_xdp.ptr, h as i32);
                kernels.launch(cu, kernels.df2_quant_rows, (ndraft as u32, h_nb as u32, 1), (32, 1, 1), 0, cu.st_main, &mut [cptr(&mut px), cptr(&mut pxq), cptr(&mut pxd), cptr(&mut nk)])?;
            }
            Self::gemm(cu, kernels, &self.hidden_proj, self.d_xqp.ptr, self.d_xdp.ptr, self.d_hsel.ptr, ndraft)?;

            let n_blocks_tk = (self.n_unpadded + 2047) / 2048;
            {
                let (mut plg, mut pcv, mut pci, mut nk_i, mut st_i, mut tk_i, mut nb_i) =
                    (d_logits_shared, self.d_cv.ptr, self.d_ci.ptr, self.n_unpadded as i32, self.n_vocab as i32, self.top_k as i32, n_blocks_tk as i32);
                kernels.launch(cu, kernels.df2_topk_part, (n_blocks_tk as u32, ndraft as u32, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut plg), cptr(&mut pcv), cptr(&mut pci), cptr(&mut nk_i), cptr(&mut st_i), cptr(&mut tk_i), cptr(&mut nb_i)])?;
                let (mut pcv2, mut pci2, mut ptv, mut pti, mut nb_2, mut tk_2) =
                    (self.d_cv.ptr, self.d_ci.ptr, self.d_topv.ptr, self.d_toptok.ptr, n_blocks_tk as i32, self.top_k as i32);
                kernels.launch(cu, kernels.df2_topk_merge, (ndraft as u32, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut pcv2), cptr(&mut pci2), cptr(&mut ptv), cptr(&mut pti), cptr(&mut nb_2), cptr(&mut tk_2)])?;
            }
            {
                let (mut php, mut pun, mut ptki, mut ppr, mut psu, mut rnk_i, mut tk_i, mut nr_i, mut anc_i, mut pot, mut pop) = (
                    self.d_hsel.ptr, self.d_topv.ptr, self.d_toptok.ptr, self.pred_cb.dev, self.succ_cb.dev,
                    self.rank as i32, self.top_k as i32, ndraft as i32, anchor_tok, self.d_out_tok.ptr, self.d_out_prob.ptr,
                );
                kernels.launch(cu, kernels.df2_select_q4, (1, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [
                    cptr(&mut php), cptr(&mut pun), cptr(&mut ptki), cptr(&mut ppr), cptr(&mut psu),
                    cptr(&mut rnk_i), cptr(&mut tk_i), cptr(&mut nr_i), cptr(&mut anc_i), cptr(&mut pot), cptr(&mut pop),
                ])?;
            }

            let mut out_tok = vec![0i32; ndraft];
            let mut out_prob = vec![0.0f32; ndraft];
            // the head's per-position candidates (d_topv/d_toptok: logit descending, token ascending on ties) for the
            // caller to draw the draft from at temp > 0 - 7 x 16 values, on the copy the selector's outputs already
            // take, so no extra sync. Greedy asks for none of it and copies nothing extra.
            let mut out_cv = vec![0.0f32; if want_cands { ndraft * self.top_k } else { 0 }];
            let mut out_ci = vec![0i32; out_cv.len()];
            if want_cands {
                cu.dtoh_async(unsafe { std::slice::from_raw_parts_mut(out_cv.as_mut_ptr() as *mut u8, out_cv.len() * 4) }, self.d_topv.ptr, cu.st_main)?;
                cu.dtoh_async(unsafe { std::slice::from_raw_parts_mut(out_ci.as_mut_ptr() as *mut u8, out_ci.len() * 4) }, self.d_toptok.ptr, cu.st_main)?;
            }
            cu.dtoh_async(unsafe { std::slice::from_raw_parts_mut(out_tok.as_mut_ptr() as *mut u8, ndraft * 4) }, self.d_out_tok.ptr, cu.st_main)?;
            cu.dtoh_async(unsafe { std::slice::from_raw_parts_mut(out_prob.as_mut_ptr() as *mut u8, ndraft * 4) }, self.d_out_prob.ptr, cu.st_main)?;
            cu.sync()?;

            let mut out_cands: Vec<Vec<(f32, i32)>> = Vec::with_capacity(ndraft);
            for r in 0..ndraft {
                let mut row: Vec<(f32, i32)> = Vec::with_capacity(if want_cands { self.top_k } else { 0 });
                if want_cands {
                    for j in 0..self.top_k {
                        let v = out_cv[r * self.top_k + j];
                        let id = out_ci[r * self.top_k + j];
                        if id >= 0 && v.is_finite() {
                            row.push((v, id));
                        }
                    }
                }
                out_cands.push(row);
            }

            self.total_rounds += 1;
            self.total_draft_ms += t0.elapsed().as_secs_f64() * 1000.0;
            Ok((out_tok, out_prob, out_cands))
        }
    }

    // A row's sampling distribution, as our sampler builds it (this is make_dist from the C++ reference,
    // split/src/session.cpp:40-74, restricted to what we carry): candidates ordered logit descending / token
    // ascending, cut to top_k when top_k > 0, temperature's softmax, then top_p over those probabilities, then
    // renormalized. `ids` and `p` are parallel; a token outside `ids` has probability 0 (Dist::prob, session.cpp:33-38).
    // Speculative sampling needs p (the target row) and q (the drafter row) built by the SAME rule, so both come
    // through here and min(1, p(dr)/q(dr)) is a ratio of like quantities.
    #[derive(Clone, Default)]
    pub struct SamplerDist {
        pub ids: Vec<i32>,
        pub p: Vec<f64>,
    }

    impl SamplerDist {
        pub fn prob(&self, id: i32) -> f64 {
            for i in 0..self.ids.len() {
                if self.ids[i] == id {
                    return self.p[i];
                }
            }
            0.0
        }
        // the token at u in [0, 1), cumulative in candidate order (draw, session.cpp:76-83)
        pub fn draw(&self, u: f64) -> i32 {
            let mut cum = 0.0f64;
            for i in 0..self.p.len() {
                cum += self.p[i];
                if u <= cum {
                    return self.ids[i];
                }
            }
            self.ids.last().copied().unwrap_or(0)
        }
    }

    pub fn make_sampler_dist(cand: &[(f32, i32)], temp: f32, top_k: usize, top_p: f32) -> SamplerDist {
        let k = if top_k > 0 && top_k < cand.len() { top_k } else { cand.len() };
        let t = if temp > 0.0 { temp } else { 1.0 };
        let mx = cand[0].0 / t;
        let mut ids: Vec<i32> = Vec::with_capacity(k);
        let mut exps: Vec<f32> = Vec::with_capacity(k);
        let mut sum = 0.0f32;
        for i in 0..k {
            let e = (cand[i].0 / t - mx).exp();
            ids.push(cand[i].1);
            exps.push(e);
            sum += e;
        }
        if top_p > 0.0 && top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for &e in exps.iter() {
                cum += e / sum;
                keep += 1;
                if cum >= top_p {
                    break;
                }
            }
            ids.truncate(keep);
            exps.truncate(keep);
        }
        let tot: f32 = exps.iter().sum();
        let mut out = SamplerDist { ids, p: Vec::with_capacity(exps.len()) };
        for &e in exps.iter() {
            out.p.push((e / tot) as f64);
        }
        out
    }

    // the LCG verify_sample_row already uses, so the greedy path (which draws nothing) and every other rng consumer
    // keep the stream they had
    fn next_spec_u01(rng: &mut u64) -> f64 {
        *rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*rng >> 11) as f64) / ((1u64 << 53) as f64)
    }

    pub struct SpecController {
        pub width: usize,
        pub max_draft: usize,
        pub draft_conf: f32,
        pub cold_streak: usize,
        // What this run measured about the verify, keyed the way PolyStrata keys it: ms_rows[r] is a round that
        // verified r rows (spec/guesses.hpp:114-117, ms_[t]) and surv[i] is how often draft position i stood
        // (the product form of guesses.hpp:99-101, sure_ *= p).  `width` stays the draft WIDTH the block is asked
        // for (poly/inkling2.cpp:781-785); `depth` is how many of those drafts a round verifies.
        pub ms_rows: [f64; 9],
        pub n_rows: [u32; 9],
        pub surv: [f64; 7],
        pub n_surv: [u32; 7],
        pub rounds: u32,
        pub depth: usize,
    }

    impl SpecController {
        pub fn new(max_draft: usize, draft_conf: f32) -> Self {
            Self {
                width: max_draft.clamp(1, 7),
                max_draft: max_draft.clamp(1, 7),
                draft_conf,
                cold_streak: 0,
                ms_rows: [0.0; 9],
                n_rows: [0; 9],
                surv: [0.0; 7],
                n_surv: [0; 7],
                rounds: 0,
                depth: 0,
            }
        }
        pub fn filter_drafts(&self, toks: &[i32], probs: &[f32], n_unpadded: usize) -> usize {
            let cap = self.width.min(toks.len()).min(probs.len());
            let mut keep = 0usize;
            for i in 0..cap {
                if toks[i] < 0 || (toks[i] as usize) >= n_unpadded {
                    break;
                }
                if self.draft_conf > 0.0 && probs[i] < self.draft_conf {
                    break;
                }
                keep += 1;
            }
            keep
        }
        pub fn observe(&mut self, proposed: usize, accepted_drafts: usize) {
            if proposed == 0 {
                return;
            }
            // PolyStrata's adaptive DFlash2 width, note_draft_accept in poly/inkling2.cpp: a cold round - fewer
            // than two drafts kept - narrows by TWO down to a floor of 3; every other round widens by one up to the
            // cap.  The acceptance a run reports is kept over the drafts a round really proposes - poly/main.cpp
            // adds use.t - 1 to r.guessed - so a window of 3 that keeps 2 reads 67% where a window of 7 that keeps
            // the same 2 reads 29%.  At a 2K diverse prompt that ladder alone is the 30%-against-68% difference,
            // and the accepted tokens a round, the thing that makes speed, are unchanged.  A hot drafter widens
            // every round, so the 36-token prompt at 96% keeps its full width and that path is untouched.
            if accepted_drafts < 2 {
                self.width = self.width.saturating_sub(2).max(3).min(self.max_draft).max(1);
                self.cold_streak = 0;
            } else if self.width < self.max_draft {
                self.width += 1;
                self.cold_streak = 0;
            }
        }

        // How often draft position i stood, from this run's own rounds: a round that drafted w and accepted m
        // proves positions 0..m and refutes position m, so every verified position is one sample and nothing has
        // to be assumed about the drafter's probabilities (at temp > 0 the drawn token's own q mass is not the
        // acceptance rate - docs/handoffs/issue13-sampled-drafts.md).  A position never observed takes the value
        // of the position before it, 0.8 at the head, so a deeper window cannot look better than what earned it.
        pub fn surv_rate(&self, i: usize) -> f64 {
            if i < 7 && self.n_surv[i] > 0 {
                return self.surv[i];
            }
            if i == 0 {
                0.8
            } else {
                self.surv_rate(i - 1)
            }
        }

        // What a round that verified `rows` rows takes, in ms: this run's measurement for that row count, else
        // scaled from the nearest row count it has measured - the same "a length not run is priced from one that
        // was" rule as guesses.hpp:131-132 round_ms(t), which prices an unmeasured t from t - 1 plus a step.
        pub fn cost_ms(&self, rows: usize) -> f64 {
            let rows = rows.clamp(1, 8);
            if self.n_rows[rows] > 0 {
                return self.ms_rows[rows];
            }
            let mut best = 0usize;
            for k in 1..=8 {
                if self.n_rows[k] == 0 {
                    continue;
                }
                if best == 0 || (k as i64 - rows as i64).abs() < (best as i64 - rows as i64).abs() {
                    best = k;
                }
            }
            if best == 0 {
                return 0.0;
            }
            self.ms_rows[best] * rows as f64 / best as f64
        }

        // How many of the `cap` drafts a round should verify.  PolyStrata never verifies `df2_width_ - 1` drafts
        // blindly: the width is what the block is ASKED for (poly/inkling2.cpp:781-785) and the depth is a policy
        // choice of expected tokens per row (poly/main.cpp:648 `use.t`; a guess more joins only while
        // `sure_ * round_ms(n + 1) > tokens_ * more_ * one_`, guesses.hpp:99-101).  A window of d drafts writes
        // 1 + p0 + p0p1 + ... tokens - guesses.hpp:99-101's own `sure_` product - over d + 1 verified rows, so
        // the depth is the d that maximises tokens per row.  Every 8th round verifies the full width so a length
        // that was given up stays measured (guesses.hpp:12-15, "the block behind is asked every 8th round").
        pub fn depth_for(&mut self, cap: usize) -> usize {
            let cap = cap.min(7);
            if cap == 0 {
                return 0;
            }
            let mut measured = false;
            for k in 1..=8 {
                measured |= self.n_rows[k] > 0;
            }
            self.rounds = self.rounds.wrapping_add(1);
            if !measured || self.rounds % 8 == 0 {
                self.depth = cap;   // nothing priced yet, or the refresh round: run the width and let it speak
                return self.depth;
            }
            let mut best_d = 1usize;
            let mut best = 0.0f64;
            let mut sure = 1.0f64;
            let mut tokens = 1.0f64;
            for d in 1..=cap {
                sure *= self.surv_rate(d - 1);
                tokens += sure;
                let cost = self.cost_ms(d + 1);
                if cost <= 0.0 {
                    continue;
                }
                let score = tokens / cost;
                if score > best {
                    best = score;
                    best_d = d;
                }
            }
            self.depth = best_d;
            self.depth
        }

        // The round that just ran: its verified rows and the ms they took, and one sample per draft position.
        pub fn saw_round(&mut self, drafted: usize, accepted: usize, rows: usize, ms: f64) {
            let rows = rows.clamp(1, 8);
            if ms > 0.0 {
                let keep = if self.n_rows[rows] == 0 { 0.0 } else { 0.7 };
                self.ms_rows[rows] = self.ms_rows[rows] * keep + ms * (1.0 - keep);
                self.n_rows[rows] = self.n_rows[rows].saturating_add(1);
            }
            for i in 0..drafted.min(7) {
                if i > accepted {
                    break;   // past the first miss nothing was observed
                }
                let hit = if i < accepted { 1.0 } else { 0.0 };
                let keep = if self.n_surv[i] == 0 { 0.0 } else { 0.9 };
                self.surv[i] = self.surv[i] * keep + hit * (1.0 - keep);
                self.n_surv[i] = self.n_surv[i].saturating_add(1);
            }
        }
    }

    // The verify rows' target top-k (this issue): one df2_topk_part block per 2048-wide chunk of a row, df2_topk_merge
    // reducing them to k candidates, then the whole batch leaving the GPU in ONE copy. It replaces the per-position
    // download of a full 200058-wide row (~800 KB) plus a 200k-element sort on the host, per verify row.
    // `k` = 32: the reference's own target candidates are its TOPK_N (split/src/kernels.hpp:405 = 64) reduced by its
    // sampler; 32 is the width the brief asks for and the merge kernel's 4096 shared entries bound it
    // (n_blocks * k <= 4096, 98 * 32 = 3136 here).
    pub struct TargetTopK {
        pub k: usize,
        pub n_blocks: usize,
        pub max_rows: usize,
        pub d_part: GpuAlloc,   // [per-block candidates | their ids], max_rows * n_blocks * k each
        pub d_out: GpuAlloc,    // [values | ids], max_rows * k each
        pub h_out: PinnedAlloc, // the same layout, host side
    }

    impl TargetTopK {
        pub fn new(cu: &CuContextState, max_rows: usize, n_unpadded: usize, k: usize) -> Result<Self, String> {
            let n_blocks = (n_unpadded + 2047) / 2048;
            if n_blocks * k > 4096 {
                return Err(format!("target top-k: {} blocks x {} exceeds the merge kernel's 4096 entries", n_blocks, k));
            }
            if (n_unpadded + n_blocks - 1) / n_blocks > 2048 {
                return Err(format!("target top-k: chunk wider than the part kernel's 2048 ({})", n_unpadded));
            }
            // a verify window is 1 + max_draft rows <= 8, and eval_rows writes logits for every row only up to 8: hold
            // exactly those, not the prefill batch's 512 (which would be 12.8 MB of scratch for 200 KB of use)
            let max_rows = max_rows.min(8);
            let part = max_rows * n_blocks * k * 4;
            Ok(Self {
                k,
                n_blocks,
                max_rows,
                d_part: GpuAlloc::zero(cu, 2 * part)?,
                d_out: GpuAlloc::zero(cu, max_rows * k * 8)?,
                h_out: PinnedAlloc::new(cu, max_rows * k * 8)?,
            })
        }
    }

    // Stream-ahead stager record: one per visit parity. Fills for visit k are kicked at visit k-1
    // (C++ STRATA_PREFILL_STREAM_AHEAD), so everything the fill closure reads must outlive that frame.
    pub struct StagerRec {
        pub win_base: usize,
        pub n_windows: usize,
        pub exp_stride: usize,
        pub gu_len: usize,
        pub dn_len: usize,
        pub gu_host: usize,
        pub dn_host: usize,
        pub flat: Vec<i32>,
        pub woff: Vec<usize>,
        pub pins: [usize; 8],
        pub bar: [AtomicUsize; 2],
        pub bg_seq: u64,
        pub direct: bool,
        pub il: usize,
        pub pool_off: usize,
    }
    impl StagerRec {
        pub fn new() -> Self {
            StagerRec { win_base: 0, n_windows: 0, exp_stride: 0, gu_len: 0, dn_len: 0, gu_host: 0, dn_host: 0,
                flat: Vec::new(), woff: Vec::new(), pins: [0usize; 8], bar: [AtomicUsize::new(0), AtomicUsize::new(0)], bg_seq: 0, direct: false, il: 0, pool_off: 0 }
        }
    }

    // ---- EngineScratch byte accounting (issue #23) -----------------------------------------------
    // max_rows = --prefill-batch clamped to 2048; the numbers use this model's spec (n_embd 2304,
    // n_ff 1152, n_used 8, q_chan 3072, kv_chan 1024, gate_rank 64). Every allocation that scales
    // with max_rows is listed with the path that still needs it: "dense" = the attention/dense
    // section at all rows; "pick" = the MoE pick workspace (rows * n_used picks); "fused" =
    // moe_fused_gu_tc/dn_tc only; "fallback" = the grouped-MMVQ path (fx_ok == false) only;
    // "decode" = rows <= 8 only; "draft" = only with --draft-model.
    //
    //   field                     B/row    MiB@2048  needed by
    //   d_ids                         4        0.01  dense
    //   d_r                       9,216       18.00  dense
    //   d_bl[4]                  36,864       72.00  dense (4 AttnRes block summaries)
    //   d_bank                    9,216       18.00  dense (Core Loop pass snapshot)
    //   d_msg_s0                  9,216       18.00  dense (Core Loop pass-0 message)
    //   d_loop_msg[4]            36,864       72.00  dense (4 live Core Loop messages)
    //   d_mix_out[0..2]          27,648       54.00  dense (3 outputs of the blk-start mix; [3] unused)
    //   d_cur_buf[0..2]          27,648       54.00  dense (3 outputs of the 3-rank ctrl launch; [3] unused)
    //   d_ch[0..2]                  768        1.50  dense (3 rank buffers, count: 3)
    //   d_x_norm[3]              27,648       54.00  dense ([q,k,v] normed)
    //   d_x_q8[3]                10,368       20.25  dense ([q,k,v] Q8_1)
    //   d_q                      12,288       24.00  dense
    //   d_k d_v d_kraw d_vraw    16,384       32.00  dense
    //   d_kdyn d_vdyn               256        0.50  dense
    //   d_gate                   12,288       24.00  dense
    //   d_rel                     1,536        3.00  dense
    //   d_sink                       96        0.19  dense
    //   d_attn_o                 12,288       24.00  dense
    //   d_delta                   9,216       18.00  dense (MoE residue target)
    //   d_r_logits                  512        1.00  dense (router logits)
    //   d_moe_ids d_moe_w            64        0.12  decode
    //   d_pf_x_q8                20,736       40.50  pick, pack -> fused gu
    //   d_moe_situ_q8            10,368       20.25  pick, fused gu -> fused dn
    //   d_pf_rows d_pf_wts d_pf_eid  96        0.19  pick, pack output
    //   d_eid_ids                    32        0.06  pick, expert id table (<= 768 picks are used)
    //   d_moe_gu_y               73,728      144.00  fallback + decode: 8 rows (0.56 MiB total) when
    //   d_moe_dn_y               73,728      144.00  every layer runs fused, else max_rows (unchanged)
    //   d_taps_tmp[3]            27,648       54.00  draft
    //   d_taps_all               36,864       72.00  draft
    //   d_x_f16                   6,144       12.00  dense (cuBLAS f16 activation)
    //   --------------------------------------------------------------------------------------------
    //   row-scaled total        604,196    1,180.10  before issue #23
    //                           528,164    1,031.60  after, on a model with a fallback layer
    //                           380,708      743.50  after, on the fully fused model (+1.1 MiB fixed)
    // Deleted as dead, each named exactly twice in master (declaration + this literal) and nowhere
    // else: d_bank_out 18.00 MiB, d_hy_prefill 18.00, d_pf_x_f16 72.00, d_pf_gu_f32 18.00,
    // d_pf_situ_f16 4.50, d_pf_dn_f32 18.00, d_moe_situ_y 0.28, d_bank_slots (256 B), h_pf_wts
    // (64 KiB pinned host). Freed on the fused model at --prefill-batch 2048: 435.7 MiB, ~130 slots
    // at a 3.42 MB stride. Every Vec-indexed buffer keeps its master size: d_mix_out[1], d_cur_buf[1]
    // and d_ch[1] are WRITTEN by the blk-start mix and the 3-rank ctrl launches (count: 3), so a
    // smaller entry is silent heap corruption, not a saving (this branch was bounced once for it).
    pub struct EngineScratch {
        pub max_rows: usize,
        pub d_ids: GpuAlloc,
        pub d_r: GpuAlloc,
        pub d_bl: Vec<GpuAlloc>,   // 4 block summaries
        pub d_bank: GpuAlloc,      // saved previous pass output for Core Loop
        pub d_mix_out: Vec<GpuAlloc>,
        pub d_msg_s0: GpuAlloc,
        pub d_loop_msg: Vec<GpuAlloc>,
        pub d_cur_buf: Vec<GpuAlloc>, // 3 modulated buffers [q, k, v] + ffn
        pub d_ch: Vec<GpuAlloc>,   // 3 ctrl rank buffers
        pub d_x_norm: Vec<GpuAlloc>, // 3 normed f32 buffers [q, k, v]
        pub d_x_q8: Vec<GpuAlloc>,   // 3 Q8_1 quantized input buffers
        pub d_q: GpuAlloc,
        pub d_k: GpuAlloc,
        pub d_v: GpuAlloc,
        pub d_kraw: GpuAlloc,
        pub d_vraw: GpuAlloc,
        pub d_kdyn: GpuAlloc,
        pub d_vdyn: GpuAlloc,
        pub d_gate: GpuAlloc,
        pub d_rel: GpuAlloc,
        pub d_sink: GpuAlloc,
        pub d_attn_o: GpuAlloc,
        pub d_delta: GpuAlloc,
        pub d_r_logits: GpuAlloc,
        pub d_moe_ids: GpuAlloc,
        pub d_moe_w: GpuAlloc,
        pub d_moe_groups: GpuAlloc,
        pub d_moe_gu_y: GpuAlloc,   // fallback/decode y workspace, sized by pf_pick_rows (issue #23)
        pub d_moe_situ_q8: GpuAlloc,
        pub d_moe_dn_y: GpuAlloc,
        pub d_logits: GpuAlloc,
        pub d_argmax: GpuAlloc,
        pub target_topk: Option<TargetTopK>, // the verify rows' target candidates (this issue); with a draft model only
        pub d_conv_states: GpuAlloc, // contiguous 48 * (2*3*1024 + 2*3*2304) floats!
        pub d_conv_snap: Option<GpuAlloc>, // [max_rows] snapshots of d_conv_states for O(1) spec rollback!
        pub conv_visit_stride_bytes: usize,
        pub conv_k_off: usize,
        pub conv_v_off: usize,
        pub conv_a_off: usize,
        pub conv_f_off: usize,
        pub d_taps_tmp: Option<[GpuAlloc; 3]>,
        pub d_taps_all: Option<GpuAlloc>,
        pub d_zha_score: Option<GpuAlloc>,
        pub d_zha_rstar: Option<GpuAlloc>,
        pub d_zha_sel_mask: Option<GpuAlloc>,
        pub d_zha_tail_part: Option<GpuAlloc>,
        pub d_basin_scores: Option<GpuAlloc>,
        pub d_w_f16: GpuAlloc,
        pub d_x_f16: GpuAlloc,
        pub d_stream_exp: [GpuAlloc; 4],
        pub h_stream_pin: [PinnedAlloc; 8],
        pub h_fill_flags: PinnedAlloc,
        pub stager_rec: [StagerRec; 2],
        pub stager_last_seq: u64,
        pub pinned_pool: Option<PinnedAlloc>,
        pub pinned_stride: Vec<usize>,
        pub pf_ev_dma: [usize; 8],
        pub pf_ev_cmp: [usize; 4],
        pub pf_win_seq: usize,
        pub stream_bank_exps: usize,
        pub d_eid_ids: GpuAlloc,
        pub d_pf_x_q8: GpuAlloc,
        pub d_pf_eid: GpuAlloc,
        pub d_pf_sort: GpuAlloc,
        pub h_pf_hdr: PinnedAlloc,
        pub d_bank_gu: GpuAlloc,
        pub d_bank_dn: GpuAlloc,
        pub d_pf_rows: GpuAlloc,
        pub d_pf_wts: GpuAlloc,
        pub h_pf_ids: PinnedAlloc,
        // Phase probe (issue #30, STRATA8GB_PHASES=1): a PRIVATE pool of persistent timing events,
        // 1 base + 8 boundaries per visit for up to 64 visits, created lazily in eval_rows on the first
        // prefilled visit that runs with the variable set. Deliberately NOT prof_events: the decode path
        // re-records those slots after prefill, which is why the earlier prefill probe in them read zero.
        pub ph_evs: Vec<usize>,
    }

    pub struct InklingEngine {
        pub cu: Arc<CuContextState>,
        pub kernels: Arc<cuda_src::CudaKernels>,
        pub gguf: Arc<GgufFile>,
        pub spec: ModelSpec,
        pub opts: RunOptions,
        pub visits: Vec<(usize, usize)>,
        pub tok_embd: DenseMat,
        pub tok_embd_norm: DenseMat,
        pub output_res_query: DenseMat,
        pub output_norm: DenseMat,
        pub output_w: DenseMat,
        pub layers: Vec<LayerWeights>,
        pub kvs: Vec<VisitKv>,
        pub moe: HybridMoECache,
        pub df2: Option<Dflash2Drafter>,
        pub scratch: EngineScratch,
        pub sessions: KvSessionStore,
        pub pos: usize,
        pub last_row_idx: usize,
        pub zha_enabled: bool,
        pub last_eval_ms: f64,
        pub prof_events: Option<TimingEvents>,
        pub prof_active: bool,
        pub prof: ProfileStats,
    }

    // manager probe (scratch branch): host waits in the stager, in ns
    pub static STG_FENCE_NS: AtomicU64 = AtomicU64::new(0);
    pub static STG_FILLWAIT_NS: AtomicU64 = AtomicU64::new(0);
    pub static STG_BYTES: AtomicU64 = AtomicU64::new(0);
    pub static STG_DDMA_NS: AtomicU64 = AtomicU64::new(0);
    // the fill closure must be non-capturing (run_bg keeps a raw pointer to it past this frame): the
    // record and flag addresses travel through these statics instead of closure captures
    pub static STAGER_REC_ADDR: AtomicUsize = AtomicUsize::new(0);
    pub static STAGER_FLAGS_ADDR: AtomicUsize = AtomicUsize::new(0);
    impl InklingEngine {
        pub fn new(
            model_path: &Path,
            zha_path: Option<&Path>,
            opts: RunOptions,
        ) -> Result<Self, String> {
            let t0 = Instant::now();
            let gguf = Arc::new(GgufFile::open(model_path)?);
            let spec = ModelSpec::from_gguf(&gguf)?;
            let visits = spec.visits();
            let cu = Arc::new(CuContextState::new(0)?);
            let kernels = Arc::new(CudaKernels::compile(&cu)?);

            let zha_refs = if let Some(zp) = zha_path {
                Some(ZhaRefsFile::load(zp, spec.n_kv, spec.head_dim)?)
            } else {
                None
            };
            let zha_enabled = zha_refs.is_some();

            // Load dense weights onto GPU
            let tok_embd = DenseMat::load(&cu, &gguf, "token_embd.weight", None, false)?;
            let tok_embd_norm = DenseMat::load(&cu, &gguf, "token_embd_norm.weight", None, false)?;
            let output_res_query = DenseMat::load(&cu, &gguf, "output_res_query.weight", None, false)?;
            let output_norm = DenseMat::load(&cu, &gguf, "output_norm.weight", None, false)?;
            let output_w = DenseMat::load(&cu, &gguf, "output.weight", None, false)?;

            let mut layers = Vec::with_capacity(spec.n_layer);
            for il in 0..spec.n_layer {
                let is_full = !spec.sw_pattern[il];
                let p = |s: &str| format!("blk.{}.{}", il, s);
                let l_msg = if il >= spec.loop_start && il < spec.loop_end {
                    Some(DenseMat::load(&cu, &gguf, &p("loop_msg_query.weight"), None, false)?)
                } else {
                    None
                };
                let load_ctrl = |which: &str| -> Result<Option<LoopCtrlMats>, String> {
                    if il >= spec.loop_start && il < spec.loop_end {
                        Ok(Some(LoopCtrlMats {
                            down: DenseMat::load(&cu, &gguf, &p(&format!("loop_{}_ctrl_down.weight", which)), None, opts.loop_bf16)?,
                            gain: DenseMat::load_transposed(&cu, &gguf, &p(&format!("loop_{}_ctrl_gain.weight", which)), opts.loop_bf16)?,
                            forget: DenseMat::load_transposed(&cu, &gguf, &p(&format!("loop_{}_ctrl_forget.weight", which)), opts.loop_bf16)?,
                        }))
                    } else {
                        Ok(None)
                    }
                };
                let (gu_ti, gu_raw) = gguf.tensor_bytes(&p("ffn_gate_up_exps.weight")).ok_or("missing gate_up_exps")?;
                let (dn_ti, dn_raw) = gguf.tensor_bytes(&p("ffn_down_exps.weight")).ok_or("missing down_exps")?;
                let gu_exp_bytes = gu_ti.ty.row_bytes(spec.n_embd) * (2 * spec.n_ff);
                let dn_exp_bytes = dn_ti.ty.row_bytes(spec.n_ff) * spec.n_embd;

                layers.push(LayerWeights {
                    is_full,
                    attn_res_query: DenseMat::try_load(&cu, &gguf, &p("attn_res_query.weight"), None, false)?,
                    ffn_res_query: DenseMat::load(&cu, &gguf, &p("ffn_res_query.weight"), None, false)?,
                    attn_norm: DenseMat::try_load(&cu, &gguf, &p("attn_norm.weight"), None, false)?,
                    attn_q_inp_norm: DenseMat::try_load(&cu, &gguf, &p("attn_q_inp_norm.weight"), None, false)?,
                    attn_k_inp_norm: DenseMat::try_load(&cu, &gguf, &p("attn_k_inp_norm.weight"), None, false)?,
                    attn_v_inp_norm: DenseMat::try_load(&cu, &gguf, &p("attn_v_inp_norm.weight"), None, false)?,
                    attn_k_conv_proj: DenseMat::try_load(&cu, &gguf, &p("attn_k_conv_proj.weight"), opts.attn_requant, false)?,
                    attn_v_conv_proj: DenseMat::try_load(&cu, &gguf, &p("attn_v_conv_proj.weight"), opts.attn_requant, false)?,
                    attn_q: DenseMat::load(&cu, &gguf, &p("attn_q.weight"), opts.attn_requant, false)?,
                    attn_k: DenseMat::load(&cu, &gguf, &p("attn_k.weight"), opts.attn_requant, false)?,
                    attn_v: DenseMat::load(&cu, &gguf, &p("attn_v.weight"), opts.attn_requant, false)?,
                    attn_gate: DenseMat::load(&cu, &gguf, &p("attn_gate.weight"), opts.attn_requant, false)?,
                    attn_output: DenseMat::load(&cu, &gguf, &p("attn_output.weight"), opts.attn_requant, false)?,
                    attn_rel: DenseMat::load(&cu, &gguf, &p("attn_rel.weight"), None, false)?,
                    attn_rel_bias: DenseMat::load(&cu, &gguf, &p("attn_rel_bias.weight"), None, false)?,
                    attn_q_clip: DenseMat::load(&cu, &gguf, &p("attn_q_clip.weight"), None, false)?,
                    attn_rel_clip: DenseMat::load(&cu, &gguf, &p("attn_rel_clip.weight"), None, false)?,
                    attn_sink_proj: DenseMat::load(&cu, &gguf, &p("attn_sink_proj.weight"), None, false)?,
                    attn_k_conv: DenseMat::load(&cu, &gguf, &p("attn_k_conv.weight"), None, false)?,
                    attn_v_conv: DenseMat::load(&cu, &gguf, &p("attn_v_conv.weight"), None, false)?,
                    attn_post_conv: DenseMat::load(&cu, &gguf, &p("attn_post_conv.weight"), None, false)?,
                    ffn_post_conv: DenseMat::load(&cu, &gguf, &p("ffn_post_conv.weight"), None, false)?,
                    ffn_norm: DenseMat::load(&cu, &gguf, &p("ffn_norm.weight"), None, false)?,
                    ffn_gate_inp: DenseMat::load(&cu, &gguf, &p("ffn_gate_inp.weight"), None, false)?,
                    exp_probs_b: DenseMat::load(&cu, &gguf, &p("exp_probs_b.bias"), None, false)?,
                    loop_msg_query: l_msg,
                    loop_q: load_ctrl("q")?,
                    loop_k: load_ctrl("k")?,
                    loop_v: load_ctrl("v")?,
                    loop_ffn: load_ctrl("ffn")?,
                    gu_ty: gu_ti.ty,
                    dn_ty: dn_ti.ty,
                    gu_exp_bytes,
                    dn_exp_bytes,
                    gu_host_ptr: gu_raw.as_ptr() as usize,
                    dn_host_ptr: dn_raw.as_ptr() as usize,
                });
            }

            // Allocate KV caches across all 48 visits
            let mut kvs = Vec::with_capacity(visits.len());
            let mut zha_slot_map = HashMap::new();
            if let Some(ref zr) = zha_refs {
                for (si, &sl) in zr.slots.iter().enumerate() {
                    zha_slot_map.insert(sl, si);
                }
            }
            let n_full_visits = visits.iter().filter(|&&(il, _)| !spec.sw_pattern[il]).count().max(1);
            let mut full_v_ord = 0usize;
            for &(il, pass) in &visits {
                let is_full = !spec.sw_pattern[il];
                if !is_full {
                    let ring = spec.swa + opts.prefill_batch.clamp(8, 512) + 16;
                    let k_rb = opts.kv_fmt.k_row_bytes(spec.n_kv, spec.head_dim);
                    let v_rb = opts.kv_fmt.v_row_bytes(spec.n_kv, spec.head_dim);
                    kvs.push(VisitKv::Swa {
                        k: GpuAlloc::zero(&cu, ring * k_rb)?,
                        v: GpuAlloc::zero(&cu, ring * v_rb)?,
                        ring,
                        fmt: opts.kv_fmt,
                        k_rb,
                        v_rb,
                    });
                } else if opts.use_basin {
                    let blk_size = 64usize;
                    let max_blocks = ((opts.max_context + blk_size - 1) / blk_size).clamp(1, 16384);
                    let w_blocks = ((opts.basin_resident + blk_size - 1) / blk_size).clamp(4, 128).min(max_blocks.max(4));
                    let top_k = (w_blocks * 3 / 4).max(4).min(w_blocks);
                    let index_mode = if opts.basin_index >= 0 { opts.basin_index } else if opts.max_context > 262_144 { 0 } else { 1 };
                    let idx_stride = if index_mode == 0 { 72usize } else { 260usize };
                    let slab_fmt = match opts.kv_fmt { KvFmt::Q4_0 => 4, KvFmt::K8V4 => 3, _ => 2 };
                    let tok_k_b = if slab_fmt == 4 { 72usize } else { 136usize };
                    let tok_v_b = if slab_fmt == 4 || slab_fmt == 3 { 72usize } else { 136usize };
                    let ring_fmt_enum = match opts.kv_fmt { KvFmt::Q4_0 => KvFmt::Q4_0, KvFmt::K8V4 => KvFmt::K8V4, _ => KvFmt::Q8_0 };
                    let recent_ring = 256 + blk_size + opts.prefill_batch.clamp(8, 512) + 16;
                    let visit_host_bytes = (opts.basin_host_mib.max(64) << 20) / n_full_visits;
                    let bytes_per_tok_host = spec.n_kv * 68 * 2;
                    let host_cap_toks = ((visit_host_bytes / bytes_per_tok_host).min(opts.max_context).max(blk_size * 4) / blk_size) * blk_size;
                    let h_kc = PinnedAlloc::new(&cu, host_cap_toks * spec.n_kv * 64)?;
                    let h_ks = PinnedAlloc::new(&cu, host_cap_toks * spec.n_kv * 4)?;
                    let h_vc = PinnedAlloc::new(&cu, host_cap_toks * spec.n_kv * 64)?;
                    let h_vs = PinnedAlloc::new(&cu, host_cap_toks * spec.n_kv * 4)?;
                    let nvme = if let Some(ref np) = opts.basin_nvme {
                        let p = PathBuf::from(format!("{}.v{}", np.display(), full_v_ord));
                        Some(win::NvmeStore::create(&p, blk_size * bytes_per_tok_host)?)
                    } else { None };
                    full_v_ord += 1;
                    let d_idx = GpuAlloc::zero(&cu, spec.n_kv * max_blocks * idx_stride)?;
                    let d_slab_k = GpuAlloc::zero(&cu, spec.n_kv * w_blocks * blk_size * tok_k_b)?;
                    let d_slab_v = GpuAlloc::zero(&cu, spec.n_kv * w_blocks * blk_size * tok_v_b)?;
                    let d_cmap = GpuAlloc::new(&cu, spec.n_kv * max_blocks * 4)?;
                    let d_owner = GpuAlloc::new(&cu, spec.n_kv * w_blocks * 4)?;
                    let d_hand = GpuAlloc::zero(&cu, spec.n_kv * 4)?;
                    let d_sel_ids = GpuAlloc::zero(&cu, spec.n_kv * w_blocks * 4)?;
                    let d_sel_cnt = GpuAlloc::zero(&cu, spec.n_kv * 4)?;
                    let d_recent_k = GpuAlloc::zero(&cu, recent_ring * ring_fmt_enum.k_row_bytes(spec.n_kv, spec.head_dim))?;
                    let d_recent_v = GpuAlloc::zero(&cu, recent_ring * ring_fmt_enum.v_row_bytes(spec.n_kv, spec.head_dim))?;
                    let mut bc = BasinLayerCache {
                        blk_size, max_blocks, w_blocks, top_k, index_mode, slab_fmt,
                        ring_fmt: ring_fmt_enum as i32, recent_ring, host_cap_toks, built_blocks: 0,
                        h_kc, h_ks, h_vc, h_vs, nvme, d_idx, d_slab_k, d_slab_v, d_cmap, d_owner, d_hand,
                        d_sel_ids, d_sel_cnt, d_recent_k, d_recent_v,
                    };
                    bc.reset(&cu)?;
                    kvs.push(VisitKv::Basin(bc));
                } else if let Some(ref zr) = zha_refs {
                    let sidx = *zha_slot_map
                        .get(&(il as i32, pass as i32))
                        .ok_or_else(|| format!("ZHAR missing slot ({}, {})", il, pass))?;
                    let csz = zr.chunk_size;
                    let rcnt = zr.refs_per_head;
                    let max_chunks = ((opts.max_context + csz - 1) / csz).clamp(1, 8192);
                    let pool_chunks = opts.zha_pool.min(max_chunks.max(16)).max(16).min(384);
                    let max_sel = opts.zha_max_sel.min(pool_chunks).max(1);
                    let recent_ring = 256 + csz + opts.prefill_batch.clamp(8, 512) + 16;
                    let k_q8_rb = KvFmt::Q8_0.k_row_bytes(spec.n_kv, spec.head_dim);
                    let v_q8_rb = KvFmt::Q8_0.v_row_bytes(spec.n_kv, spec.head_dim);
                    let d_refs = GpuAlloc::from_bytes(&cu, unsafe {
                        std::slice::from_raw_parts(zr.refs[sidx].as_ptr() as *const u8, zr.refs[sidx].len() * 4)
                    })?;
                    let h_lkc = PinnedAlloc::new(&cu, opts.max_context * spec.n_kv * (spec.head_dim / 2))?;
                    let h_lks = PinnedAlloc::new(&cu, opts.max_context * spec.n_kv * 4 * 2)?;
                    let h_lvc = PinnedAlloc::new(&cu, opts.max_context * spec.n_kv * (spec.head_dim / 2))?;
                    let h_lvs = PinnedAlloc::new(&cu, opts.max_context * spec.n_kv * 4 * 2)?;

                    let d_khc = GpuAlloc::zero(&cu, max_chunks * rcnt * spec.n_kv * (spec.head_dim / 2))?;
                    let d_khs = GpuAlloc::zero(&cu, max_chunks * rcnt * spec.n_kv * 4 * 2)?;
                    let d_vhc = GpuAlloc::zero(&cu, max_chunks * rcnt * spec.n_kv * (spec.head_dim / 2))?;
                    let d_vhs = GpuAlloc::zero(&cu, max_chunks * rcnt * spec.n_kv * 4 * 2)?;
                    let d_bhat = GpuAlloc::zero(&cu, max_chunks * rcnt * spec.n_kv * 4)?;
                    let d_pkc = GpuAlloc::zero(&cu, spec.n_kv * pool_chunks * csz * (spec.head_dim / 2))?;
                    let d_pks = GpuAlloc::zero(&cu, spec.n_kv * pool_chunks * csz * 4 * 2)?;
                    let d_pvc = GpuAlloc::zero(&cu, spec.n_kv * pool_chunks * csz * (spec.head_dim / 2))?;
                    let d_pvs = GpuAlloc::zero(&cu, spec.n_kv * pool_chunks * csz * 4 * 2)?;
                    let d_cmap = GpuAlloc::new(&cu, spec.n_kv * max_chunks * 4)?;
                    let d_owner = GpuAlloc::new(&cu, spec.n_kv * pool_chunks * 4)?;
                    let d_hand = GpuAlloc::zero(&cu, spec.n_kv * 4)?;
                    let d_sel_ids = GpuAlloc::zero(&cu, spec.n_kv * max_sel * 4)?;
                    let d_sel_cnt = GpuAlloc::zero(&cu, spec.n_kv * 4)?;
                    let d_recent_k = GpuAlloc::zero(&cu, recent_ring * k_q8_rb)?;
                    let d_recent_v = GpuAlloc::zero(&cu, recent_ring * v_q8_rb)?;

                    let mut zc = ZhaLayerCache {
                        refs_slot_idx: sidx,
                        csz,
                        rcnt,
                        max_chunks,
                        pool_chunks,
                        max_sel,
                        recent_ring,
                        built_chunks: 0,
                        d_refs,
                        h_lkc,
                        h_lks,
                        h_lvc,
                        h_lvs,
                        d_khc,
                        d_khs,
                        d_vhc,
                        d_vhs,
                        d_bhat,
                        d_pkc,
                        d_pks,
                        d_pvc,
                        d_pvs,
                        d_cmap,
                        d_owner,
                        d_hand,
                        d_sel_ids,
                        d_sel_cnt,
                        d_recent_k,
                        d_recent_v,
                    };
                    zc.reset(&cu)?;
                    kvs.push(VisitKv::Zha(zc));
                } else {
                    let cap = opts.max_context;
                    let k_rb = opts.kv_fmt.k_row_bytes(spec.n_kv, spec.head_dim);
                    let v_rb = opts.kv_fmt.v_row_bytes(spec.n_kv, spec.head_dim);
                    kvs.push(VisitKv::FullDense {
                        k: GpuAlloc::zero(&cu, cap * k_rb)?,
                        v: GpuAlloc::zero(&cu, cap * v_rb)?,
                        cap,
                        fmt: opts.kv_fmt,
                        k_rb,
                        v_rb,
                    });
                }
            }

            // Allocate runtime scratch BEFORE expert cache so cu.free_vram() reflects exact budget for experts
            // Pinned expert pool (C++ "pinned expert mirror", engine.cpp:7731): every expert's bytes in
            // pinned RAM in the exact layout a device ring slot uses, so staging becomes a direct PCIe DMA
            // with no CPU copy. Skipped when it does not fit the cap (then the copy path stays in use).
            let mut pinned_pool: Option<PinnedAlloc> = None;
            let mut pinned_stride: Vec<usize> = Vec::new();
            if opts.pinned_experts_mib > 0 && !layers.is_empty() {
                let n_exp_p = spec.n_expert;
                let strides_p: Vec<usize> = layers.iter().map(|l| (l.gu_exp_bytes + l.dn_exp_bytes + 255) & !255).collect();
                let total_p: usize = strides_p.iter().map(|st| st * n_exp_p).sum();
                let cap_p = opts.pinned_experts_mib.saturating_mul(1 << 20);
                if total_p <= cap_p {
                    match PinnedAlloc::new(&cu, total_p) {
                        Ok(pool) => {
                            let base_p = pool.host as usize;
                            let mut jobs_p: Vec<(usize, usize, usize, usize, usize)> = Vec::with_capacity(layers.len() * n_exp_p);
                            let mut off_p = 0usize;
                            for l in layers.iter() {
                                let stp = (l.gu_exp_bytes + l.dn_exp_bytes + 255) & !255;
                                for e in 0..n_exp_p {
                                    jobs_p.push((base_p + off_p, l.gu_host_ptr + e * l.gu_exp_bytes, l.gu_exp_bytes, l.dn_host_ptr + e * l.dn_exp_bytes, l.dn_exp_bytes));
                                    off_p += stp;
                                }
                            }
                            let nt_p = 12usize;
                            std::thread::scope(|sc| {
                                for t in 0..nt_p {
                                    let jobs = &jobs_p;
                                    sc.spawn(move || {
                                        let mut j = t;
                                        while j < jobs.len() {
                                            let (dst, gs, gl, ds, dl) = jobs[j];
                                            unsafe {
                                                std::ptr::copy_nonoverlapping(gs as *const u8, dst as *mut u8, gl);
                                                std::ptr::copy_nonoverlapping(ds as *const u8, (dst + gl) as *mut u8, dl);
                                            }
                                            j += nt_p;
                                        }
                                    });
                                }
                            });
                            eprintln!("[strata8gb] Pinned expert pool: {:.2} GiB in pinned RAM (staging = direct DMA)", total_p as f64 / (1u64 << 30) as f64);
                            pinned_stride = strides_p;
                            pinned_pool = Some(pool);
                        }
                        Err(e) => eprintln!("[strata8gb] Pinned expert pool skipped: {}", e),
                    }
                } else {
                    eprintln!("[strata8gb] Pinned expert pool skipped: needs {:.2} GiB, cap {} MiB", total_p as f64 / (1u64 << 30) as f64, opts.pinned_experts_mib);
                }
            }

            let max_rows = opts.prefill_batch.clamp(8, 2048);
            let stream_bank_exps = 32usize;
            let mut _pf_ev_dma: [*mut c_void; 8] = [ptr::null_mut(); 8];
            let mut _pf_ev_cmp: [*mut c_void; 4] = [ptr::null_mut(); 4];
            unsafe {
                for eev in _pf_ev_dma.iter_mut() { cu.api.ck((cu.api.cu_event_create)(eev, crate::cu::CU_EVENT_DISABLE_TIMING), "pf_pd")?; }
                for eev in _pf_ev_cmp.iter_mut() { cu.api.ck((cu.api.cu_event_create)(eev, crate::cu::CU_EVENT_DISABLE_TIMING), "pf_pc")?; }
            }
            let max_exp_bytes = layers
                .iter()
                .map(|l| (l.gu_exp_bytes + l.dn_exp_bytes + 255) & !255)
                .max()
                .unwrap_or(4_105_984);
            let n_embd = spec.n_embd;
            let n_ff = spec.n_ff;
            let kv_chan = spec.n_kv * spec.head_dim;
            let q_chan = spec.n_head * spec.head_dim;
            let conv_k_floats = (spec.taps - 1) * kv_chan;
            let conv_a_floats = (spec.taps - 1) * n_embd;
            let conv_k_off = 0usize;
            let conv_v_off = conv_k_floats * 4;
            let conv_a_off = conv_v_off + conv_k_floats * 4;
            let conv_f_off = conv_a_off + conv_a_floats * 4;
            let conv_visit_stride_bytes = conv_f_off + conv_a_floats * 4;

            let d_conv_states = GpuAlloc::zero(&cu, visits.len() * conv_visit_stride_bytes)?;
            let d_conv_snap = if opts.draft_model.is_some() {
                Some(GpuAlloc::zero(&cu, 8 * visits.len() * conv_visit_stride_bytes)?)
            } else {
                None
            };

            let mut d_bl = Vec::with_capacity(4);
            for _ in 0..4 {
                d_bl.push(GpuAlloc::zero(&cu, max_rows * n_embd * 4)?);
            }
            let mut d_mix_out = Vec::with_capacity(4);
            let mut d_cur_buf = Vec::with_capacity(4);
            let mut d_ch = Vec::with_capacity(3);
            let mut d_x_norm = Vec::with_capacity(3);
            let mut d_x_q8 = Vec::with_capacity(3);
            for _ in 0..4 {
                d_mix_out.push(GpuAlloc::zero(&cu, max_rows * n_embd * 4)?);
                d_cur_buf.push(GpuAlloc::zero(&cu, max_rows * n_embd * 4)?);
            }
            let q8_cols_max = n_embd.max(q_chan).max(n_ff);
            for _ in 0..3 {
                d_ch.push(GpuAlloc::zero(&cu, max_rows * spec.gate_rank * 4)?);
                d_x_norm.push(GpuAlloc::zero(&cu, max_rows * n_embd * 4)?);
                d_x_q8.push(GpuAlloc::zero(&cu, max_rows * (q8_cols_max / 32) * 36)?);
            }
            let d_msg_s0 = GpuAlloc::zero(&cu, max_rows * n_embd * 4)?;
            let mut d_loop_msg = Vec::with_capacity(4);
            for _ in 0..4 { d_loop_msg.push(GpuAlloc::zero(&cu, max_rows * n_embd * 4)?); }

            // Issue #23: the fused MoE (moe_fused_gu_tc/dn_tc) never touches the pick-sized y buffers -
            // it carries d_pf_x_q8 -> d_moe_situ_q8 -> d_delta through shared memory and registers - and
            // the grouped-MMVQ fallback is chosen per layer by exactly the predicate eval_rows uses as
            // fx_ok (IQ3_S/Q5_0/IQ4_NL experts and dims divisible by 256/128/64). Decode (rows <= 8) is
            // then the only user left and it indexes rows*n_used <= 64 picks, so both buffers shrink
            // from max_rows*n_used (288 MiB at 2048) to 8*n_used (1.1 MiB); on a model where any layer
            // has to fall back they keep their old max_rows size, which is what rc/off index them with.
            let fx_ty = |t: i32| t == 21 || t == 6 || t == 20;
            let pf_all_fused = n_embd % 256 == 0
                && n_embd % 128 == 0
                && n_ff % 64 == 0
                && layers.iter().all(|lw| fx_ty(lw.gu_ty as i32) && fx_ty(lw.dn_ty as i32));
            let pf_pick_rows = if pf_all_fused { 8 } else { max_rows };

            let scratch = EngineScratch {
                max_rows,
                d_ids: GpuAlloc::zero(&cu, max_rows * 4)?,
                d_r: GpuAlloc::zero(&cu, max_rows * n_embd * 4)?,
                d_bl,
                d_bank: GpuAlloc::zero(&cu, max_rows * n_embd * 4)?,
                d_mix_out,
                d_msg_s0,
                d_loop_msg,
                d_cur_buf,
                d_ch,
                d_x_norm,
                d_x_q8,
                d_q: GpuAlloc::zero(&cu, max_rows * q_chan * 4)?,
                d_k: GpuAlloc::zero(&cu, max_rows * kv_chan * 4)?,
                d_v: GpuAlloc::zero(&cu, max_rows * kv_chan * 4)?,
                d_kraw: GpuAlloc::zero(&cu, max_rows * kv_chan * 4)?,
                d_vraw: GpuAlloc::zero(&cu, max_rows * kv_chan * 4)?,
                d_kdyn: GpuAlloc::zero(&cu, max_rows * spec.n_kv * spec.taps * 4)?,
                d_vdyn: GpuAlloc::zero(&cu, max_rows * spec.n_kv * spec.taps * 4)?,
                d_gate: GpuAlloc::zero(&cu, max_rows * q_chan * 4)?,
                d_rel: GpuAlloc::zero(&cu, max_rows * spec.n_head * spec.n_rel * 4)?,
                d_sink: GpuAlloc::zero(&cu, max_rows * spec.n_head * 4)?,
                d_attn_o: GpuAlloc::zero(&cu, max_rows * q_chan * 4)?,
                d_delta: GpuAlloc::zero(&cu, max_rows * n_embd * 4)?,
                d_r_logits: GpuAlloc::zero(&cu, max_rows * spec.n_expert * 4)?,
                d_moe_ids: GpuAlloc::zero(&cu, max_rows * spec.n_used * 4)?,
                d_moe_w: GpuAlloc::zero(&cu, max_rows * spec.n_used * 4)?,
                d_moe_groups: GpuAlloc::zero(&cu, 24576)?,
                d_moe_gu_y: GpuAlloc::zero(&cu, pf_pick_rows * spec.n_used * (2 * n_ff) * 4)?,
                d_moe_situ_q8: GpuAlloc::zero(&cu, max_rows * spec.n_used * (n_ff / 32) * 36)?,
                d_moe_dn_y: GpuAlloc::zero(&cu, pf_pick_rows * spec.n_used * n_embd * 4)?,
                d_logits: GpuAlloc::zero(&cu, 8 * spec.n_vocab * 4)?,
                d_argmax: GpuAlloc::zero(&cu, 8 * 4)?,
                target_topk: if opts.draft_model.is_some() {
                    Some(TargetTopK::new(&cu, max_rows, spec.n_unpadded, 32)?)
                } else {
                    None
                },
                d_conv_states,
                d_conv_snap,
                conv_visit_stride_bytes,
                conv_k_off,
                conv_v_off,
                conv_a_off,
                conv_f_off,
                d_taps_tmp: if opts.draft_model.is_some() {
                    Some([
                        GpuAlloc::zero(&cu, max_rows * n_embd * 4)?,
                        GpuAlloc::zero(&cu, max_rows * n_embd * 4)?,
                        GpuAlloc::zero(&cu, max_rows * n_embd * 4)?,
                    ])
                } else {
                    None
                },
                d_taps_all: if opts.draft_model.is_some() {
                    Some(GpuAlloc::zero(&cu, max_rows * 4 * n_embd * 4)?)
                } else {
                    None
                },
                d_zha_score: if zha_enabled {
                    let mc = ((opts.max_context + 63) / 64).clamp(1, 8192);
                    Some(GpuAlloc::zero(&cu, 8 * spec.n_head * mc * 4)?)
                } else { None },
                d_zha_rstar: if zha_enabled {
                    let mc = ((opts.max_context + 63) / 64).clamp(1, 8192);
                    Some(GpuAlloc::zero(&cu, 8 * spec.n_head * mc)?)
                } else { None },
                d_zha_sel_mask: if zha_enabled {
                    let mc = ((opts.max_context + 63) / 64).clamp(1, 8192);
                    Some(GpuAlloc::zero(&cu, spec.n_kv * mc)?)
                } else { None },
                d_zha_tail_part: if zha_enabled {
                    Some(GpuAlloc::zero(&cu, 8 * spec.n_head * (spec.head_dim + 2) * 4)?)
                } else { None },
                d_basin_scores: if opts.use_basin {
                    let mb = ((opts.max_context + 63) / 64).clamp(1, 16384);
                    Some(GpuAlloc::zero(&cu, spec.n_kv * mb * 4)?)
                } else { None },
                d_w_f16: GpuAlloc::zero(&cu, 3072 * 2304 * 2)?,
                d_x_f16: GpuAlloc::zero(&cu, max_rows * 3072 * 2)?,
                d_stream_exp: [
                    GpuAlloc::zero(&cu, stream_bank_exps * max_exp_bytes)?,
                    GpuAlloc::zero(&cu, stream_bank_exps * max_exp_bytes)?,
                    GpuAlloc::zero(&cu, stream_bank_exps * max_exp_bytes)?,
                    GpuAlloc::zero(&cu, stream_bank_exps * max_exp_bytes)?,
                ],
                h_stream_pin: [
                    PinnedAlloc::new(&cu, stream_bank_exps * max_exp_bytes)?,
                    PinnedAlloc::new(&cu, stream_bank_exps * max_exp_bytes)?,
                    PinnedAlloc::new(&cu, stream_bank_exps * max_exp_bytes)?,
                    PinnedAlloc::new(&cu, stream_bank_exps * max_exp_bytes)?,
                    PinnedAlloc::new(&cu, stream_bank_exps * max_exp_bytes)?,
                    PinnedAlloc::new(&cu, stream_bank_exps * max_exp_bytes)?,
                    PinnedAlloc::new(&cu, stream_bank_exps * max_exp_bytes)?,
                    PinnedAlloc::new(&cu, stream_bank_exps * max_exp_bytes)?,
                ],
                h_fill_flags: PinnedAlloc::new(&cu, 64)?,
                stager_rec: [StagerRec::new(), StagerRec::new()],
                stager_last_seq: 0,
                pinned_pool,
                pinned_stride,
                pf_ev_dma: [_pf_ev_dma[0] as usize, _pf_ev_dma[1] as usize, _pf_ev_dma[2] as usize, _pf_ev_dma[3] as usize,
                    _pf_ev_dma[4] as usize, _pf_ev_dma[5] as usize, _pf_ev_dma[6] as usize, _pf_ev_dma[7] as usize],
                pf_ev_cmp: [_pf_ev_cmp[0] as usize, _pf_ev_cmp[1] as usize, _pf_ev_cmp[2] as usize, _pf_ev_cmp[3] as usize],
                pf_win_seq: 0,
                stream_bank_exps,
                d_eid_ids: GpuAlloc::zero(&cu, max_rows * spec.n_used * 4)?,
                d_pf_x_q8: GpuAlloc::zero(&cu, max_rows * spec.n_used * ((n_embd / 32) * 36))?,
                d_pf_eid: GpuAlloc::zero(&cu, max_rows * spec.n_used * 4)?,
                // issue #10 pack scratch: [cnt[n_expert] | off[n_expert] | hdr(2) | pad(2)] int32s
                d_pf_sort: GpuAlloc::zero(&cu, (2 * spec.n_expert + 4) * 4)?,
                h_pf_hdr: PinnedAlloc::new(&cu, 8)?,
                d_bank_gu: GpuAlloc::zero(&cu, stream_bank_exps * 8)?,
                d_bank_dn: GpuAlloc::zero(&cu, stream_bank_exps * 8)?,
                d_pf_rows: GpuAlloc::zero(&cu, max_rows * spec.n_used * 4)?,
                d_pf_wts: GpuAlloc::zero(&cu, max_rows * spec.n_used * 4)?,
                h_pf_ids: PinnedAlloc::new(&cu, max_rows * spec.n_used * 4)?,
                ph_evs: Vec::new(),
            };

            let df2 = if let Some(ref dp) = opts.draft_model {
                Some(Dflash2Drafter::load(&cu, &kernels, dp, spec.n_unpadded, spec.n_vocab)?)
            } else {
                None
            };
            let moe = HybridMoECache::new(&cu, &spec, &layers, &opts)?;
            let sessions = KvSessionStore::new(&opts);
            let kv_vram: usize = kvs.iter().map(|kv| kv.vram_bytes()).sum();
            let kv_host: usize = kvs.iter().map(|kv| kv.host_bytes()).sum();
            let df2_info = df2
                .as_ref()
                .map(|d| format!(" | DF2={:.1} MiB VRAM", d.vram_bytes as f64 / (1u64 << 20) as f64))
                .unwrap_or_default();

            eprintln!(
                "[strata8gb] Loaded Inkling 2 Mini in {:.1} ms | KV={} ({:.1} MiB VRAM, {:.1} MiB ZHA RAM, ctx={}){} | MoE GPU={}/{} slots ({:.1} MiB free VRAM remaining)",
                t0.elapsed().as_secs_f64() * 1000.0,
                opts.kv_fmt.name(),
                kv_vram as f64 / (1u64 << 20) as f64,
                kv_host as f64 / (1u64 << 20) as f64,
                opts.max_context,
                df2_info,
                moe.assigned_slots,
                spec.n_layer * spec.n_expert,
                cu.free_vram() as f64 / (1u64 << 20) as f64
            );

            let prof_events = if opts.profile {
                let mut qt = String::new();
                for (i, lw) in layers.iter().enumerate() {
                    if i > 0 { qt.push(' '); }
                    qt.push_str(&format!("L{}:{}/{}(g={})", i, lw.gu_ty.name(), lw.dn_ty.name(), moe.layer_gpu_count[i]));
                }
                eprintln!("[strata8gb] --profile layers: {}", qt);
                Some(TimingEvents::new(&cu, visits.len() * 6 + 2)?)
            } else {
                None
            };
            Ok(Self {
                cu,
                kernels,
                gguf,
                spec,
                opts,
                visits,
                tok_embd,
                tok_embd_norm,
                output_res_query,
                output_norm,
                output_w,
                layers,
                kvs,
                moe,
                df2,
                scratch,
                sessions,
                pos: 0,
                last_row_idx: 0,
                zha_enabled,
                last_eval_ms: 0.0,
                prof_events,
                prof_active: false,
                prof: ProfileStats::default(),
            })
        }

        pub fn reset(&mut self) -> Result<(), String> {
            self.cu.bind()?;
            self.cu.memset_zero_async(self.scratch.d_conv_states.ptr, self.scratch.d_conv_states.bytes, self.cu.st_main)?;
            self.cu.sync()?;
            for kv in &mut self.kvs {
                match kv {
                    VisitKv::Zha(z) => z.reset(&self.cu)?,
                    VisitKv::Basin(b) => b.reset(&self.cu)?,
                    _ => {}
                }
            }
            if let Some(ref mut d) = self.df2 {
                d.reset();
            }
            self.pos = 0;
            self.last_row_idx = 0;
            Ok(())
        }

        pub fn kv_stats(&self) -> (usize, usize) {
            let vram: usize = self.kvs.iter().map(|kv| kv.vram_bytes()).sum();
            let host: usize = self.kvs.iter().map(|kv| kv.host_bytes()).sum();
            (vram, host)
        }

        pub fn print_profile(&self) {
            let n = self.prof.decode_tokens.max(1) as f64;
            let p = &self.prof;
            let bp = &self.moe.prof;
            let cpu_tot = bp.total_us.load(AtomicOrd::Relaxed) as f64 / 1000.0;
            let cpu_gu = bp.gu_us.load(AtomicOrd::Relaxed) as f64 / 1000.0;
            let cpu_q = bp.quant_us.load(AtomicOrd::Relaxed) as f64 / 1000.0;
            let cpu_dn = bp.dn_us.load(AtomicOrd::Relaxed) as f64 / 1000.0;
            let rings = bp.rings.load(AtomicOrd::Relaxed);
            let jobs = bp.jobs.load(AtomicOrd::Relaxed);
            let uniq = bp.unique_experts.load(AtomicOrd::Relaxed);
            let gpu_sum = p.attn_proj_ms + p.attn_kern_ms + p.moe_gpu_ms + p.bell_wait_ms + p.post_conv_ms + p.logits_ms;
            if p.pf_tokens > 0 {
                let pf_other = (p.pf_wall_ms - p.pf_route_pack_ms - p.pf_res_moe_ms - p.pf_miss_copy_ms - p.pf_miss_dma_cmp_ms - p.pf_df2_feed_ms - p.pf_swap_ms).max(0.0);
                eprintln!("\n=== strata8gb --profile PREFILL ({} tok, {} chunks, batch={}, cublas={}) ===",
                    p.pf_tokens, p.pf_chunks, self.scratch.max_rows, !self.cu.cublas.is_null());
                eprintln!("  Prefill total     : {:7.1} ms ({:.1} tok/s)", p.pf_wall_ms, 1000.0 * p.pf_tokens as f64 / p.pf_wall_ms.max(1e-6));
                eprintln!("    dense+attn+conv : {:7.1} ms | route+pack: {:6.1} ms", pf_other, p.pf_route_pack_ms);
                if let Some(pe) = &self.prof_events {
                    let mut span = 0.0f64;
                    for v in 0..self.visits.len() {
                        let a = pe.evs[v * 6 + 4];
                        let b = pe.evs[v * 6 + 5];
                        span += self.cu.elapsed_ms(a, b) as f64;
                    }
                    eprintln!("    moe_span (GPU)  : {:7.1} ms over {} visits | route+pack minus moe_span = {:.1} ms (barrier drain + host)", span, self.visits.len(), (p.pf_route_pack_ms - span).max(0.0));
                    let mut dspan = 0.0f64;
                    for v in 0..self.visits.len() {
                        let a = pe.evs[v * 6 + 3];
                        let b = pe.evs[v * 6 + 4];
                        dspan += self.cu.elapsed_ms(a, b) as f64;
                    }
                    eprintln!("    dense_span(GPU) : {:7.1} ms over {} visits (visit start -> pack sync return)", dspan, self.visits.len());
                    eprintln!("    stager: fenced-wait {:.1} ms | fill-batch-wait {:.1} ms | staged {:.2} GB", STG_FENCE_NS.load(AtomicOrd::Relaxed) as f64 / 1e6, STG_FILLWAIT_NS.load(AtomicOrd::Relaxed) as f64 / 1e6, STG_BYTES.load(AtomicOrd::Relaxed) as f64 / 1e9);
                    eprintln!("    stager: direct-DMA wait {:.1} ms", STG_DDMA_NS.load(AtomicOrd::Relaxed) as f64 / 1e6);
                }
                eprintln!("    res_moe (GPU)   : {:7.1} ms | miss_copy (11T): {:6.1} ms | miss_dma+TC: {:6.1} ms",
                    p.pf_res_moe_ms, p.pf_miss_copy_ms, p.pf_miss_dma_cmp_ms);
                eprintln!("    df2_feed        : {:7.1} ms | post_swaps: {:6.1} ms", p.pf_df2_feed_ms, p.pf_swap_ms);
            }
            eprintln!("\n=== strata8gb --profile DECODE ({} decode tokens, {} eval_rows calls) ===", p.decode_tokens, p.eval_calls);
            eprintln!("  Total decode wall : {:7.2} ms/tok ({:.2} tok/s)", p.decode_wall_ms / n, 1000.0 * n / p.decode_wall_ms.max(1e-6));
            eprintln!("  eval_rows wall    : {:7.2} ms/tok (GPU event sum {:6.2} ms/tok)", p.eval_wall_ms / n, gpu_sum / n);
            eprintln!("    attn_proj+mix   : {:7.2} ms/tok", p.attn_proj_ms / n);
            eprintln!("    attn_kernel     : {:7.2} ms/tok", p.attn_kern_ms / n);
            eprintln!("    moe_gpu         : {:7.2} ms/tok", p.moe_gpu_ms / n);
            eprintln!("    bell_wait (GPU) : {:7.2} ms/tok  <-- unoverlapped CPU stall on GPU", p.bell_wait_ms / n);
            eprintln!("    post_conv+loop  : {:7.2} ms/tok", p.post_conv_ms / n);
            eprintln!("    logits+argmax   : {:7.2} ms/tok", p.logits_ms / n);
            eprintln!("  CPU Bell MoE wall : {:7.2} ms/tok (gu={:.2}, quant={:.2}, dn={:.2}) | rings={} jobs={} uniq={} (batch {:.2}x)",
                cpu_tot / n, cpu_gu / n, cpu_q / n, cpu_dn / n, rings, jobs, uniq,
                if uniq > 0 { jobs as f64 / uniq as f64 } else { 1.0 });
            eprintln!("  Drafter (DF2)     : {:7.2} ms/tok (draft={:.2}, feed={:.2}, rewind={:.2})",
                (p.draft_ms + p.df2_feed_ms + p.rewind_ms) / n, p.draft_ms / n, p.df2_feed_ms / n, p.rewind_ms / n);
            eprintln!("  Host sample/swap  : {:7.2} ms/tok (sample={:.2}, swaps={:.2})",
                (p.sample_ms + p.swap_ms) / n, p.sample_ms / n, p.swap_ms / n);
        }

        pub fn capture_checkpoint(&self, pos: usize) -> Result<Checkpoint, String> {
            let mut conv_states = vec![0u8; self.scratch.d_conv_states.bytes];
            self.cu.dtoh(&mut conv_states, self.scratch.d_conv_states.ptr)?;
            let mut swa_k = Vec::new();
            let mut swa_v = Vec::new();
            let mut zha_rec_k = Vec::new();
            let mut zha_rec_v = Vec::new();
            let zk_rb = KvFmt::Q8_0.k_row_bytes(self.spec.n_kv, self.spec.head_dim);
            let zv_rb = KvFmt::Q8_0.v_row_bytes(self.spec.n_kv, self.spec.head_dim);
            for kv in &self.kvs {
                match kv {
                    VisitKv::Swa { k, v, ring, k_rb, v_rb, .. } => {
                        let lo = pos.saturating_sub(self.spec.swa);
                        let cnt = pos - lo;
                        let mut ks = vec![0u8; cnt * k_rb];
                        let mut vs = vec![0u8; cnt * v_rb];
                        if cnt > 0 {
                            let s0 = lo % *ring;
                            let n1 = cnt.min(*ring - s0);
                            let n2 = cnt - n1;
                            self.cu.dtoh_async(&mut ks[..n1 * k_rb], k.ptr + (s0 * k_rb) as u64, self.cu.st_main)?;
                            self.cu.dtoh_async(&mut vs[..n1 * v_rb], v.ptr + (s0 * v_rb) as u64, self.cu.st_main)?;
                            if n2 > 0 {
                                self.cu.dtoh_async(&mut ks[n1 * k_rb..], k.ptr, self.cu.st_main)?;
                                self.cu.dtoh_async(&mut vs[n1 * v_rb..], v.ptr, self.cu.st_main)?;
                            }
                        }
                        swa_k.push(ks);
                        swa_v.push(vs);
                    }
                    VisitKv::Zha(z) => {
                        let lo = (pos.saturating_sub(256) / z.csz) * z.csz;
                        let cnt = pos - lo;
                        let mut ks = vec![0u8; cnt * zk_rb];
                        let mut vs = vec![0u8; cnt * zv_rb];
                        if cnt > 0 {
                            let s0 = lo % z.recent_ring;
                            let n1 = cnt.min(z.recent_ring - s0);
                            let n2 = cnt - n1;
                            self.cu.dtoh_async(&mut ks[..n1 * zk_rb], z.d_recent_k.ptr + (s0 * zk_rb) as u64, self.cu.st_main)?;
                            self.cu.dtoh_async(&mut vs[..n1 * zv_rb], z.d_recent_v.ptr + (s0 * zv_rb) as u64, self.cu.st_main)?;
                            if n2 > 0 {
                                self.cu.dtoh_async(&mut ks[n1 * zk_rb..], z.d_recent_k.ptr, self.cu.st_main)?;
                                self.cu.dtoh_async(&mut vs[n1 * zv_rb..], z.d_recent_v.ptr, self.cu.st_main)?;
                            }
                        }
                        zha_rec_k.push(ks);
                        zha_rec_v.push(vs);
                    }
                    VisitKv::Basin(b) => {
                        let lo = (pos.saturating_sub(256) / b.blk_size) * b.blk_size;
                        let cnt = pos - lo;
                        let bk_rb = if b.ring_fmt == 4 { KvFmt::Q4_0.k_row_bytes(self.spec.n_kv, self.spec.head_dim) } else { zk_rb };
                        let bv_rb = if b.ring_fmt == 4 || b.ring_fmt == 3 { KvFmt::Q4_0.v_row_bytes(self.spec.n_kv, self.spec.head_dim) } else { zv_rb };
                        let mut ks = vec![0u8; cnt * bk_rb];
                        let mut vs = vec![0u8; cnt * bv_rb];
                        if cnt > 0 {
                            let s0 = lo % b.recent_ring;
                            let n1 = cnt.min(b.recent_ring - s0);
                            let n2 = cnt - n1;
                            self.cu.dtoh_async(&mut ks[..n1 * bk_rb], b.d_recent_k.ptr + (s0 * bk_rb) as u64, self.cu.st_main)?;
                            self.cu.dtoh_async(&mut vs[..n1 * bv_rb], b.d_recent_v.ptr + (s0 * bv_rb) as u64, self.cu.st_main)?;
                            if n2 > 0 {
                                self.cu.dtoh_async(&mut ks[n1 * bk_rb..], b.d_recent_k.ptr, self.cu.st_main)?;
                                self.cu.dtoh_async(&mut vs[n1 * bv_rb..], b.d_recent_v.ptr, self.cu.st_main)?;
                            }
                        }
                        zha_rec_k.push(ks);
                        zha_rec_v.push(vs);
                    }
                    VisitKv::FullDense { .. } => {}
                }
            }
            self.cu.sync()?;
            let df2_kv = self.df2.as_ref().and_then(|d| d.pack_tail_log(pos));
            Ok(Checkpoint {
                pos, conv_states, swa_k, swa_v, zha_rec_k, zha_rec_v, df2_kv,
                last_logits: None, last_argmax: None,
            })
        }

        pub fn capture_prompt_checkpoint(&self, pos: usize) -> Result<Checkpoint, String> {
            let mut ck = self.capture_checkpoint(pos)?;
            ck.last_logits = Some(self.download_last_logits(self.last_row_idx)?);
            ck.last_argmax = Some(self.last_argmax()?);
            Ok(ck)
        }

        pub fn restore_checkpoint(&mut self, ckpt: &Checkpoint) -> Result<(), String> {
            let pos = ckpt.pos;
            self.cu.htod(self.scratch.d_conv_states.ptr, &ckpt.conv_states)?;
            let mut si = 0usize;
            let mut zi = 0usize;
            let zk_rb = KvFmt::Q8_0.k_row_bytes(self.spec.n_kv, self.spec.head_dim);
            let zv_rb = KvFmt::Q8_0.v_row_bytes(self.spec.n_kv, self.spec.head_dim);
            for kv in &mut self.kvs {
                match kv {
                    VisitKv::Swa { k, v, ring, k_rb, v_rb, .. } => {
                        let lo = pos.saturating_sub(self.spec.swa);
                        let cnt = pos - lo;
                        let ks = &ckpt.swa_k[si];
                        let vs = &ckpt.swa_v[si];
                        if cnt > 0 {
                            let s0 = lo % *ring;
                            let n1 = cnt.min(*ring - s0);
                            let n2 = cnt - n1;
                            self.cu.htod_async(k.ptr + (s0 * *k_rb) as u64, &ks[..n1 * *k_rb], self.cu.st_main)?;
                            self.cu.htod_async(v.ptr + (s0 * *v_rb) as u64, &vs[..n1 * *v_rb], self.cu.st_main)?;
                            if n2 > 0 {
                                self.cu.htod_async(k.ptr, &ks[n1 * *k_rb..], self.cu.st_main)?;
                                self.cu.htod_async(v.ptr, &vs[n1 * *v_rb..], self.cu.st_main)?;
                            }
                        }
                        si += 1;
                    }
                    VisitKv::Zha(z) => {
                        z.evict_from(&self.cu, &self.kernels, pos, self.spec.n_kv)?;
                        if zi < ckpt.zha_rec_k.len() {
                            let lo = (pos.saturating_sub(256) / z.csz) * z.csz;
                            let cnt = pos - lo;
                            let ks = &ckpt.zha_rec_k[zi];
                            let vs = &ckpt.zha_rec_v[zi];
                            if cnt > 0 {
                                let s0 = lo % z.recent_ring;
                                let n1 = cnt.min(z.recent_ring - s0);
                                let n2 = cnt - n1;
                                self.cu.htod_async(z.d_recent_k.ptr + (s0 * zk_rb) as u64, &ks[..n1 * zk_rb], self.cu.st_main)?;
                                self.cu.htod_async(z.d_recent_v.ptr + (s0 * zv_rb) as u64, &vs[..n1 * zv_rb], self.cu.st_main)?;
                                if n2 > 0 {
                                    self.cu.htod_async(z.d_recent_k.ptr, &ks[n1 * zk_rb..], self.cu.st_main)?;
                                    self.cu.htod_async(z.d_recent_v.ptr, &vs[n1 * zv_rb..], self.cu.st_main)?;
                                }
                            }
                        }
                        zi += 1;
                    }
                    VisitKv::Basin(b) => {
                        b.evict_from(&self.cu, &self.kernels, pos, self.spec.n_kv)?;
                        if zi < ckpt.zha_rec_k.len() {
                            let lo = (pos.saturating_sub(256) / b.blk_size) * b.blk_size;
                            let cnt = pos - lo;
                            let bk_rb = if b.ring_fmt == 4 { KvFmt::Q4_0.k_row_bytes(self.spec.n_kv, self.spec.head_dim) } else { zk_rb };
                            let bv_rb = if b.ring_fmt == 4 || b.ring_fmt == 3 { KvFmt::Q4_0.v_row_bytes(self.spec.n_kv, self.spec.head_dim) } else { zv_rb };
                            let (ks, vs) = (&ckpt.zha_rec_k[zi], &ckpt.zha_rec_v[zi]);
                            if cnt > 0 && ks.len() == cnt * bk_rb {
                                let s0 = lo % b.recent_ring;
                                let n1 = cnt.min(b.recent_ring - s0);
                                let n2 = cnt - n1;
                                self.cu.htod_async(b.d_recent_k.ptr + (s0 * bk_rb) as u64, &ks[..n1 * bk_rb], self.cu.st_main)?;
                                self.cu.htod_async(b.d_recent_v.ptr + (s0 * bv_rb) as u64, &vs[..n1 * bv_rb], self.cu.st_main)?;
                                if n2 > 0 {
                                    self.cu.htod_async(b.d_recent_k.ptr, &ks[n1 * bk_rb..], self.cu.st_main)?;
                                    self.cu.htod_async(b.d_recent_v.ptr, &vs[n1 * bv_rb..], self.cu.st_main)?;
                                }
                            }
                        }
                        zi += 1;
                    }
                    VisitKv::FullDense { .. } => {}
                }
            }
            self.cu.sync()?;
            if let Some(ref mut d) = self.df2 {
                d.restore_tail_log(ckpt.df2_kv.as_deref(), pos);
            }
            if let Some(ref lg) = ckpt.last_logits {
                self.cu.htod(self.scratch.d_logits.ptr, unsafe {
                    std::slice::from_raw_parts(lg.as_ptr() as *const u8, lg.len() * 4)
                })?;
                let am = ckpt.last_argmax.unwrap_or(0);
                self.cu.htod(self.scratch.d_argmax.ptr, &am.to_le_bytes())?;
                self.last_row_idx = 0;
            }
            self.pos = pos;
            Ok(())
        }

        pub fn park_current(&mut self, tokens: &[i32]) -> Result<(), String> {
            if tokens.len() < 16 || self.sessions.max_park_bytes == 0 {
                return Ok(());
            }
            let pos = self.pos;
            let ckpt = if let Some(last) = self.sessions.active_ckpts.last() {
                if last.pos == pos {
                    last.clone()
                } else {
                    self.capture_checkpoint(pos)?
                }
            } else {
                self.capture_checkpoint(pos)?
            };
            let mut full_k = Vec::new();
            let mut full_v = Vec::new();
            let mut bytes = ckpt.conv_states.len()
                + ckpt.swa_k.iter().map(|x| x.len()).sum::<usize>()
                + ckpt.swa_v.iter().map(|x| x.len()).sum::<usize>()
                + ckpt.zha_rec_k.iter().map(|x| x.len()).sum::<usize>()
                + ckpt.zha_rec_v.iter().map(|x| x.len()).sum::<usize>()
                + ckpt.df2_kv.as_ref().map(|x| x.len()).unwrap_or(0);
            for kv in &self.kvs {
                match kv {
                    VisitKv::FullDense { k, v, k_rb, v_rb, .. } => {
                        let mut fk = vec![0u8; ckpt.pos * k_rb];
                        let mut fv = vec![0u8; ckpt.pos * v_rb];
                        self.cu.dtoh(&mut fk, k.ptr)?;
                        self.cu.dtoh(&mut fv, v.ptr)?;
                        bytes += fk.len() + fv.len();
                        full_k.push(fk);
                        full_v.push(fv);
                    }
                    VisitKv::Zha(z) => {
                        let cb = ckpt.pos * self.spec.n_kv * (self.spec.head_dim / 2);
                        let sb = ckpt.pos * self.spec.n_kv * 4 * 2;
                        let mut fk = vec![0u8; cb + sb];
                        let mut fv = vec![0u8; cb + sb];
                        fk[..cb].copy_from_slice(&z.h_lkc.as_slice()[..cb]);
                        fk[cb..].copy_from_slice(&z.h_lks.as_slice()[..sb]);
                        fv[..cb].copy_from_slice(&z.h_lvc.as_slice()[..cb]);
                        fv[cb..].copy_from_slice(&z.h_lvs.as_slice()[..sb]);
                        bytes += fk.len() + fv.len();
                        full_k.push(fk);
                        full_v.push(fv);
                    }
                    _ => {}
                }
            }
            self.sessions.clock += 1;
            let stamp = self.sessions.clock;
            while self.sessions.parked.iter().map(|p| p.bytes).sum::<usize>() + bytes > self.sessions.max_park_bytes
                && !self.sessions.parked.is_empty()
            {
                if let Some((min_idx, _)) = self.sessions.parked.iter().enumerate().min_by_key(|(_, p)| p.last_used) {
                    self.sessions.parked.remove(min_idx);
                }
            }
            if bytes <= self.sessions.max_park_bytes {
                let mut ckpts = self.sessions.active_ckpts.clone();
                if ckpts.last().map(|c| c.pos) != Some(ckpt.pos) {
                    ckpts.push(ckpt.clone());
                }
                self.sessions.parked.push(ParkedSession {
                    tokens: tokens[..ckpt.pos].to_vec(),
                    ckpts,
                    full_k,
                    full_v,
                    last_used: stamp,
                    bytes,
                });
            }
            Ok(())
        }

        pub fn unpark_session(&mut self, idx: usize, target_pos: usize) -> Result<usize, String> {
            let mut sess = self.sessions.parked.remove(idx);
            self.sessions.clock += 1;
            sess.last_used = self.sessions.clock;
            let chosen_ck = sess
                .ckpts
                .iter()
                .rfind(|c| c.pos <= target_pos)
                .or_else(|| sess.ckpts.last())
                .ok_or("Parked session missing checkpoint")?
                .clone();
            let pos = chosen_ck.pos;
            let full_pos = sess.tokens.len();
            let n_kv = self.spec.n_kv;
            let hd = self.spec.head_dim;
            let mut fi = 0usize;
            for kv in &mut self.kvs {
                match kv {
                    VisitKv::FullDense { k, v, k_rb, v_rb, .. } => {
                        self.cu.htod(k.ptr, &sess.full_k[fi][..pos * *k_rb])?;
                        self.cu.htod(v.ptr, &sess.full_v[fi][..pos * *v_rb])?;
                        fi += 1;
                    }
                    VisitKv::Zha(z) => {
                        let cb_full = full_pos * n_kv * (hd / 2);
                        let cb = pos * n_kv * (hd / 2);
                        let sb = pos * n_kv * 4 * 2;
                        z.h_lkc.as_mut_slice()[..cb].copy_from_slice(&sess.full_k[fi][..cb]);
                        z.h_lks.as_mut_slice()[..sb].copy_from_slice(&sess.full_k[fi][cb_full..cb_full + sb]);
                        z.h_lvc.as_mut_slice()[..cb].copy_from_slice(&sess.full_v[fi][..cb]);
                        z.h_lvs.as_mut_slice()[..sb].copy_from_slice(&sess.full_v[fi][cb_full..cb_full + sb]);
                        z.reset(&self.cu)?;
                        let n_chunks = pos / z.csz;
                        if n_chunks > 0 {
                            let (mut plkc, mut plks, mut plvc, mut plvs, mut pre, mut pkhc, mut pkhs, mut pvhc, mut pvhs, mut pbh) =
                                (z.h_lkc.dev, z.h_lks.dev, z.h_lvc.dev, z.h_lvs.dev, z.d_refs.ptr, z.d_khc.ptr, z.d_khs.ptr, z.d_vhc.ptr, z.d_vhs.ptr, z.d_bhat.ptr);
                            let (mut nkv_i, mut hd_i, mut c_i, mut r_i, mut c0_i, mut nc_i, mut mc_i) =
                                (n_kv as i32, hd as i32, z.csz as i32, z.rcnt as i32, 0i32, n_chunks as i32, z.max_chunks as i32);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.zha_build_chunk,
                                (n_chunks as u32, n_kv as u32, 1),
                                (128, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [
                                    cptr(&mut plkc), cptr(&mut plks), cptr(&mut plvc), cptr(&mut plvs), cptr(&mut pre),
                                    cptr(&mut pkhc), cptr(&mut pkhs), cptr(&mut pvhc), cptr(&mut pvhs), cptr(&mut pbh),
                                    cptr(&mut nkv_i), cptr(&mut hd_i), cptr(&mut c_i), cptr(&mut r_i), cptr(&mut c0_i), cptr(&mut nc_i), cptr(&mut mc_i),
                                ],
                            )?;
                            z.built_chunks = n_chunks;
                        }
                        fi += 1;
                    }
                    _ => {}
                }
            }
            self.restore_checkpoint(&chosen_ck)?;
            self.sessions.active_tokens = sess.tokens[..pos].to_vec();
            self.sessions.active_ckpts = sess.ckpts.into_iter().filter(|c| c.pos <= pos).collect();
            Ok(pos)
        }

        pub fn resume_prefix(&mut self, prompt: &[i32]) -> Result<usize, String> {
            if !self.opts.session_reuse || prompt.len() < 2 {
                self.reset()?;
                self.sessions.active_tokens.clear();
                self.sessions.active_ckpts.clear();
                return Ok(0);
            }
            let full_len = prompt.len();
            let max_match = full_len - 1;
            let act_full = KvSessionStore::common_prefix(&self.sessions.active_tokens, prompt);
            let act_common = act_full.min(max_match);

            // 1) Exact prompt match in active session: restore prompt-end checkpoint with saved logits (0 recompute!)
            if act_full == full_len {
                if let Some(exact_ck) = self.sessions.active_ckpts.iter().find(|c| c.pos == full_len && c.last_logits.is_some()).cloned() {
                    self.restore_checkpoint(&exact_ck)?;
                    self.sessions.active_tokens.truncate(full_len);
                    self.sessions.active_ckpts.retain(|c| c.pos <= full_len);
                    self.sessions.prefix_hits += 1;
                    self.sessions.prefix_tokens_saved += full_len;
                    return Ok(full_len);
                }
            }
            // 2) Active session extends strictly into the new prompt (multi-turn continuation)
            if act_common > 0 && act_common == self.pos {
                self.sessions.prefix_hits += 1;
                self.sessions.prefix_tokens_saved += act_common;
                return Ok(act_common);
            }
            // 3) Best active checkpoint <= act_common vs best parked checkpoint (including exact full_len with saved logits)
            let act_ck = if act_common > 0 {
                self.sessions.active_ckpts.iter().rfind(|c| c.pos <= act_common).cloned()
            } else {
                None
            };
            let act_ck_len = act_ck.as_ref().map(|c| c.pos).unwrap_or(0);

            let mut best_park: Option<(usize, usize)> = None;
            for (i, ps) in self.sessions.parked.iter().enumerate() {
                let c_full = KvSessionStore::common_prefix(&ps.tokens, prompt);
                if c_full == full_len {
                    if ps.ckpts.iter().any(|ck| ck.pos == full_len && ck.last_logits.is_some()) {
                        best_park = Some((i, full_len));
                        break;
                    }
                }
                let c = c_full.min(max_match);
                if let Some(ck) = ps.ckpts.iter().rfind(|ck| ck.pos <= c) {
                    if ck.pos > best_park.map(|(_, l)| l).unwrap_or(0) {
                        best_park = Some((i, ck.pos));
                    }
                }
            }

            if let Some((pi, plen)) = best_park {
                if plen > act_ck_len {
                    let old_toks = self.sessions.active_tokens.clone();
                    self.park_current(&old_toks)?;
                    let restored = self.unpark_session(pi, plen)?;
                    self.sessions.prefix_hits += 1;
                    self.sessions.prefix_tokens_saved += restored;
                    return Ok(restored);
                }
            }
            if let Some(best_ckpt) = act_ck {
                if best_ckpt.pos > 0 {
                    self.restore_checkpoint(&best_ckpt)?;
                    self.sessions.active_tokens.truncate(best_ckpt.pos);
                    self.sessions.active_ckpts.retain(|c| c.pos <= best_ckpt.pos);
                    self.sessions.prefix_hits += 1;
                    self.sessions.prefix_tokens_saved += best_ckpt.pos;
                    return Ok(best_ckpt.pos);
                }
            }
            let old_toks = self.sessions.active_tokens.clone();
            self.park_current(&old_toks)?;
            self.reset()?;
            self.sessions.active_tokens.clear();
            self.sessions.active_ckpts.clear();
            Ok(0)
        }

        pub fn rewind_speculative(&mut self, accepted_rows: usize, new_pos: usize) -> Result<(), String> {
            let row_idx = accepted_rows.checked_sub(1).ok_or("accepted_rows must be >= 1")?;
            let max_r = 8usize;
            if row_idx >= max_r {
                return Err(format!("accepted_rows {} exceeds max_rows {}", accepted_rows, max_r));
            }
            let snap_ptr = self
                .scratch
                .d_conv_snap
                .as_ref()
                .ok_or("d_conv_snap not allocated")?
                .ptr;
            let stride = self.scratch.conv_visit_stride_bytes;
            let conv_k_bytes = self.scratch.conv_v_off - self.scratch.conv_k_off;
            let conv_a_bytes = self.scratch.conv_f_off - self.scratch.conv_a_off;
            for v_idx in 0..self.visits.len() {
                let v_snap = snap_ptr + (v_idx * max_r * stride) as u64;
                let v_dst = self.scratch.d_conv_states.ptr + (v_idx * stride) as u64;
                self.cu.dtod_async(
                    v_dst + self.scratch.conv_k_off as u64,
                    v_snap + (max_r * self.scratch.conv_k_off + row_idx * conv_k_bytes) as u64,
                    conv_k_bytes,
                    self.cu.st_main,
                )?;
                self.cu.dtod_async(
                    v_dst + self.scratch.conv_v_off as u64,
                    v_snap + (max_r * self.scratch.conv_v_off + row_idx * conv_k_bytes) as u64,
                    conv_k_bytes,
                    self.cu.st_main,
                )?;
                self.cu.dtod_async(
                    v_dst + self.scratch.conv_a_off as u64,
                    v_snap + (max_r * self.scratch.conv_a_off + row_idx * conv_a_bytes) as u64,
                    conv_a_bytes,
                    self.cu.st_main,
                )?;
                self.cu.dtod_async(
                    v_dst + self.scratch.conv_f_off as u64,
                    v_snap + (max_r * self.scratch.conv_f_off + row_idx * conv_a_bytes) as u64,
                    conv_a_bytes,
                    self.cu.st_main,
                )?;
            }
            self.cu.sync()?;
            for kv in &mut self.kvs {
                match kv {
                    VisitKv::Zha(z) => z.evict_from(&self.cu, &self.kernels, new_pos, self.spec.n_kv)?,
                    VisitKv::Basin(b) => b.evict_from(&self.cu, &self.kernels, new_pos, self.spec.n_kv)?,
                    _ => {}
                }
            }
            if let Some(ref mut d) = self.df2 {
                d.truncate_log(new_pos);
            }
            self.pos = new_pos;
            Ok(())
        }

        fn launch_mix(&self, states: &[CuDevPtr], query: CuDevPtr, out: &[CuDevPtr], norm_w: CuDevPtr, norm_out: CuDevPtr, q8_out: CuDevPtr, rows: usize) -> Result<(), String> {
            let mut m = MixKernelArgs {
                s: [0u64; 6],
                out: [0u64; 4],
                query,
                norm_w,
                norm_out,
                q8_out,
                n_states: states.len() as i32,
                nq: out.len() as i32,
                n_embd: self.spec.n_embd as i32,
                ffn_norm: 0,
                eps: self.spec.eps,
                pad: 0,
            };
            for (i, &p) in states.iter().enumerate().take(6) {
                m.s[i] = p;
            }
            for (i, &p) in out.iter().enumerate().take(4) {
                m.out[i] = p;
            }
            self.kernels.launch(&self.cu, self.kernels.ink_mix, (rows as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut m)])
        }

        fn launch_mmvq(&self, w: &DenseMat, x_act: CuDevPtr, y: CuDevPtr, rows: usize) -> Result<(), String> {
            if rows == 1 && w.ty == GgmlType::Q8_0 {
                let (mut wp, mut xp, mut yp, mut ni, mut no) = (w.gpu.ptr, x_act, y, w.n_in as i32, w.n_out as i32);
                return self.kernels.launch(
                    &self.cu, self.kernels.mmvq_q8_0_c1, (((w.n_out + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, self.cu.st_main,
                    &mut [cptr(&mut wp), cptr(&mut xp), cptr(&mut yp), cptr(&mut ni), cptr(&mut no)],
                );
            }
            let (mut ty_i, mut wp, mut xp, mut yp, mut ni, mut no, mut nc) =
                (w.ty as i32, w.gpu.ptr, x_act, y, w.n_in as i32, w.n_out as i32, rows as i32);
            self.kernels.launch(
                &self.cu,
                self.kernels.mmvq,
                (((w.n_out + 3) / 4) as u32, 1, 1),
                (128, 1, 1),
                0,
                self.cu.st_main,
                &mut [cptr(&mut ty_i), cptr(&mut wp), cptr(&mut xp), cptr(&mut yp), cptr(&mut ni), cptr(&mut no), cptr(&mut nc)],
            )
        }

        fn launch_mmvq_mixed(&self, mats: &[(&DenseMat, CuDevPtr)], x_q8: CuDevPtr, n_in: usize, rows: usize) -> Result<(), String> {
            let mut d = MixedMatDesc { w: [0; 8], y: [0; 8], first: [0; 9], ty: [0; 8], count: mats.len() as i32, pad: 0 };
            let mut tot = 0i32;
            for (i, (m, y_ptr)) in mats.iter().enumerate().take(8) {
                d.w[i] = m.gpu.ptr;
                d.y[i] = *y_ptr;
                d.first[i] = tot;
                d.ty[i] = m.ty as i32;
                tot += m.n_out as i32;
            }
            d.first[mats.len()] = tot;
            let (mut xp, mut ni, mut nc) = (x_q8, n_in as i32, rows as i32);
            if rows == 1 {
                return self.kernels.launch(
                    &self.cu, self.kernels.mmvq_mixed_c1, (((tot + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, self.cu.st_main,
                    &mut [cptr(&mut d), cptr(&mut xp), cptr(&mut ni)],
                );
            }
            self.kernels.launch(
                &self.cu,
                self.kernels.mmvq_mixed,
                (((tot + 3) / 4) as u32, 1, 1),
                (128, 1, 1),
                0,
                self.cu.st_main,
                &mut [cptr(&mut d), cptr(&mut xp), cptr(&mut ni), cptr(&mut nc)],
            )
        }

        fn launch_proj_one(
            &self,
            w: &DenseMat,
            x_f32: CuDevPtr,
            x_q8: CuDevPtr,
            y: CuDevPtr,
            rows: usize,
            x_f16_ready: bool,
        ) -> Result<(), String> {
            if rows <= 8 {
                let x_act = if matches!(w.ty, GgmlType::F32 | GgmlType::BF16) { x_f32 } else { x_q8 };
                return self.launch_mmvq(w, x_act, y, rows);
            }
            let cublas_ok = !self.cu.cublas.is_null()
                && w.n_out * w.n_in <= 3072 * 2304
                && matches!(
                    w.ty,
                    GgmlType::F32 | GgmlType::BF16 | GgmlType::Q8_0 | GgmlType::Q5_0 | GgmlType::Q4_0
                        | GgmlType::IQ4_NL | GgmlType::MXFP4 | GgmlType::IQ3_S | GgmlType::Q6_K
                );
            if cublas_ok {
                if !x_f16_ready {
                    let n_el = rows * w.n_in;
                    let (mut fx, mut fy, mut fn_) = (x_f32, self.scratch.d_x_f16.ptr, n_el);
                    self.kernels.launch(&self.cu, self.kernels.f32_to_f16, (((n_el + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut fx), cptr(&mut fy), cptr(&mut fn_)])?;
                }
                let (mut win, mut wout, mut ty_i, mut ni, mut no) =
                    (w.gpu.ptr, self.scratch.d_w_f16.ptr, w.ty as i32, w.n_in as i32, w.n_out as i32);
                self.kernels.launch(&self.cu, self.kernels.dequant_to_f16, (w.n_out as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut win), cptr(&mut wout), cptr(&mut ty_i), cptr(&mut ni), cptr(&mut no)])?;
                return self.cu.gemm_f16_f32(w.n_out as i32, rows as i32, w.n_in as i32, self.scratch.d_w_f16.ptr, self.scratch.d_x_f16.ptr, y);
            }
            let x_is_f32 = matches!(w.ty, GgmlType::F32 | GgmlType::BF16);
            let x_row_b = if x_is_f32 { w.n_in * 4 } else { (w.n_in / 32) * 36 };
            let mut off = 0usize;
            while off < rows {
                let chunk = (rows - off).min(8);
                let xp = (if x_is_f32 { x_f32 } else { x_q8 }) + (off * x_row_b) as u64;
                let yp = y + (off * w.n_out * 4) as u64;
                self.launch_mmvq(w, xp, yp, chunk)?;
                off += chunk;
            }
            Ok(())
        }

        fn launch_proj_batch(
            &self,
            mats: &[(&DenseMat, CuDevPtr)],
            x_f32: CuDevPtr,
            x_q8: CuDevPtr,
            n_in: usize,
            rows: usize,
        ) -> Result<(), String> {
            if rows <= 8 {
                return self.launch_mmvq_mixed(mats, x_q8, n_in, rows);
            }
            if !self.cu.cublas.is_null() {
                let n_el = rows * n_in;
                let (mut fx, mut fy, mut fn_) = (x_f32, self.scratch.d_x_f16.ptr, n_el);
                self.kernels.launch(&self.cu, self.kernels.f32_to_f16, (((n_el + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut fx), cptr(&mut fy), cptr(&mut fn_)])?;
                for &(m, yp) in mats {
                    self.launch_proj_one(m, x_f32, x_q8, yp, rows, true)?;
                }
                return Ok(());
            }
            let x_row_b = (n_in / 32) * 36;
            let mut off = 0usize;
            while off < rows {
                let chunk = (rows - off).min(8);
                let mut shifted: Vec<(&DenseMat, CuDevPtr)> = Vec::with_capacity(mats.len());
                for &(m, yp) in mats {
                    shifted.push((m, yp + (off * m.n_out * 4) as u64));
                }
                self.launch_mmvq_mixed(&shifted, x_q8 + (off * x_row_b) as u64, n_in, chunk)?;
                off += chunk;
            }
            Ok(())
        }

        fn launch_rms_norm(&self, x: CuDevPtr, w: CuDevPtr, y: CuDevPtr, q8: CuDevPtr, n: usize, rows: usize) -> Result<(), String> {
            let (mut xp, mut wp, mut yp, mut qp, mut ni, mut ri, mut ep) = (x, w, y, q8, n as i32, rows as i32, self.spec.eps);
            self.kernels.launch(
                &self.cu,
                self.kernels.rms_norm,
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                self.cu.st_main,
                &mut [cptr(&mut xp), cptr(&mut wp), cptr(&mut yp), cptr(&mut qp), cptr(&mut ni), cptr(&mut ri), cptr(&mut ep)],
            )
        }

        pub fn eval_rows(&mut self, ids: &[i32], want_logits: bool, snap_conv: bool) -> Result<(), String> {
            self.cu.bind()?;
            let rows = ids.len();
            if rows == 0 || rows > self.scratch.max_rows {
                return Err(format!("eval_rows invalid batch size {} (max {})", rows, self.scratch.max_rows));
            }
            let t0 = Instant::now();
            let pos0 = self.pos;
            let n_embd = self.spec.n_embd;
            let n_ff = self.spec.n_ff;
            let n_head = self.spec.n_head;
            let n_kv = self.spec.n_kv;
            let dim = self.spec.head_dim;
            let n_rel = self.spec.n_rel;
            let extent = self.spec.rel_extent;
            let taps = self.spec.taps;
            let qscale = 1.0f32 / (dim as f32).sqrt();
            let snap_base = if snap_conv { self.scratch.d_conv_snap.as_ref().map(|a| a.ptr).unwrap_or(0) } else { 0 };

            // Upload token ids and compute normalized token embeddings into r_
            self.cu.htod_async(
                self.scratch.d_ids.ptr,
                unsafe { std::slice::from_raw_parts(ids.as_ptr() as *const u8, rows * 4) },
                self.cu.st_main,
            )?;
            {
                let (mut ew, mut ty_i, mut idp, mut outp, mut ne, mut nr) =
                    (self.tok_embd.gpu.ptr, self.tok_embd.ty as i32, self.scratch.d_ids.ptr, self.scratch.d_delta.ptr, n_embd as i32, rows as i32);
                self.kernels.launch(&self.cu, self.kernels.embed_lookup, (rows as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut ew), cptr(&mut ty_i), cptr(&mut idp), cptr(&mut outp), cptr(&mut ne), cptr(&mut nr)])?;
                self.launch_rms_norm(self.scratch.d_delta.ptr, self.tok_embd_norm.gpu.ptr, self.scratch.d_r.ptr, 0, n_embd, rows)?;
            }

            let do_prof = self.prof_active && self.prof_events.is_some();
            let mut cur_states: Vec<CuDevPtr> = Vec::with_capacity(6);
            let mut loop_pass_prev = usize::MAX;

            let nv_visits = self.visits.len();
            // Phase probe (issue #30): lazy private pool, never self.prof_events. Zero cost unless
            // STRATA8GB_PHASES=1: one env lookup per eval_rows call, one bool test per boundary below.
            // The slots are re-recorded per eval_rows call, so the table always describes ONE chunk (the
            // last one prefilled) and never mixes events of two chunks.
            let ph_on = rows > 8 && std::env::var_os("STRATA8GB_PHASES").is_some();
            const PH_MAX_VISITS: usize = 64;
            if ph_on && self.scratch.ph_evs.is_empty() {
                for _ in 0..(1 + 8 * PH_MAX_VISITS) {
                    let ev = self.cu.create_timing_event()?;
                    self.scratch.ph_evs.push(ev as usize);
                }
            }
            // base = first enqueue of the chunk, the zero of the elapsed-time table
            if ph_on { if let Some(&e) = self.scratch.ph_evs.first() { unsafe { self.cu.api.ck((self.cu.api.cu_event_record)(e as *mut c_void, self.cu.st_main), "ph_rec_base")?; } } }
            for v_idx in 0..nv_visits {
                if self.opts.profile { if let Some(pe) = &self.prof_events { let ev = pe.evs[v_idx * 6 + 3]; self.cu.record_event(ev)?; } }
                if do_prof {
                    let ev = self.prof_events.as_ref().unwrap().evs[v_idx * 6];
                    self.cu.record_event(ev)?;
                }
                if ph_on { if let Some(&e) = self.scratch.ph_evs.get(1 + 8 * v_idx) { unsafe { self.cu.api.ck((self.cu.api.cu_event_record)(e as *mut c_void, self.cu.st_main), "ph_rec_b0")?; } } }
                let (il, pass) = self.visits[v_idx];
                let lw = &self.layers[il];

                if il == self.spec.loop_start && pass > 0 && pass != loop_pass_prev {
                    loop_pass_prev = pass;
                    let bytes_r = rows * n_embd * 4;
                    self.cu.dtod_async(self.scratch.d_bank.ptr, self.scratch.d_r.ptr, bytes_r, self.cu.st_main)?;
                    let s_msg0 = match self.opts.msg_state_mode {
                        1 => self.scratch.d_bl[2].ptr,
                        2 => self.scratch.d_bl[0].ptr,
                        _ => self.scratch.d_bl[self.spec.loop_start / self.spec.blk_size].ptr,
                    };
                    self.cu.dtod_async(self.scratch.d_msg_s0.ptr, s_msg0, bytes_r, self.cu.st_main)?;
                    let core_blk = self.spec.loop_start / self.spec.blk_size;
                    self.cu.dtod_async(self.scratch.d_r.ptr, self.scratch.d_bl[core_blk].ptr, bytes_r, self.cu.st_main)?;
                }
                if pass > 0 {
                    if let Some(ref mq) = lw.loop_msg_query {
                        let msg_states = [self.scratch.d_msg_s0.ptr, self.scratch.d_bank.ptr];
                        let outs = [self.scratch.d_loop_msg[0].ptr, self.scratch.d_loop_msg[1].ptr, self.scratch.d_loop_msg[2].ptr, self.scratch.d_loop_msg[3].ptr];
                        self.launch_mix(&msg_states, mq.gpu.ptr, &outs, 0, 0, 0, rows)?;
                    }
                }

                // Active AttnRes state vector slice before Attn
                cur_states.clear();
                if il == 0 {
                    cur_states.push(self.scratch.d_r.ptr);
                } else {
                    let nb_here = (il - 1) / self.spec.blk_size + 1; // at il=1..6 -> 1 (bl[0]); 7..12 -> 2; 13..18 -> 3; 19..23 -> 4
                    for b in 0..nb_here.min(4) {
                        cur_states.push(self.scratch.d_bl[b].ptr);
                    }
                    cur_states.push(self.scratch.d_r.ptr);
                }

                // 1) Attention input preparation (AttnRes mix + Core Loop controllers + RMSNorm + Q8_1)
                if lw.attn_res_query.is_none() {
                    // Layer 0 attn: 1 state in d_r
                    let aw = lw.attn_norm.as_ref().ok_or("blk.0 missing attn_norm")?.gpu.ptr;
                    self.launch_rms_norm(self.scratch.d_r.ptr, aw, self.scratch.d_x_norm[0].ptr, self.scratch.d_x_q8[0].ptr, n_embd, rows)?;
                } else if lw.is_full {
                    let arq = lw.attn_res_query.as_ref().unwrap();
                    let outs = [self.scratch.d_mix_out[0].ptr, self.scratch.d_mix_out[1].ptr, self.scratch.d_mix_out[2].ptr];
                    if pass == 0 {
                        let qn = lw.attn_q_inp_norm.as_ref().unwrap().gpu.ptr;
                        let kn = lw.attn_k_inp_norm.as_ref().unwrap().gpu.ptr;
                        let vn = lw.attn_v_inp_norm.as_ref().unwrap().gpu.ptr;
                        self.launch_mix(&cur_states, arq.gpu.ptr, &outs, qn, self.scratch.d_x_norm[0].ptr, self.scratch.d_x_q8[0].ptr, rows)?;
                        self.launch_rms_norm(outs[1], kn, self.scratch.d_x_norm[1].ptr, self.scratch.d_x_q8[1].ptr, n_embd, rows)?;
                        self.launch_rms_norm(outs[2], vn, self.scratch.d_x_norm[2].ptr, self.scratch.d_x_q8[2].ptr, n_embd, rows)?;
                    } else {
                        self.launch_mix(&cur_states, arq.gpu.ptr, &outs, 0, 0, 0, rows)?;
                        let ci = il - self.spec.loop_start;
                        let lq = lw.loop_q.as_ref().unwrap();
                        let lk = lw.loop_k.as_ref().unwrap();
                        let lv = lw.loop_v.as_ref().unwrap();
                        let qn = lw.attn_q_inp_norm.as_ref().unwrap().gpu.ptr;
                        let kn = lw.attn_k_inp_norm.as_ref().unwrap().gpu.ptr;
                        let vn = lw.attn_v_inp_norm.as_ref().unwrap().gpu.ptr;
                        let mut cargs = CtrlKernelArgs {
                            cur: [outs[0], outs[1], outs[2]],
                            msg: [self.scratch.d_loop_msg[0].ptr, self.scratch.d_loop_msg[1].ptr, self.scratch.d_loop_msg[2].ptr],
                            w_down: [lq.down.gpu.ptr, lk.down.gpu.ptr, lv.down.gpu.ptr],
                            w_gain: [lq.gain.gpu.ptr, lk.gain.gpu.ptr, lv.gain.gpu.ptr],
                            w_forget: [lq.forget.gpu.ptr, lk.forget.gpu.ptr, lv.forget.gpu.ptr],
                            ch: [self.scratch.d_ch[0].ptr, self.scratch.d_ch[1].ptr, self.scratch.d_ch[2].ptr],
                            out: [self.scratch.d_cur_buf[0].ptr, self.scratch.d_cur_buf[1].ptr, self.scratch.d_cur_buf[2].ptr],
                            count: 3, n_embd: n_embd as i32, rank: self.spec.gate_rank as i32,
                            bf16: if self.opts.loop_bf16 { 1 } else { 0 },
                            norm_w: [qn, kn, vn],
                            norm_out: [self.scratch.d_x_norm[0].ptr, self.scratch.d_x_norm[1].ptr, self.scratch.d_x_norm[2].ptr],
                            q8_out: [self.scratch.d_x_q8[0].ptr, self.scratch.d_x_q8[1].ptr, self.scratch.d_x_q8[2].ptr],
                            eps: self.spec.eps, pad: 0,
                        };
                        self.kernels.launch(&self.cu, self.kernels.ink_ctrl_down, ((3 * self.spec.gate_rank) as u32, rows as u32, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut cargs)])?;
                        self.kernels.launch(&self.cu, self.kernels.ink_control3_gate_rms_q8, (3, rows as u32, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut cargs)])?;
                    }
                } else {
                    let arq = lw.attn_res_query.as_ref().unwrap();
                    let aw = lw.attn_norm.as_ref().unwrap().gpu.ptr;
                    if pass == 0 {
                        self.launch_mix(&cur_states, arq.gpu.ptr, &[self.scratch.d_mix_out[0].ptr], aw, self.scratch.d_x_norm[0].ptr, self.scratch.d_x_q8[0].ptr, rows)?;
                    } else {
                        self.launch_mix(&cur_states, arq.gpu.ptr, &[self.scratch.d_mix_out[0].ptr], 0, 0, 0, rows)?;
                        let ci = il - self.spec.loop_start;
                        let lq = lw.loop_q.as_ref().unwrap();
                        let lk = lw.loop_k.as_ref().unwrap();
                        let lv = lw.loop_v.as_ref().unwrap();
                        let s0 = self.scratch.d_mix_out[0].ptr;
                        let mut cargs = CtrlKernelArgs {
                            cur: [s0, s0, s0],
                            msg: [self.scratch.d_loop_msg[0].ptr, self.scratch.d_loop_msg[1].ptr, self.scratch.d_loop_msg[2].ptr],
                            w_down: [lq.down.gpu.ptr, lk.down.gpu.ptr, lv.down.gpu.ptr],
                            w_gain: [lq.gain.gpu.ptr, lk.gain.gpu.ptr, lv.gain.gpu.ptr],
                            w_forget: [lq.forget.gpu.ptr, lk.forget.gpu.ptr, lv.forget.gpu.ptr],
                            ch: [self.scratch.d_ch[0].ptr, self.scratch.d_ch[1].ptr, self.scratch.d_ch[2].ptr],
                            out: [self.scratch.d_cur_buf[0].ptr, self.scratch.d_cur_buf[1].ptr, self.scratch.d_cur_buf[2].ptr],
                            count: 3, n_embd: n_embd as i32, rank: self.spec.gate_rank as i32,
                            bf16: if self.opts.loop_bf16 { 1 } else { 0 },
                            norm_w: [aw, aw, aw],
                            norm_out: [self.scratch.d_x_norm[0].ptr, self.scratch.d_x_norm[1].ptr, self.scratch.d_x_norm[2].ptr],
                            q8_out: [self.scratch.d_x_q8[0].ptr, self.scratch.d_x_q8[1].ptr, self.scratch.d_x_q8[2].ptr],
                            eps: self.spec.eps, pad: 0,
                        };
                        self.kernels.launch(&self.cu, self.kernels.ink_ctrl_down, ((3 * self.spec.gate_rank) as u32, rows as u32, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut cargs)])?;
                        self.kernels.launch(&self.cu, self.kernels.ink_control3_gate_rms_q8, (3, rows as u32, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut cargs)])?;
                    }
                }

                if ph_on { if let Some(&e) = self.scratch.ph_evs.get(1 + 8 * v_idx + 1) { unsafe { self.cu.api.ck((self.cu.api.cu_event_record)(e as *mut c_void, self.cu.st_main), "ph_rec_b1")?; } } }
                // 2) Q, Gate, Rel, Sink, K, V projections (MMVQ for rows<=8, cuBLAS FP16 TC for prefill rows>8)
                if lw.is_full {
                    self.launch_proj_batch(
                        &[
                            (&lw.attn_q, self.scratch.d_q.ptr),
                            (&lw.attn_gate, self.scratch.d_gate.ptr),
                            (&lw.attn_rel, self.scratch.d_rel.ptr),
                            (&lw.attn_sink_proj, self.scratch.d_sink.ptr),
                        ],
                        self.scratch.d_x_norm[0].ptr, self.scratch.d_x_q8[0].ptr, n_embd, rows,
                    )?;
                    let kcp = lw.attn_k_conv_proj.as_ref().unwrap();
                    let vcp = lw.attn_v_conv_proj.as_ref().unwrap();
                    self.launch_proj_batch(&[(&lw.attn_k, self.scratch.d_kraw.ptr), (kcp, self.scratch.d_kdyn.ptr)], self.scratch.d_x_norm[1].ptr, self.scratch.d_x_q8[1].ptr, n_embd, rows)?;
                    self.launch_proj_batch(&[(&lw.attn_v, self.scratch.d_vraw.ptr), (vcp, self.scratch.d_vdyn.ptr)], self.scratch.d_x_norm[2].ptr, self.scratch.d_x_q8[2].ptr, n_embd, rows)?;
                } else if pass == 0 {
                    self.launch_proj_batch(
                        &[
                            (&lw.attn_q, self.scratch.d_q.ptr),
                            (&lw.attn_gate, self.scratch.d_gate.ptr),
                            (&lw.attn_k, self.scratch.d_kraw.ptr),
                            (&lw.attn_v, self.scratch.d_vraw.ptr),
                            (&lw.attn_rel, self.scratch.d_rel.ptr),
                            (&lw.attn_sink_proj, self.scratch.d_sink.ptr),
                        ],
                        self.scratch.d_x_norm[0].ptr, self.scratch.d_x_q8[0].ptr, n_embd, rows,
                    )?;
                } else {
                    self.launch_proj_batch(
                        &[
                            (&lw.attn_q, self.scratch.d_q.ptr),
                            (&lw.attn_gate, self.scratch.d_gate.ptr),
                            (&lw.attn_rel, self.scratch.d_rel.ptr),
                            (&lw.attn_sink_proj, self.scratch.d_sink.ptr),
                        ],
                        self.scratch.d_x_norm[0].ptr, self.scratch.d_x_q8[0].ptr, n_embd, rows,
                    )?;
                    self.launch_proj_one(&lw.attn_k, self.scratch.d_x_norm[1].ptr, self.scratch.d_x_q8[1].ptr, self.scratch.d_kraw.ptr, rows, false)?;
                    self.launch_proj_one(&lw.attn_v, self.scratch.d_x_norm[2].ptr, self.scratch.d_x_q8[2].ptr, self.scratch.d_vraw.ptr, rows, false)?;
                }

                if ph_on { if let Some(&e) = self.scratch.ph_evs.get(1 + 8 * v_idx + 2) { unsafe { self.cu.api.ck((self.cu.api.cu_event_record)(e as *mut c_void, self.cu.st_main), "ph_rec_b2")?; } } }
                // 3) K/V ShortConvs, Q/K/R clips, V rms, and KV cache store
                let cbase = self.scratch.d_conv_states.ptr + (v_idx * self.scratch.conv_visit_stride_bytes) as u64;
                let ks_ptr = cbase + self.scratch.conv_k_off as u64;
                let vs_ptr = cbase + self.scratch.conv_v_off as u64;
                let as_ptr = cbase + self.scratch.conv_a_off as u64;
                let fs_ptr = cbase + self.scratch.conv_f_off as u64;
                let (ksnp, vsnp, asnp, fsnp) = if snap_base != 0 && rows <= 8 {
                    let v_snap_base = snap_base + (v_idx * 8 * self.scratch.conv_visit_stride_bytes) as u64;
                    (
                        v_snap_base + (8 * self.scratch.conv_k_off) as u64,
                        v_snap_base + (8 * self.scratch.conv_v_off) as u64,
                        v_snap_base + (8 * self.scratch.conv_a_off) as u64,
                        v_snap_base + (8 * self.scratch.conv_f_off) as u64,
                    )
                } else {
                    (0u64, 0u64, 0u64, 0u64)
                };

                let (keys_cache, vals_cache, ring_i, kv_fmt_i) = self.kvs[v_idx].recent_kv_ptr();
                let (k_dyn, v_dyn, kv_norm, alpha_f, floor_f) = if lw.is_full {
                    (
                        self.scratch.d_kdyn.ptr,
                        self.scratch.d_vdyn.ptr,
                        1.0f32 / ((2 * taps + 1) as f32).sqrt(),
                        self.spec.log_scale_alpha,
                        self.spec.log_scale_floor,
                    )
                } else {
                    (0u64, 0u64, 1.0f32 / ((taps + 1) as f32).sqrt(), 0.0f32, 1.0f32)
                };
                {
                    let (mut pq, mut pr, mut pqs, mut prs, mut pkr, mut pvr, mut pk, mut pv) =
                        (self.scratch.d_q.ptr, self.scratch.d_rel.ptr, lw.attn_q_clip.gpu.ptr, lw.attn_rel_clip.gpu.ptr, self.scratch.d_kraw.ptr, self.scratch.d_vraw.ptr, self.scratch.d_k.ptr, self.scratch.d_v.ptr);
                    let (mut pks, mut pvs, mut pksp, mut pvsp, mut pkw, mut pvw, mut pkd, mut pvd) =
                        (ks_ptr, vs_ptr, ksnp, vsnp, lw.attn_k_conv.gpu.ptr, lw.attn_v_conv.gpu.ptr, k_dyn, v_dyn);
                    let (mut pkc, mut pvc, mut nh_i, mut nkv_i, mut dim_i, mut nr_i, mut tp_i) =
                        (keys_cache, vals_cache, n_head as i32, n_kv as i32, dim as i32, n_rel as i32, taps as i32);
                    let (mut qt, mut rt, mut al, mut fl, mut ep, mut kn, mut vn) =
                        (self.spec.qk_clip, self.spec.rel_clip, alpha_f, floor_f, self.spec.eps, kv_norm, kv_norm);
                    let (mut pos0_i, mut rows_i, mut r_i, mut fmt_i) = (pos0 as i64, rows as i32, ring_i as i32, kv_fmt_i);
                    self.kernels.launch(
                        &self.cu,
                        self.kernels.ink_qkv_win,
                        ((2 * rows * n_head + 2 * n_kv) as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        self.cu.st_main,
                        &mut [
                            cptr(&mut pq), cptr(&mut pr), cptr(&mut pqs), cptr(&mut prs), cptr(&mut pkr), cptr(&mut pvr), cptr(&mut pk), cptr(&mut pv),
                            cptr(&mut pks), cptr(&mut pvs), cptr(&mut pksp), cptr(&mut pvsp), cptr(&mut pkw), cptr(&mut pvw), cptr(&mut pkd), cptr(&mut pvd),
                            cptr(&mut pkc), cptr(&mut pvc), cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut dim_i), cptr(&mut nr_i),
                            cptr(&mut tp_i), cptr(&mut qt), cptr(&mut rt), cptr(&mut al), cptr(&mut fl), cptr(&mut ep),
                            cptr(&mut kn), cptr(&mut vn), cptr(&mut pos0_i), cptr(&mut rows_i), cptr(&mut r_i), cptr(&mut fmt_i),
                        ],
                    )?;
                }

                if do_prof {
                    let ev = self.prof_events.as_ref().unwrap().evs[v_idx * 6 + 1];
                    self.cu.record_event(ev)?;
                }
                if ph_on { if let Some(&e) = self.scratch.ph_evs.get(1 + 8 * v_idx + 3) { unsafe { self.cu.api.ck((self.cu.api.cu_event_record)(e as *mut c_void, self.cu.st_main), "ph_rec_b3")?; } } }
                // 4) Attention (SWA / FullDense / ZHA / BasinKV)
                let mut zha_built_needed = false;
                if let VisitKv::Basin(ref mut b) = self.kvs[v_idx] {
                    // 1) Store [pos0..pos0+rows) into pinned host WHT-INT4 (and spill old blocks to NVMe if wrapped)
                    if b.nvme.is_some() {
                        let first_blk = pos0 / b.blk_size;
                        let last_blk = (pos0 + rows - 1) / b.blk_size;
                        for blk in first_blk..=last_blk {
                            b.spill_block_if_needed(blk, n_kv)?;
                        }
                    }
                    {
                        let total_w = rows * n_kv;
                        let (mut pk, mut pv, mut phkc, mut phks, mut phvc, mut phvs) =
                            (self.scratch.d_k.ptr, self.scratch.d_v.ptr, b.h_kc.dev, b.h_ks.dev, b.h_vc.dev, b.h_vs.dev);
                        let (mut nkv_i, mut p0_i, mut nr_i, mut hcap_i) = (n_kv as i32, pos0 as i64, rows as i32, b.host_cap_toks as i64);
                        self.kernels.launch(
                            &self.cu, self.kernels.basin_store_wht4, (((total_w + 3) / 4) as u32, 1, 1),
                            (128, 1, 1), 0, self.cu.st_main,
                            &mut [cptr(&mut pk), cptr(&mut pv), cptr(&mut phkc), cptr(&mut phks), cptr(&mut phvc), cptr(&mut phvs), cptr(&mut nkv_i), cptr(&mut p0_i), cptr(&mut nr_i), cptr(&mut hcap_i)],
                        )?;
                    }
                    // 2) Build Quest/Sphere GPU index for newly sealed 64-token blocks
                    let target_blks = ((pos0 + rows) / b.blk_size).min(b.max_blocks);
                    if target_blks > b.built_blocks {
                        let new_b = target_blks - b.built_blocks;
                        let (mut phkc, mut phks, mut pidx) = (b.h_kc.dev, b.h_ks.dev, b.d_idx.ptr);
                        let (mut nkv_i, mut bsz_i, mut b0_i, mut nb_i, mut mb_i, mut im_i) =
                            (n_kv as i32, b.blk_size as i32, b.built_blocks as i32, new_b as i32, b.max_blocks as i32, b.index_mode);
                        self.kernels.launch(
                            &self.cu, self.kernels.basin_build_index, (new_b as u32, n_kv as u32, 1),
                            (32, 1, 1), 0, self.cu.st_main,
                            &mut [cptr(&mut phkc), cptr(&mut phks), cptr(&mut pidx), cptr(&mut nkv_i), cptr(&mut bsz_i), cptr(&mut b0_i), cptr(&mut nb_i), cptr(&mut mb_i), cptr(&mut im_i)],
                        )?;
                        b.built_blocks = target_blks;
                    }
                    // 3) Score + Top-K (+ b+1 co-fetch) + Async st_swap PCIe Promote + Fixed-Slab Attention
                    let p_bsc = self.scratch.d_basin_scores.as_ref().unwrap().ptr;
                    let mut t0 = 0usize;
                    while t0 < rows {
                        let chunk_r = (rows - t0).min(8);
                        let p_start = pos0 + t0;
                        let n_blks_far = (p_start.saturating_sub(256) / b.blk_size).min(b.built_blocks);
                        let q_b = self.scratch.d_q.ptr + (t0 * n_head * dim * 4) as u64;
                        let r_b = self.scratch.d_rel.ptr + (t0 * n_head * n_rel * 4) as u64;
                        let sk_b = self.scratch.d_sink.ptr + (t0 * n_head * 4) as u64;
                        let o_b = self.scratch.d_attn_o.ptr + (t0 * n_head * dim * 4) as u64;
                        if n_blks_far == 0 {
                            let (mut pq, mut pr, mut psk, mut prb, mut pkc, mut pvc, mut po) =
                                (q_b, r_b, sk_b, lw.attn_rel_bias.gpu.ptr, b.d_recent_k.ptr, b.d_recent_v.ptr, o_b);
                            let (mut nh_i, mut nkv_i, mut dim_i, mut nr_i, mut ext_i, mut win_i, mut ri, mut fmt_i, mut qs_f, mut p0_i, mut nrw_i) =
                                (n_head as i32, n_kv as i32, dim as i32, n_rel as i32, extent as i32, 0i32, b.recent_ring as i32, b.ring_fmt, qscale, p_start as i64, chunk_r as i32);
                            self.kernels.launch(
                                &self.cu, self.kernels.ink_flash_exact, (n_head as u32, chunk_r as u32, 1), (128, 1, 1), 0, self.cu.st_main,
                                &mut [cptr(&mut pq), cptr(&mut pr), cptr(&mut psk), cptr(&mut prb), cptr(&mut pkc), cptr(&mut pvc), cptr(&mut po), cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut dim_i), cptr(&mut nr_i), cptr(&mut ext_i), cptr(&mut win_i), cptr(&mut ri), cptr(&mut fmt_i), cptr(&mut qs_f), cptr(&mut p0_i), cptr(&mut nrw_i)],
                            )?;
                        } else {
                            let (mut pq, mut pidx, mut pcm) = (q_b, b.d_idx.ptr, b.d_cmap.ptr);
                            let (mut nh_i, mut nkv_i, mut nr_i, mut nb_i, mut mb_i, mut im_i, mut qs_f, mut al_f, mut st_f, mut psc_o) =
                                (n_head as i32, n_kv as i32, chunk_r as i32, n_blks_far as i32, b.max_blocks as i32, b.index_mode, qscale, 0.25f32, 1.0f32, p_bsc);
                            self.kernels.launch(
                                &self.cu, self.kernels.basin_score_blocks, (((n_blks_far + 7) / 8) as u32, n_kv as u32, 1), (256, 1, 1), 0, self.cu.st_main,
                                &mut [cptr(&mut pq), cptr(&mut pidx), cptr(&mut pcm), cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut nr_i), cptr(&mut nb_i), cptr(&mut mb_i), cptr(&mut im_i), cptr(&mut qs_f), cptr(&mut al_f), cptr(&mut st_f), cptr(&mut psc_o)],
                            )?;
                            let (mut psc_i, mut nkv_2, mut nb_2, mut mb_2, mut tk_i, mut wb_i, mut psi_o, mut pscnt_o) =
                                (p_bsc, n_kv as i32, n_blks_far as i32, b.max_blocks as i32, b.top_k as i32, b.w_blocks as i32, b.d_sel_ids.ptr, b.d_sel_cnt.ptr);
                            self.kernels.launch(
                                &self.cu, self.kernels.basin_select_topk, (n_kv as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main,
                                &mut [cptr(&mut psc_i), cptr(&mut nkv_2), cptr(&mut nb_2), cptr(&mut mb_2), cptr(&mut tk_i), cptr(&mut wb_i), cptr(&mut psi_o), cptr(&mut pscnt_o)],
                            )?;
                            // Async PCIe UVA block promotion on st_swap, fenced cleanly with ev_swap
                            unsafe {
                                self.cu.api.ck((self.cu.api.cu_event_record)(self.cu.ev_swap, self.cu.st_main), "ev_bs1")?;
                                self.cu.api.ck((self.cu.api.cu_stream_wait_event)(self.cu.st_swap, self.cu.ev_swap, 0), "ev_bsw1")?;
                            }
                            let (mut phkc, mut phks, mut phvc, mut phvs, mut pcm2, mut pow, mut phn, mut psi2, mut psc2, mut psk, mut psv) =
                                (b.h_kc.dev, b.h_ks.dev, b.h_vc.dev, b.h_vs.dev, b.d_cmap.ptr, b.d_owner.ptr, b.d_hand.ptr, b.d_sel_ids.ptr, b.d_sel_cnt.ptr, b.d_slab_k.ptr, b.d_slab_v.ptr);
                            let (mut nkv_p, mut bsz_p, mut wb_p, mut mb_p, mut sf_p) = (n_kv as i32, b.blk_size as i32, b.w_blocks as i32, b.max_blocks as i32, b.slab_fmt);
                            self.kernels.launch(
                                &self.cu, self.kernels.basin_promote_wht4, (n_kv as u32, 1, 1), (128, 1, 1), 0, self.cu.st_swap,
                                &mut [cptr(&mut phkc), cptr(&mut phks), cptr(&mut phvc), cptr(&mut phvs), cptr(&mut pcm2), cptr(&mut pow), cptr(&mut phn), cptr(&mut psi2), cptr(&mut psc2), cptr(&mut psk), cptr(&mut psv), cptr(&mut nkv_p), cptr(&mut bsz_p), cptr(&mut wb_p), cptr(&mut mb_p), cptr(&mut sf_p)],
                            )?;
                            unsafe {
                                self.cu.api.ck((self.cu.api.cu_event_record)(self.cu.ev_swap, self.cu.st_swap), "ev_bs2")?;
                                let _ = (self.cu.api.cu_stream_query)(self.cu.st_swap);
                                self.cu.api.ck((self.cu.api.cu_stream_wait_event)(self.cu.st_main, self.cu.ev_swap, 0), "ev_bsw2")?;
                            }
                            let (mut pq3, mut pr3, mut psk3, mut prb3, mut pslk, mut pslv, mut sf3) =
                                (q_b, r_b, sk_b, lw.attn_rel_bias.gpu.ptr, b.d_slab_k.ptr, b.d_slab_v.ptr, b.slab_fmt);
                            let (mut prk3, mut prv3, mut ring_3, mut rfmt_3, mut pcm3, mut psi3, mut psc3, mut po3) =
                                (b.d_recent_k.ptr, b.d_recent_v.ptr, b.recent_ring as i32, b.ring_fmt, b.d_cmap.ptr, b.d_sel_ids.ptr, b.d_sel_cnt.ptr, o_b);
                            let (mut nh_3, mut nkv_3, mut hd_3, mut nr_3, mut ext_3, mut bsz_3, mut wb_3, mut nb_3, mut mb_3, mut qs_3, mut pos_3, mut rows_3) =
                                (n_head as i32, n_kv as i32, dim as i32, n_rel as i32, extent as i32, b.blk_size as i32, b.w_blocks as i32, n_blks_far as i32, b.max_blocks as i32, qscale, p_start as i64, chunk_r as i32);
                            self.kernels.launch(
                                &self.cu, self.kernels.basin_attend_slab, (n_head as u32, chunk_r as u32, 1), (128, 1, 1), 0, self.cu.st_main,
                                &mut [
                                    cptr(&mut pq3), cptr(&mut pr3), cptr(&mut psk3), cptr(&mut prb3), cptr(&mut pslk), cptr(&mut pslv), cptr(&mut sf3),
                                    cptr(&mut prk3), cptr(&mut prv3), cptr(&mut ring_3), cptr(&mut rfmt_3), cptr(&mut pcm3), cptr(&mut psi3), cptr(&mut psc3), cptr(&mut po3),
                                    cptr(&mut nh_3), cptr(&mut nkv_3), cptr(&mut hd_3), cptr(&mut nr_3), cptr(&mut ext_3), cptr(&mut bsz_3), cptr(&mut wb_3), cptr(&mut nb_3), cptr(&mut mb_3), cptr(&mut qs_3), cptr(&mut pos_3), cptr(&mut rows_3),
                                ],
                            )?;
                        }
                        t0 += chunk_r;
                    }
                } else if let VisitKv::Zha(ref mut z) = self.kvs[v_idx] {
                    // Store pinned Q4 leaves
                    {
                        let (mut pk, mut pv, mut plkc, mut plks, mut plvc, mut plvs) =
                            (self.scratch.d_k.ptr, self.scratch.d_v.ptr, z.h_lkc.dev, z.h_lks.dev, z.h_lvc.dev, z.h_lvs.dev);
                        let (mut nkv_i, mut hd_i, mut p0_i, mut nr_i) = (n_kv as i32, dim as i32, pos0 as i64, rows as i32);
                        self.kernels.launch(
                            &self.cu,
                            self.kernels.zha_store_q4,
                            (rows as u32, n_kv as u32, 1),
                            (128, 1, 1),
                            0,
                            self.cu.st_main,
                            &mut [cptr(&mut pk), cptr(&mut pv), cptr(&mut plkc), cptr(&mut plks), cptr(&mut plvc), cptr(&mut plvs), cptr(&mut nkv_i), cptr(&mut hd_i), cptr(&mut p0_i), cptr(&mut nr_i)],
                        )?;
                    }
                    let target_chunks = (pos0 + rows) / z.csz;
                    if target_chunks > z.built_chunks {
                        let new_c = target_chunks - z.built_chunks;
                        let (mut plkc, mut plks, mut plvc, mut plvs, mut pre, mut pkhc, mut pkhs, mut pvhc, mut pvhs, mut pbh) =
                            (z.h_lkc.dev, z.h_lks.dev, z.h_lvc.dev, z.h_lvs.dev, z.d_refs.ptr, z.d_khc.ptr, z.d_khs.ptr, z.d_vhc.ptr, z.d_vhs.ptr, z.d_bhat.ptr);
                        let (mut nkv_i, mut hd_i, mut c_i, mut r_i, mut c0_i, mut nc_i, mut mc_i) =
                            (n_kv as i32, dim as i32, z.csz as i32, z.rcnt as i32, z.built_chunks as i32, new_c as i32, z.max_chunks as i32);
                        self.kernels.launch(
                            &self.cu,
                            self.kernels.zha_build_chunk,
                            (new_c as u32, n_kv as u32, 1),
                            (128, 1, 1),
                            0,
                            self.cu.st_main,
                            &mut [
                                cptr(&mut plkc), cptr(&mut plks), cptr(&mut plvc), cptr(&mut plvs), cptr(&mut pre),
                                cptr(&mut pkhc), cptr(&mut pkhs), cptr(&mut pvhc), cptr(&mut pvhs), cptr(&mut pbh),
                                cptr(&mut nkv_i), cptr(&mut hd_i), cptr(&mut c_i), cptr(&mut r_i), cptr(&mut c0_i), cptr(&mut nc_i), cptr(&mut mc_i),
                            ],
                        )?;
                        z.built_chunks = target_chunks;
                        zha_built_needed = true;
                    }
                    let _ = zha_built_needed;
                    // Multi-row 500K cached ZHA pipeline (1..8 rows in one pass; tiled by 8 during 64-row prefill)
                    let p_zsc = self.scratch.d_zha_score.as_ref().unwrap().ptr;
                    let p_zrs = self.scratch.d_zha_rstar.as_ref().unwrap().ptr;
                    let p_zsm = self.scratch.d_zha_sel_mask.as_ref().unwrap().ptr;
                    let p_ztp = self.scratch.d_zha_tail_part.as_ref().unwrap().ptr;
                    let mut t0 = 0usize;
                    while t0 < rows {
                        let chunk_r = (rows - t0).min(8);
                        let p_start = pos0 + t0;
                        let n_ch_far = p_start.saturating_sub(256) / z.csz;
                        let q_b = self.scratch.d_q.ptr + (t0 * n_head * dim * 4) as u64;
                        let r_b = self.scratch.d_rel.ptr + (t0 * n_head * n_rel * 4) as u64;
                        let sk_b = self.scratch.d_sink.ptr + (t0 * n_head * 4) as u64;
                        let o_b = self.scratch.d_attn_o.ptr + (t0 * n_head * dim * 4) as u64;
                        if n_ch_far == 0 {
                            let (mut pq, mut pr, mut psk, mut prb, mut pkc, mut pvc, mut po) =
                                (q_b, r_b, sk_b, lw.attn_rel_bias.gpu.ptr, z.d_recent_k.ptr, z.d_recent_v.ptr, o_b);
                            let (mut nh_i, mut nkv_i, mut dim_i, mut nr_i, mut ext_i, mut win_i, mut ri, mut fmt_i, mut qs_f, mut p0_i, mut nrw_i) =
                                (n_head as i32, n_kv as i32, dim as i32, n_rel as i32, extent as i32, 0i32, z.recent_ring as i32, KvFmt::Q8_0 as i32, qscale, p_start as i64, chunk_r as i32);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.ink_flash_exact,
                                (n_head as u32, chunk_r as u32, 1),
                                (128, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [
                                    cptr(&mut pq), cptr(&mut pr), cptr(&mut psk), cptr(&mut prb),
                                    cptr(&mut pkc), cptr(&mut pvc), cptr(&mut po),
                                    cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut dim_i), cptr(&mut nr_i), cptr(&mut ext_i),
                                    cptr(&mut win_i), cptr(&mut ri), cptr(&mut fmt_i), cptr(&mut qs_f), cptr(&mut p0_i), cptr(&mut nrw_i),
                                ],
                            )?;
                        } else {
                            // 1) Multi-row summary scoring (reads khc/khs ONCE across chunk_r rows & GQA heads)
                            let (mut pq, mut pkhc, mut pkhs, mut pbh) = (q_b, z.d_khc.ptr, z.d_khs.ptr, z.d_bhat.ptr);
                            let (mut nc_i, mut mc_i, mut nh_i, mut nkv_i, mut r_i, mut nr_i, mut qs_f, mut psc_o, mut prs_o) =
                                (n_ch_far as i32, z.max_chunks as i32, n_head as i32, n_kv as i32, z.rcnt as i32, chunk_r as i32, qscale, p_zsc, p_zrs);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.zha_score_dec_multi,
                                (((n_ch_far + 31) / 32) as u32, n_kv as u32, 1),
                                (128, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [
                                    cptr(&mut pq), cptr(&mut pkhc), cptr(&mut pkhs), cptr(&mut pbh),
                                    cptr(&mut nc_i), cptr(&mut mc_i), cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut r_i),
                                    cptr(&mut nr_i), cptr(&mut qs_f), cptr(&mut psc_o), cptr(&mut prs_o),
                                ],
                            )?;
                            // 2) Parallel 2-level histogram top-B selection with +1.0 cache stickiness
                            let (mut psc_i, mut pcm_i, mut nc_2, mut mc_2, mut nh_2, mut nkv_2, mut nr_2) =
                                (p_zsc, z.d_cmap.ptr, n_ch_far as i32, z.max_chunks as i32, n_head as i32, n_kv as i32, chunk_r as i32);
                            let (mut bdg_f, mut minc_i, mut ms_2, mut stk_f, mut psm_o, mut psi_o, mut pscnt_o) =
                                (0.04f32, 16i32, z.max_sel as i32, 1.0f32, p_zsm, z.d_sel_ids.ptr, z.d_sel_cnt.ptr);
                            let smem_bytes = (z.max_chunks * 4) as u32;
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.zha_pick_select_dec_multi,
                                (n_kv as u32, 1, 1),
                                (1024, 1, 1),
                                smem_bytes,
                                self.cu.st_main,
                                &mut [
                                    cptr(&mut psc_i), cptr(&mut pcm_i), cptr(&mut nc_2), cptr(&mut mc_2), cptr(&mut nh_2),
                                    cptr(&mut nkv_2), cptr(&mut nr_2), cptr(&mut bdg_f), cptr(&mut minc_i), cptr(&mut ms_2),
                                    cptr(&mut stk_f), cptr(&mut psm_o), cptr(&mut psi_o), cptr(&mut pscnt_o),
                                ],
                            )?;
                            // 3) Pool fill for cache misses only (zero PCIe traffic on cache hits!)
                            let (mut plkc, mut plks, mut plvc, mut plvs, mut pcm2, mut pow, mut phn, mut psi2, mut psc2, mut ppkc, mut ppks, mut ppvc, mut ppvs) =
                                (z.h_lkc.dev, z.h_lks.dev, z.h_lvc.dev, z.h_lvs.dev, z.d_cmap.ptr, z.d_owner.ptr, z.d_hand.ptr, z.d_sel_ids.ptr, z.d_sel_cnt.ptr, z.d_pkc.ptr, z.d_pks.ptr, z.d_pvc.ptr, z.d_pvs.ptr);
                            let (mut nkv_f, mut hd_f, mut c_f, mut p_f, mut mc_f, mut ms_f) =
                                (n_kv as i32, dim as i32, z.csz as i32, z.pool_chunks as i32, z.max_chunks as i32, z.max_sel as i32);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.zha_pool_fill,
                                (n_kv as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [
                                    cptr(&mut plkc), cptr(&mut plks), cptr(&mut plvc), cptr(&mut plvs),
                                    cptr(&mut pcm2), cptr(&mut pow), cptr(&mut phn), cptr(&mut psi2), cptr(&mut psc2),
                                    cptr(&mut ppkc), cptr(&mut ppks), cptr(&mut ppvc), cptr(&mut ppvs),
                                    cptr(&mut nkv_f), cptr(&mut hd_f), cptr(&mut c_f), cptr(&mut p_f), cptr(&mut mc_f), cptr(&mut ms_f),
                                ],
                            )?;
                            // 4) Unselected far-chunk tail summary approximation
                            let (mut psc_t, mut prs_t, mut psm_t, mut pvhc_t, mut pvhs_t) =
                                (p_zsc, p_zrs, p_zsm, z.d_vhc.ptr, z.d_vhs.ptr);
                            let (mut nc_t, mut mc_t, mut nh_t, mut nkv_t, mut r_t, mut nr_t, mut ptp_t) =
                                (n_ch_far as i32, z.max_chunks as i32, n_head as i32, n_kv as i32, z.rcnt as i32, chunk_r as i32, p_ztp);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.zha_tail_dec_multi,
                                (n_head as u32, chunk_r as u32, 1),
                                (128, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [
                                    cptr(&mut psc_t), cptr(&mut prs_t), cptr(&mut psm_t), cptr(&mut pvhc_t), cptr(&mut pvhs_t),
                                    cptr(&mut nc_t), cptr(&mut mc_t), cptr(&mut nh_t), cptr(&mut nkv_t), cptr(&mut r_t), cptr(&mut nr_t), cptr(&mut ptp_t),
                                ],
                            )?;
                            // 5) Multi-row exact pool + recent ring attention merged with tail + virtual sink
                            let (mut pq3, mut pr3, mut psk3, mut prb3, mut ppkc3, mut ppks3, mut ppvc3, mut ppvs3) =
                                (q_b, r_b, sk_b, lw.attn_rel_bias.gpu.ptr, z.d_pkc.ptr, z.d_pks.ptr, z.d_pvc.ptr, z.d_pvs.ptr);
                            let (mut prk3, mut prv3, mut ring_3, mut fmt_3, mut pcm3, mut psi3, mut psc3, mut ptp3, mut po3) =
                                (z.d_recent_k.ptr, z.d_recent_v.ptr, z.recent_ring as i32, KvFmt::Q8_0 as i32, z.d_cmap.ptr, z.d_sel_ids.ptr, z.d_sel_cnt.ptr, p_ztp, o_b);
                            let (mut nh_3, mut nkv_3, mut hd_3, mut nr_3, mut ext_3, mut c_3, mut p_3, mut nc_3, mut mc_3, mut ms_3, mut qs_3, mut pos_3, mut rows_3) =
                                (n_head as i32, n_kv as i32, dim as i32, n_rel as i32, extent as i32, z.csz as i32, z.pool_chunks as i32, n_ch_far as i32, z.max_chunks as i32, z.max_sel as i32, qscale, p_start as i64, chunk_r as i32);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.zha_exact_dec_multi,
                                (n_head as u32, chunk_r as u32, 1),
                                (128, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [
                                    cptr(&mut pq3), cptr(&mut pr3), cptr(&mut psk3), cptr(&mut prb3),
                                    cptr(&mut ppkc3), cptr(&mut ppks3), cptr(&mut ppvc3), cptr(&mut ppvs3),
                                    cptr(&mut prk3), cptr(&mut prv3), cptr(&mut ring_3), cptr(&mut fmt_3),
                                    cptr(&mut pcm3), cptr(&mut psi3), cptr(&mut psc3), cptr(&mut ptp3), cptr(&mut po3),
                                    cptr(&mut nh_3), cptr(&mut nkv_3), cptr(&mut hd_3), cptr(&mut nr_3), cptr(&mut ext_3),
                                    cptr(&mut c_3), cptr(&mut p_3), cptr(&mut nc_3), cptr(&mut mc_3), cptr(&mut ms_3),
                                    cptr(&mut qs_3), cptr(&mut pos_3), cptr(&mut rows_3),
                                ],
                            )?;
                        }
                        t0 += chunk_r;
                    }
                } else {
                    let window_i = if lw.is_full { 0i32 } else { self.spec.swa as i32 };
                    let (mut pq, mut pr, mut psk, mut prb, mut pkc, mut pvc, mut po) =
                        (self.scratch.d_q.ptr, self.scratch.d_rel.ptr, self.scratch.d_sink.ptr, lw.attn_rel_bias.gpu.ptr, keys_cache, vals_cache, self.scratch.d_attn_o.ptr);
                    let (mut nh_i, mut nkv_i, mut dim_i, mut nr_i, mut ext_i, mut win_i, mut r_i, mut fmt_i, mut qs_f, mut p0_i, mut nrw_i) =
                        (n_head as i32, n_kv as i32, dim as i32, n_rel as i32, extent as i32, window_i, ring_i as i32, kv_fmt_i, qscale, pos0 as i64, rows as i32);
                    // Prefill (rows > 8) with 24 heads on 8 key heads, head_dim 128 and 16 relative values runs the
                    // tensor-core kernel (issue #34): 64 rows and one key head a block, mma.m16n8k16 over 64-key
                    // tiles of halves in shared memory, the reference's numbers (poly/inkling2.cu:2214).  Its output
                    // is not bit-identical to the SIMT kernels (q and the weights are rounded to halves, as the
                    // reference does), so STRATA8GB_ATTN_SIMT=1 keeps the SIMT tiled kernel (issue #22: 16 rows a
                    // block, a 32-key tile in shared memory, bit-identical to ink_flash_exact) as the A/B switch.
                    // Everything else keeps the one-row-per-block kernels: same KV layouts, same
                    // window/ring/rel-bias semantics.  Grid is (row tiles, n_kv) so the blocks resident together
                    // are neighbouring row tiles of ONE key head: their key ranges overlap by the window, which is
                    // what keeps the staged tiles in L2 instead of DRAM.
                    let attn_simt = std::env::var("STRATA8GB_ATTN_SIMT").map(|v| v == "1").unwrap_or(false);
                    let attn_tc = rows > 8 && n_head == n_kv * 3 && dim == 128 && n_rel == 16 && !attn_simt
                        && self.cu.sm_major >= 8;
                    if attn_tc {
                        static TC_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                        if !TC_ON.swap(true, std::sync::atomic::Ordering::Relaxed) {
                            eprintln!("[strata8gb] prefill attention: ink_flash_tc_kernel (tensor cores, 64 rows a block); STRATA8GB_ATTN_SIMT=1 for the SIMT tiled kernel");
                        }
                    }
                    let (attn_fn, attn_grid, attn_blk, attn_smem) = if attn_tc {
                        (self.kernels.ink_flash_tc, ((rows as u32 + 63) / 64, n_kv as u32, 1), (384, 1, 1), crate::cuda_src::INK_TC_SMEM_BYTES)
                    } else if rows > 8 && n_head == n_kv * 3 && dim == 128 {
                        let wrows = 16u32;
                        (self.kernels.ink_flash_gqa3_tile, ((rows as u32 + wrows - 1) / wrows, n_kv as u32, 1), (wrows * 32, 1, 1), 0u32)
                    } else if rows > 8 && n_head == n_kv * 3 {
                        (self.kernels.ink_flash_gqa3, (n_kv as u32, rows as u32, 1), (128, 1, 1), 0u32)
                    } else {
                        (self.kernels.ink_flash_exact, (n_head as u32, rows as u32, 1), (128, 1, 1), 0u32)
                    };
                    self.kernels.launch(
                        &self.cu,
                        attn_fn,
                        attn_grid,
                        attn_blk,
                        attn_smem,
                        self.cu.st_main,
                        &mut [
                            cptr(&mut pq), cptr(&mut pr), cptr(&mut psk), cptr(&mut prb),
                            cptr(&mut pkc), cptr(&mut pvc), cptr(&mut po),
                            cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut dim_i), cptr(&mut nr_i), cptr(&mut ext_i),
                            cptr(&mut win_i), cptr(&mut r_i), cptr(&mut fmt_i), cptr(&mut qs_f), cptr(&mut p0_i), cptr(&mut nrw_i),
                        ],
                    )?;
                }

                if do_prof {
                    let ev = self.prof_events.as_ref().unwrap().evs[v_idx * 6 + 2];
                    self.cu.record_event(ev)?;
                }
                if ph_on { if let Some(&e) = self.scratch.ph_evs.get(1 + 8 * v_idx + 4) { unsafe { self.cu.api.ck((self.cu.api.cu_event_record)(e as *mut c_void, self.cu.st_main), "ph_rec_b4")?; } } }
                // 5) Fused Gate * Sigmoid -> Q8_1 (decode/verify) or cuBLAS FP16 (prefill rows > 8)
                if rows <= 8 {
                    let (mut px, mut pg, mut pq, mut ni, mut nr) =
                        (self.scratch.d_attn_o.ptr, self.scratch.d_gate.ptr, self.scratch.d_x_q8[0].ptr, (n_head * dim) as i32, rows as i32);
                    self.kernels.launch(&self.cu, self.kernels.ink_mul_sigmoid_q8_1, (rows as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut px), cptr(&mut pg), cptr(&mut pq), cptr(&mut ni), cptr(&mut nr)])?;
                    self.launch_mmvq(&lw.attn_output, self.scratch.d_x_q8[0].ptr, self.scratch.d_delta.ptr, rows)?;
                } else {
                    let n_tot = rows * n_head * dim;
                    let (mut px, mut pg, mut pn) = (self.scratch.d_attn_o.ptr, self.scratch.d_gate.ptr, n_tot);
                    self.kernels.launch(&self.cu, self.kernels.ink_mul_sigmoid, (((n_tot + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut px), cptr(&mut pg), cptr(&mut pn)])?;
                    self.launch_proj_one(&lw.attn_output, self.scratch.d_attn_o.ptr, self.scratch.d_x_q8[0].ptr, self.scratch.d_delta.ptr, rows, false)?;
                }
                {
                    let is_blk_start = (il % self.spec.blk_size) == 0;
                    let mode_i = if is_blk_start { 1i32 } else { 0i32 };
                    let keep_ptr = if is_blk_start { self.scratch.d_bl[il / self.spec.blk_size].ptr } else { 0u64 };
                    let post_norm = 1.0f32 / ((taps + 1) as f32).sqrt();
                    let (mut px, mut pst, mut psnp, mut pw, mut po, mut pacc, mut pk, mut ch_i, mut tp_i, mut r_i, mut nm_f, mut md_i) =
                        (self.scratch.d_delta.ptr, as_ptr, asnp, lw.attn_post_conv.gpu.ptr, self.scratch.d_cur_buf[0].ptr, self.scratch.d_r.ptr, keep_ptr, n_embd as i32, taps as i32, rows as i32, post_norm, mode_i);
                    self.kernels.launch(&self.cu, self.kernels.ink_conv_update, (((n_embd + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut px), cptr(&mut pst), cptr(&mut psnp), cptr(&mut pw), cptr(&mut po), cptr(&mut pacc), cptr(&mut pk), cptr(&mut ch_i), cptr(&mut tp_i), cptr(&mut r_i), cptr(&mut nm_f), cptr(&mut md_i)])?;
                }

                // 6) Active AttnRes states before FFN (now block start il%6==0 just pushed bl_[il/6]!)
                cur_states.clear();
                let nb_ffn = il / self.spec.blk_size + 1; // il=0..5 -> 1; il=6..11 -> 2; il=12..17 -> 3; il=18..23 -> 4
                for b in 0..nb_ffn.min(4) {
                    cur_states.push(self.scratch.d_bl[b].ptr);
                }
                cur_states.push(self.scratch.d_r.ptr);

                if pass == 0 {
                    self.launch_mix(&cur_states, lw.ffn_res_query.gpu.ptr, &[self.scratch.d_mix_out[0].ptr], lw.ffn_norm.gpu.ptr, self.scratch.d_x_norm[0].ptr, self.scratch.d_x_q8[0].ptr, rows)?;
                } else {
                    self.launch_mix(&cur_states, lw.ffn_res_query.gpu.ptr, &[self.scratch.d_mix_out[0].ptr], 0, 0, 0, rows)?;
                    let ci = il - self.spec.loop_start;
                    let lf = lw.loop_ffn.as_ref().unwrap();
                    let mut cargs = CtrlKernelArgs {
                        cur: [self.scratch.d_mix_out[0].ptr, 0, 0],
                        msg: [self.scratch.d_loop_msg[3].ptr, 0, 0],
                        w_down: [lf.down.gpu.ptr, 0, 0],
                        w_gain: [lf.gain.gpu.ptr, 0, 0],
                        w_forget: [lf.forget.gpu.ptr, 0, 0],
                        ch: [self.scratch.d_ch[0].ptr, 0, 0],
                        out: [self.scratch.d_cur_buf[0].ptr, 0, 0],
                        count: 1, n_embd: n_embd as i32, rank: self.spec.gate_rank as i32,
                        bf16: if self.opts.loop_bf16 { 1 } else { 0 },
                        norm_w: [lw.ffn_norm.gpu.ptr, 0, 0],
                        norm_out: [self.scratch.d_x_norm[0].ptr, 0, 0],
                        q8_out: [self.scratch.d_x_q8[0].ptr, 0, 0],
                        eps: self.spec.eps, pad: 0,
                    };
                    self.kernels.launch(&self.cu, self.kernels.ink_ctrl_down, (self.spec.gate_rank as u32, rows as u32, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut cargs)])?;
                    self.kernels.launch(&self.cu, self.kernels.ink_control3_gate_rms_q8, (1, rows as u32, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut cargs)])?;
                }

                if ph_on { if let Some(&e) = self.scratch.ph_evs.get(1 + 8 * v_idx + 5) { unsafe { self.cu.api.ck((self.cu.api.cu_event_record)(e as *mut c_void, self.cu.st_main), "ph_rec_b5")?; } } }
                // 7) MoE router + Doorbell (rows <= 8) OR Overlapped 64-Row Prefill GPU+CPU MoE (rows > 8)
                self.launch_proj_one(&lw.ffn_gate_inp, self.scratch.d_x_norm[0].ptr, self.scratch.d_x_q8[0].ptr, self.scratch.d_r_logits.ptr, rows, false)?;
                let skip_from = if self.opts.tail_skip == 0 || self.opts.tail_skip > self.spec.n_used {
                    self.spec.n_used as i32
                } else {
                    self.opts.tail_skip as i32
                };
                if rows > 8 {
                    let pf_prof = self.opts.profile && !self.prof_active;
                    let t_rp = if pf_prof { Some(Instant::now()) } else { None };
                    let n_used = self.spec.n_used;
                    let count_u = rows * n_used;
                    let (mut p_rl, mut ne_e, mut nu_e, mut nr_e, mut p_bi, mut ws_e, mut p_ids, mut p_rw, mut p_us) = (
                        self.scratch.d_r_logits.ptr, self.spec.n_expert as i32, n_used as i32, rows as i32,
                        lw.exp_probs_b.gpu.ptr, self.spec.w_scale, self.scratch.d_moe_ids.ptr, self.scratch.d_moe_w.ptr, self.moe.d_uses[il].ptr,
                    );
                    self.kernels.launch(
                        &self.cu, self.kernels.route_rows_only, (rows as u32, 1, 1), (32, 1, 1), 0, self.cu.st_main,
                        &mut [cptr(&mut p_rl), cptr(&mut ne_e), cptr(&mut nu_e), cptr(&mut nr_e), cptr(&mut p_bi), cptr(&mut ws_e), cptr(&mut p_ids), cptr(&mut p_rw), cptr(&mut p_us)],
                    )?;
                    if ph_on { if let Some(&e) = self.scratch.ph_evs.get(1 + 8 * v_idx + 6) { unsafe { self.cu.api.ck((self.cu.api.cu_event_record)(e as *mut c_void, self.cu.st_main), "ph_rec_b6")?; } } }
                    // Route+pack (issue #10): one warp per expert counts its picks, one small block scans the 128
                    // counts into the two segments, then one warp per expert emits its picks in ascending pick
                    // order - three launches on st_main, no atomics, no memset, and no kernel store to host
                    // memory (so no __threadfence_system). One DtoH of the counters and one of the header fill the
                    // existing pinned host buffers; the event below orders them for the single host sync that
                    // follows. Layout and host reads are unchanged.
                    let sort_cnt = self.scratch.d_pf_sort.ptr;
                    let sort_off = sort_cnt + (self.spec.n_expert * 4) as u64;
                    let sort_hdr = sort_cnt + (2 * self.spec.n_expert * 4) as u64;
                    let total_picks = count_u as i32;
                    let pack_blocks = (((self.spec.n_expert + 7) / 8).max(1)) as u32;
                    let (mut p_cids, mut p_ctot, mut p_cne, mut p_ccnt) =
                        (self.scratch.d_moe_ids.ptr, total_picks, self.spec.n_expert as i32, sort_cnt);
                    self.kernels.launch(
                        &self.cu, self.kernels.moe_pack_count, (pack_blocks, 1, 1), (256, 1, 1), 0, self.cu.st_main,
                        &mut [cptr(&mut p_cids), cptr(&mut p_ctot), cptr(&mut p_cne), cptr(&mut p_ccnt)],
                    )?;
                    let (mut p_pcnt, mut p_pne, mut p_pgus, mut p_poff, mut p_phdr) =
                        (sort_cnt, self.spec.n_expert as i32, self.moe.d_gu_slots[il].ptr, sort_off, sort_hdr);
                    self.kernels.launch(
                        &self.cu, self.kernels.moe_pack_prefix, (1, 1, 1), (256, 1, 1), 0, self.cu.st_main,
                        &mut [cptr(&mut p_pcnt), cptr(&mut p_pne), cptr(&mut p_pgus), cptr(&mut p_poff), cptr(&mut p_phdr)],
                    )?;
                    let (mut p_eids, mut p_ewts, mut p_etot, mut p_enu, mut p_ene, mut p_er, mut p_ew, mut p_ee, mut p_eoff) = (
                        self.scratch.d_moe_ids.ptr, self.scratch.d_moe_w.ptr, total_picks, n_used as i32,
                        self.spec.n_expert as i32, self.scratch.d_pf_rows.ptr, self.scratch.d_pf_wts.ptr,
                        self.scratch.d_pf_eid.ptr, sort_off,
                    );
                    self.kernels.launch(
                        &self.cu, self.kernels.moe_pack_emit, (pack_blocks, 1, 1), (256, 1, 1), 0, self.cu.st_main,
                        &mut [cptr(&mut p_eids), cptr(&mut p_ewts), cptr(&mut p_etot), cptr(&mut p_enu), cptr(&mut p_ene), cptr(&mut p_er), cptr(&mut p_ew), cptr(&mut p_ee), cptr(&mut p_eoff)],
                    )?;
                    // d_cnt and d_hdr are untouched by the emit, so the copies carry exactly the prefix's numbers.
                    self.cu.dtoh_async(
                        unsafe { std::slice::from_raw_parts_mut(self.scratch.h_pf_ids.host as *mut u8, self.spec.n_expert * 4) },
                        sort_cnt, self.cu.st_main,
                    )?;
                    self.cu.dtoh_async(
                        unsafe { std::slice::from_raw_parts_mut(self.scratch.h_pf_hdr.host as *mut u8, 8) },
                        sort_hdr, self.cu.st_main,
                    )?;
                    if ph_on { if let Some(&e) = self.scratch.ph_evs.get(1 + 8 * v_idx + 7) { unsafe { self.cu.api.ck((self.cu.api.cu_event_record)(e as *mut c_void, self.cu.st_main), "ph_rec_b7")?; } } }
                    unsafe { self.cu.api.ck((self.cu.api.cu_event_record)(self.cu.ev_swap, self.cu.st_main), "ev_pk")?; }
                    // Queue delta zero + single layer-wide FP16 gather BEFORE syncing ev_swap!
                    self.cu.memset_zero_async(self.scratch.d_delta.ptr, rows * n_embd * 4, self.cu.st_main)?;
                    let rb_x = (n_embd / 32) * 36;
                    let (mut px, mut pr, mut po, mut rb_g, mut kr_g) =
                        (self.scratch.d_x_q8[0].ptr, self.scratch.d_pf_rows.ptr, self.scratch.d_pf_x_q8.ptr, rb_x as i32, count_u as i32);
                    self.kernels.launch(
                        &self.cu, self.kernels.moe_gather_q8, (((count_u * rb_x + 255) / 256) as u32, 1, 1),
                        (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut px), cptr(&mut pr), cptr(&mut po), cptr(&mut rb_g), cptr(&mut kr_g)],
                    )?;
                    self.cu.kick();

                    // ---- STAGER, stream-ahead (C++ STRATA_PREFILL_STREAM_AHEAD, prefill.cpp:348-358): the fills
                    // for visit k are kicked at visit k-1, so the host->pinned copy of the next visit
                    // overlaps this visit's DMA and compute instead of alternating with them. Windows come
                    // from the resident mask alone (no pack dependency); each window's DMA chains behind its
                    // fill flag through a GPU wait kernel; the schedule and the worker barrier live in scratch,
                    // so the fill closure borrows nothing from this frame and the host never waits on a fill.
                    let stage_visit = |layers: &[LayerWeights], visits: &[(usize, usize)], spec: &ModelSpec, moe: &HybridMoECache,
                                       scratch: &mut EngineScratch, cu: &CuContextState, kernels: &CudaKernels, k: usize|
                     -> Result<(), String> {
                        let (il_k, _) = visits[k];
                        let lk = &layers[il_k];
                        let gu_len_k = lk.gu_exp_bytes;
                        let dn_len_k = lk.dn_exp_bytes;
                        let exp_stride_k = (gu_len_k + dn_len_k + 255) & !255;
                        let bank_exps_k = scratch.stream_bank_exps;
                        let mut win_exps_k: Vec<Vec<i32>> = Vec::new();
                        {
                            let mut cur: Vec<i32> = Vec::new();
                            for e in 0..spec.n_expert {
                                if moe.resident[il_k][e] >= 0 { continue; }
                                cur.push(e as i32);
                                if cur.len() == bank_exps_k { win_exps_k.push(std::mem::take(&mut cur)); }
                            }
                            if !cur.is_empty() { win_exps_k.push(cur); }
                        }
                        let n_windows_k = win_exps_k.len();
                        let slot = k & 1;
                        let win_base_k = scratch.pf_win_seq;
                        {
                            // the pool runs ONE background job at a time: the previous batch (any slot) must be
                            // complete before its workers are handed the next one, or completion accounting tears
                            let prev_seq = scratch.stager_last_seq;
                            if prev_seq != 0 {
                                while !moe.pool.bg_done(prev_seq) { std::hint::spin_loop(); }
                            }
                            let r = &mut scratch.stager_rec[slot];
                            r.win_base = win_base_k;
                            r.n_windows = n_windows_k;
                            r.direct = scratch.pinned_pool.is_some();
                            r.il = il_k;
                            r.pool_off = scratch.pinned_stride.iter().take(il_k).map(|sp| sp * spec.n_expert).sum();
                            if n_windows_k > 0 {
                                r.exp_stride = exp_stride_k;
                                r.gu_len = gu_len_k;
                                r.dn_len = dn_len_k;
                                r.gu_host = lk.gu_host_ptr as usize;
                                r.dn_host = lk.dn_host_ptr as usize;
                                for pi in 0..8 { r.pins[pi] = scratch.h_stream_pin[pi].host as usize; }
                                r.flat.clear();
                                r.woff.clear();
                                r.woff.push(0);
                                for w in &win_exps_k { r.flat.extend_from_slice(w); r.woff.push(r.flat.len()); }
                                for b in r.bar.iter() { b.store(0, AtomicOrd::Release); }
                            }
                        }
                        if n_windows_k > 0 && !scratch.pinned_pool.is_some() {
                            // pin safety: the pins this batch writes were last read by the DMAs of the
                            // previous ring lap (8 windows back) - wait their events before the pool overwrites.
                            let t_fence = Instant::now();
                            for k2 in 0..n_windows_k {
                                let w = win_base_k + k2;
                                if w >= 8 {
                                    unsafe { let _e = (cu.api.cu_event_sync)(scratch.pf_ev_dma[w & 7] as *mut c_void); }
                                }
                            }
                            STG_FENCE_NS.fetch_add(t_fence.elapsed().as_nanos() as u64, AtomicOrd::Relaxed);
                            STAGER_REC_ADDR.store(&scratch.stager_rec[slot] as *const StagerRec as usize, AtomicOrd::Release);
                            STAGER_FLAGS_ADDR.store(scratch.h_fill_flags.host as usize, AtomicOrd::Release);
                            // all pool workers fill ONE window cooperatively (segments striped by tid), meet at a
                            // two-counter barrier, and the last arriver raises that window's fill flag.
                            let bg_fill = |tid: usize, nt: usize| {
                                let r = unsafe { &*(STAGER_REC_ADDR.load(AtomicOrd::Acquire) as *const StagerRec) };
                                let nt = nt.max(1);
                                for wl in 0..r.n_windows {
                                    let w = r.win_base + wl;
                                    let st = r.woff[wl];
                                    let en = r.woff[wl + 1];
                                    let pin = r.pins[w & 7] as *mut u8;
                                    let total_segs = (en - st) * 2;
                                    let mut seg = tid;
                                    while seg < total_segs {
                                        let ei = seg >> 1;
                                        let is_dn = (seg & 1) != 0;
                                        let e = r.flat[st + ei] as usize;
                                        unsafe {
                                            let dst_base = pin.add(ei * r.exp_stride);
                                            if !is_dn {
                                                quant::fast_stream_copy((r.gu_host as *const u8).add(e * r.gu_len), dst_base, r.gu_len);
                                            } else {
                                                quant::fast_stream_copy((r.dn_host as *const u8).add(e * r.dn_len), dst_base.add(r.gu_len), r.dn_len);
                                            }
                                        }
                                        seg += nt;
                                    }
                                    let bar = &r.bar[wl & 1];
                                    let target = nt * ((wl >> 1) + 1);
                                    let c = bar.fetch_add(1, AtomicOrd::AcqRel);
                                    if c + 1 == target {
                                        let fl = unsafe { &*(STAGER_FLAGS_ADDR.load(AtomicOrd::Acquire) as *const AtomicU64).add(w & 7) };
                                        fl.store(w as u64, AtomicOrd::Release);
                                    } else {
                                        while bar.load(AtomicOrd::Acquire) < target {
                                            std::hint::spin_loop();
                                        }
                                    }
                                }
                            };
                            let bg_seq = moe.pool.run_bg(&bg_fill);
                            scratch.stager_last_seq = bg_seq;
                        }
                        scratch.pf_win_seq = win_base_k + n_windows_k;
                        Ok(())
                    };
                    // DMA chain for a visit whose fills were kicked earlier. Called AFTER the previous visit's
                    // compute is queued, so ev_cmp[slot] already names that compute and the copy stream cannot
                    // overwrite a device slot the current visit still has to read.
                    let stage_dma = |scratch: &mut EngineScratch, cu: &CuContextState, kernels: &CudaKernels, k: usize| -> Result<(), String> {
                        let slot = k & 1;
                        let (win_base_k, n_windows_k, exp_stride_k, woff_k, direct_k, pool_off_k, flat_k) = {
                            let r = &scratch.stager_rec[slot];
                            (r.win_base, r.n_windows, r.exp_stride, r.woff.clone(), r.direct, r.pool_off, r.flat.clone())
                        };
                        if direct_k {
                            // pool mode: every expert is already in pinned RAM in ring-slot layout; one
                            // DMA per expert straight into the slot (device-slot fence via ev_cmp as below)
                            let pool_base = scratch.pinned_pool.as_ref().map(|p| p.host as usize).unwrap_or(0);
                            for k2 in 0..n_windows_k {
                                let w = win_base_k + k2;
                                let dslot = w & 3;
                                let pin_slot = w & 7;
                                unsafe {
                                    if w >= 4 { let _e = (cu.api.cu_stream_wait_event)(cu.st_swap, scratch.pf_ev_cmp[dslot] as *mut c_void, 0); }
                                    let dst_base = scratch.d_stream_exp[dslot].ptr;
                                    for (i, &e) in flat_k[woff_k[k2]..woff_k[k2 + 1]].iter().enumerate() {
                                        let src = pool_base + pool_off_k + (e as usize) * exp_stride_k;
                                        cu.htod_async(dst_base + (i * exp_stride_k) as u64, std::slice::from_raw_parts(src as *const u8, exp_stride_k), cu.st_swap)?;
                                    }
                                    cu.api.ck((cu.api.cu_event_record)(scratch.pf_ev_dma[pin_slot] as *mut c_void, cu.st_swap), "ev_pd_n")?;
                                    let _ = (cu.api.cu_stream_query)(cu.st_swap);
                                }
                            }
                            { let t_d = Instant::now(); let _ = (cu.api.cu_stream_query)(cu.st_swap); STG_DDMA_NS.fetch_add(t_d.elapsed().as_nanos() as u64, AtomicOrd::Relaxed); }
                            return Ok(());
                        }
                        // per window: chain behind the previous compute of that device slot, then behind this
                        // window's fill flag, then the transfer, then the event (one per pin) for the compute side.
                        for k2 in 0..n_windows_k {
                            let w = win_base_k + k2;
                            let dslot = w & 3;
                            let pin_slot = w & 7;
                            let nb = (woff_k[k2 + 1] - woff_k[k2]) * exp_stride_k;
                            unsafe {
                                if w >= 4 { let _e = (cu.api.cu_stream_wait_event)(cu.st_swap, scratch.pf_ev_cmp[dslot] as *mut c_void, 0); }
                                let f_ptr = scratch.h_fill_flags.dev + ((pin_slot * 8) as u64);
                                let (mut p_f, mut until) = (f_ptr, w as u64);
                                kernels.launch(cu, kernels.stager_wait, (1, 1, 1), (32, 1, 1), 0, cu.st_swap, &mut [cptr(&mut p_f), cptr(&mut until)])?;
                                cu.htod_async(scratch.d_stream_exp[dslot].ptr, &scratch.h_stream_pin[pin_slot].as_slice()[..nb], cu.st_swap)?;
                                cu.api.ck((cu.api.cu_event_record)(scratch.pf_ev_dma[pin_slot] as *mut c_void, cu.st_swap), "ev_pd_n")?;
                                let _ = (cu.api.cu_stream_query)(cu.st_swap);
                            }
                        }
                        Ok(())
                    };

                    // kick order: visit 0 stages itself and visit 1; every later visit stages its successor
                    let direct_all = self.scratch.pinned_pool.is_some();
                    if direct_all {
                        // pool mode: no fills to hide, so each visit stages itself (same structure as the
                        // copy path before stream-ahead: DMA enqueue strictly after the previous compute)
                        stage_visit(&self.layers, &self.visits, &self.spec, &self.moe, &mut self.scratch, &self.cu, &self.kernels, v_idx)?;
                        stage_dma(&mut self.scratch, &self.cu, &self.kernels, v_idx)?;
                    } else if v_idx == 0 {
                        stage_visit(&self.layers, &self.visits, &self.spec, &self.moe, &mut self.scratch, &self.cu, &self.kernels, 0)?;
                        stage_dma(&mut self.scratch, &self.cu, &self.kernels, 0)?;
                        if 1 < nv_visits { stage_visit(&self.layers, &self.visits, &self.spec, &self.moe, &mut self.scratch, &self.cu, &self.kernels, 1)?; }
                    } else if v_idx + 1 < nv_visits {
                        stage_visit(&self.layers, &self.visits, &self.spec, &self.moe, &mut self.scratch, &self.cu, &self.kernels, v_idx + 1)?;
                    }
                    // this visit's own windows were staged one visit ago (or just now for visit 0)
                    let (win_base, n_windows, win_exps): (usize, usize, Vec<Vec<i32>>) = {
                        let r = &self.scratch.stager_rec[v_idx & 1];
                        let mut we: Vec<Vec<i32>> = Vec::with_capacity(r.n_windows);
                        for wl in 0..r.n_windows {
                            we.push(r.flat[r.woff[wl]..r.woff[wl + 1]].to_vec());
                        }
                        (r.win_base, r.n_windows, we)
                    };
                    let (gu_len_p, dn_len_p, exp_stride_p) = (lw.gu_exp_bytes, lw.dn_exp_bytes, (lw.gu_exp_bytes + lw.dn_exp_bytes + 255) & !255);
                    let (gu_ty_p, dn_ty_p) = (lw.gu_ty as i32, lw.dn_ty as i32);
                    let (beta_sp, lb_sp) = (self.spec.situ_beta, self.spec.situ_lb);

                    // Host wait for THIS visit's pack: the counts/header below are a DtoH on st_main ordered by
                    // ev_swap. The fill kick for the next visit is already in flight, so this wait overlaps it.
                    unsafe { self.cu.api.ck((self.cu.api.cu_event_sync)(self.cu.ev_swap), "ev_pk_s")?; }
                    if self.opts.profile { if let Some(pe) = &self.prof_events { let ev = pe.evs[v_idx * 6 + 4]; self.cu.record_event(ev)?; } }

                    let cnts = unsafe { std::slice::from_raw_parts(self.scratch.h_pf_ids.host as *const i32, self.spec.n_expert) };
                    if let Some(t) = t_rp { self.prof.pf_route_pack_ms += t.elapsed().as_secs_f64() * 1000.0; }

                    let (gu_len, dn_len, exp_stride) = (gu_len_p, dn_len_p, exp_stride_p);
                    let (gu_ty_i, dn_ty_i) = (gu_ty_p, dn_ty_p);
                    let (beta_s, lb_s) = (beta_sp, lb_sp);
                    let rb_s = (n_ff / 32) * 36;
                    // Grouped-quantized prefill: the pack kernel lays the picks out as [all resident picks | all miss
                    // picks], so every pass below reads one contiguous range of d_pf_rows / d_pf_wts / d_pf_x_q8.
                    // Picks per grouped launch: moe_group_gpu holds at most 256 groups of <= 8 picks, so a slice stays
                    // small enough that the group table can never overflow (worst case ~208 groups at 768 picks).
                    let pf_grp_chunk = 768usize;
                    let (res_u, miss_u) = {
                        let hdr = unsafe { std::slice::from_raw_parts(self.scratch.h_pf_hdr.host as *const i32, 2) };
                        (hdr[0].max(0) as usize, hdr[1].max(0) as usize)
                    };
                    // Issue #10: the two header words are the prefix's own totals, so this holds by construction;
                    // a mismatch means the DtoH copy or the counter scratch was misordered (the pack's one contract).
                    if res_u + miss_u != count_u {
                        eprintln!(
                            "[strata8gb] pack invariant broken at layer {}: res={} miss={} picks={}",
                            il, res_u, miss_u, count_u
                        );
                    }
                    // Test hook (issue #10): STRATA8GB_PACK_DUMP=<base> writes this layer-chunk's packing arrays
                    // {picks, res, miss, n_expert, pf_rows, pf_wts, pf_eid} to <base>.L<layer>.p<pos>.pack, so two
                    // binaries can be diffed on the same prompt. One env lookup per layer-chunk, nothing else unless set.
                    if let Some(dump) = std::env::var_os("STRATA8GB_PACK_DUMP") {
                        let mut rows_b = vec![0u8; count_u * 4];
                        let mut wts_b = vec![0u8; count_u * 4];
                        let mut eid_b = vec![0u8; count_u * 4];
                        self.cu.dtoh(&mut rows_b, self.scratch.d_pf_rows.ptr)?;
                        self.cu.dtoh(&mut wts_b, self.scratch.d_pf_wts.ptr)?;
                        self.cu.dtoh(&mut eid_b, self.scratch.d_pf_eid.ptr)?;
                        let mut all = Vec::with_capacity(16 + rows_b.len() + wts_b.len() + eid_b.len());
                        all.extend_from_slice(&(count_u as u32).to_le_bytes());
                        all.extend_from_slice(&(res_u as u32).to_le_bytes());
                        all.extend_from_slice(&(miss_u as u32).to_le_bytes());
                        all.extend_from_slice(&(self.spec.n_expert as u32).to_le_bytes());
                        all.extend_from_slice(&rows_b);
                        all.extend_from_slice(&wts_b);
                        all.extend_from_slice(&eid_b);
                        let path = format!("{}.L{}.p{}.pack", std::path::Path::new(&dump).display(), il, pos0);
                        fs::write(&path, &all).map_err(|e| format!("pack dump {}: {}", path, e))?;
                    }

                    // Pick lists per STAGED window (the windows themselves were built pre-sync from
                    // the resident mask; here we only map this layer's picks onto them).
                    let mut win_picks: Vec<(usize, usize, Vec<i32>)> = Vec::with_capacity(n_windows); // (start_in_miss, np, ids_local)
                    {
                        let mut e_off = vec![0usize; self.spec.n_expert];
                        let mut acc = 0usize;
                        for e in 0..self.spec.n_expert {
                            if self.moe.resident[il][e] < 0 { e_off[e] = acc; acc += cnts[e] as usize; }
                        }
                        for w in 0..n_windows {
                            let mut ids_local: Vec<i32> = Vec::new();
                            let mut first = usize::MAX;
                            let mut np = 0usize;
                            for (ei, &e) in win_exps[w].iter().enumerate() {
                                let k = cnts[e as usize] as usize;
                                if k > 0 {
                                    if first == usize::MAX { first = e_off[e as usize]; }
                                    for _ in 0..k { ids_local.push(ei as i32); }
                                    np += k;
                                }
                            }
                            let start = if first == usize::MAX { e_off[win_exps[w][0] as usize] } else { first };
                            win_picks.push((start, np, ids_local));
                        }
                    }
                    debug_assert_eq!(win_picks.iter().map(|p| p.1).sum::<usize>(), miss_u);

                    // ---- Resident experts: fused int8 tensor-core passes straight off d_gu_slots (issue #11) ----
                    // The fused kernel decodes an expert's weight blocks to int8 in shared memory once per
                    // (128-row tile, 64-pick chunk) instead of once per group of <= 8 picks, and runs the
                    // products on mma.sync.m16n8k32 (see moe_fused_gu_tc_kernel's header). It needs IQ3_S /
                    // Q5_0 / IQ4_NL experts and the tile arithmetic to divide - IQ3_S's 256-value blocks, the
                    // 64-value stage, 128 down rows, 64 gate/up features; anything else keeps the grouped
                    // integer MMVQ passes below unchanged.
                    let fx_ty = |t: i32| t == 21 || t == 6 || t == 20;
                    let fx_ok = fx_ty(gu_ty_i) && fx_ty(dn_ty_i) && n_embd % 256 == 0 && n_embd % 128 == 0 && n_ff % 64 == 0;
                    if !fx_ok && il == 0 && pos0 == 0 {
                        eprintln!(
                            "[strata8gb] fused TC MoE off at layer {}: gu_ty={} dn_ty={} n_embd={} n_ff={}",
                            il, gu_ty_i, dn_ty_i, n_embd, n_ff
                        );
                    }
                    let t_res = if pf_prof { Some(Instant::now()) } else { None };
                    if fx_ok {
                        // one launch pair for the whole resident segment: grid.y walks the expert table,
                        // grid.z the 64-pick chunks of each expert (an expert past its last chunk exits at once)
                        if res_u > 0 {
                            let mut c_max = 0usize;
                            for e in 0..self.spec.n_expert {
                                let k = cnts[e].max(0) as usize;
                                if self.moe.resident[il][e] >= 0 && k > c_max { c_max = k; }
                            }
                            let gz = (((c_max + 63) / 64).max(1)) as u32;
                            let ny = self.spec.n_expert as u32;
                            let (mut p_sl, mut p_et, mut p_ct, mut p_ot) =
                                (self.moe.d_gu_slots[il].ptr, 0u64, sort_cnt, sort_off);
                            let (mut p_xq, mut p_hq, mut ty_g, mut nin_g, mut nout_g, mut bt, mut lbt) = (
                                self.scratch.d_pf_x_q8.ptr, self.scratch.d_moe_situ_q8.ptr, gu_ty_i,
                                n_embd as i32, n_ff as i32, beta_s, lb_s,
                            );
                            self.kernels.launch(
                                &self.cu, self.kernels.moe_fused_gu_tc, ((n_ff / 64) as u32, ny, gz), (256, 1, 1), 0, self.cu.st_main,
                                &mut [cptr(&mut p_sl), cptr(&mut p_et), cptr(&mut p_ct), cptr(&mut p_ot), cptr(&mut p_xq), cptr(&mut p_hq), cptr(&mut ty_g), cptr(&mut nin_g), cptr(&mut nout_g), cptr(&mut bt), cptr(&mut lbt)],
                            )?;
                            let (mut p_sd, mut p_dl, mut p_rm, mut p_wt, mut ty_d, mut nin_d, mut nout_d) = (
                                self.moe.d_dn_slots[il].ptr, self.scratch.d_delta.ptr, self.scratch.d_pf_rows.ptr,
                                self.scratch.d_pf_wts.ptr, dn_ty_i, n_ff as i32, n_embd as i32,
                            );
                            self.kernels.launch(
                                &self.cu, self.kernels.moe_fused_dn_tc, ((n_embd / 128) as u32, ny, gz), (256, 1, 1), 0, self.cu.st_main,
                                &mut [cptr(&mut p_sd), cptr(&mut p_et), cptr(&mut p_ct), cptr(&mut p_ot), cptr(&mut p_hq), cptr(&mut p_dl), cptr(&mut p_rm), cptr(&mut p_wt), cptr(&mut ty_d), cptr(&mut nin_d), cptr(&mut nout_d)],
                            )?;
                            self.cu.kick();
                        }
                    } else {
                    let mut rc = 0usize;
                    while rc < res_u {
                        let cc = pf_grp_chunk.min(res_u - rc);
                        let eid_p = self.scratch.d_pf_eid.ptr + (rc * 4) as u64;
                        let (mut p_gs0, mut p_id0, mut xe0, mut cnt0, mut nex0, mut p_grp) =
                            (self.moe.d_gu_slots[il].ptr, eid_p, 1i32, cc as i32, self.spec.n_expert as i32, self.scratch.d_moe_groups.ptr);
                        self.kernels.launch(&self.cu, self.kernels.moe_group_gpu, (1, 1, 1), (32, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut p_gs0), cptr(&mut p_id0), cptr(&mut xe0), cptr(&mut cnt0), cptr(&mut nex0), cptr(&mut p_grp)])?;
                        let xq = self.scratch.d_pf_x_q8.ptr + (rc * rb_x) as u64;
                        let gy = self.scratch.d_moe_gu_y.ptr + (rc * (2 * n_ff) * 4) as u64;
                        let (mut t_gu, mut p_gs, mut p_g1, mut p_x2, mut p_gy, mut nin_gu, mut nout_gu, mut is_dn0) =
                            (gu_ty_i, self.moe.d_gu_slots[il].ptr, self.scratch.d_moe_groups.ptr, xq, gy, n_embd as i32, (2 * n_ff) as i32, 0i32);
                        self.kernels.launch(&self.cu, self.kernels.moe_grouped_mmvq, (((2 * n_ff + 3) / 4) as u32, cc as u32, 1), (128, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut t_gu), cptr(&mut p_gs), cptr(&mut p_g1), cptr(&mut p_x2), cptr(&mut p_gy), cptr(&mut nin_gu), cptr(&mut nout_gu), cptr(&mut is_dn0)])?;
                        let sq = self.scratch.d_moe_situ_q8.ptr + (rc * rb_s) as u64;
                        let (mut p_gy2, mut p_no2, mut p_sq8, mut nff_i, mut cnt2, mut b_s2, mut lb_s2) =
                            (gy, 0u64, sq, n_ff as i32, cc as i32, beta_s, lb_s);
                        self.kernels.launch(&self.cu, self.kernels.situ_rows, (1, cc as u32, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut p_gy2), cptr(&mut p_no2), cptr(&mut p_sq8), cptr(&mut nff_i), cptr(&mut cnt2), cptr(&mut b_s2), cptr(&mut lb_s2)])?;
                        let dy = self.scratch.d_moe_dn_y.ptr + (rc * n_embd * 4) as u64;
                        let (mut t_dn, mut p_ds, mut p_g2, mut p_sq2, mut p_dy, mut nin_dn, mut nout_dn, mut is_dn1) =
                            (dn_ty_i, self.moe.d_dn_slots[il].ptr, self.scratch.d_moe_groups.ptr, sq, dy, n_ff as i32, n_embd as i32, 1i32);
                        self.kernels.launch(&self.cu, self.kernels.moe_grouped_mmvq, (((n_embd + 3) / 4) as u32, cc as u32, 1), (128, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut t_dn), cptr(&mut p_ds), cptr(&mut p_g2), cptr(&mut p_sq2), cptr(&mut p_dy), cptr(&mut nin_dn), cptr(&mut nout_dn), cptr(&mut is_dn1)])?;
                        let (mut pdn, mut pr2, mut pw2, mut pdel, mut ne_s, mut kr_d) =
                            (dy, self.scratch.d_pf_rows.ptr + (rc * 4) as u64, self.scratch.d_pf_wts.ptr + (rc * 4) as u64, self.scratch.d_delta.ptr, n_embd as i32, cc as i32);
                        self.kernels.launch(&self.cu, self.kernels.moe_scatter_add, ((((cc * n_embd) + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut pdn), cptr(&mut pr2), cptr(&mut pw2), cptr(&mut pdel), cptr(&mut ne_s), cptr(&mut kr_d)])?;
                        rc += cc;
                    }
                    if res_u > 0 { self.cu.kick(); }
                    }
                    if let Some(t) = t_res { self.prof.pf_res_moe_ms += t.elapsed().as_secs_f64() * 1000.0; }

                    // ---- Miss experts: compute only. Staging was queued pre-sync behind GPU-gated
                    // fill flags, so this loop enqueues work and never touches a host wait.
                    let t_miss = if pf_prof { Some(Instant::now()) } else { None };
                    let mut copy_ms_local = 0.0f64;
                    for bi in 0..n_windows {
                        let bank = (win_base + bi) & 3;
                        let (w_start, np, ids_all) = win_picks[bi].clone();
                        if np == 0 { continue; }
                        let off0 = res_u + w_start;
                        let nb = win_exps[bi].len();
                        // This window's DMA is already queued on the copy stream; compute waits its event.
                        unsafe { let _e = (self.cu.api.cu_stream_wait_event)(self.cu.st_main, self.scratch.pf_ev_dma[(win_base + bi) & 7] as *mut c_void, 0); }
                        let base_ptr = self.scratch.d_stream_exp[bank].ptr;
                        let mut hg: Vec<u64> = Vec::with_capacity(nb);
                        let mut hd: Vec<u64> = Vec::with_capacity(nb);
                        for ei in 0..nb { let p = base_ptr + (ei * exp_stride) as u64; hg.push(p); hd.push(p + gu_len as u64); }
                        self.cu.htod_async(self.scratch.d_bank_gu.ptr, unsafe { std::slice::from_raw_parts(hg.as_ptr() as *const u8, nb * 8) }, self.cu.st_main)?;
                        self.cu.htod_async(self.scratch.d_bank_dn.ptr, unsafe { std::slice::from_raw_parts(hd.as_ptr() as *const u8, nb * 8) }, self.cu.st_main)?;
                        if fx_ok {
                            // one launch pair for the window: grid.y is the window's expert slot (its blob
                            // pointer from d_bank_gu/d_bank_dn), eid_tab the global expert of each slot, so the
                            // kernel reads the pack's own count/offset tables and no pick slicing is needed
                            self.cu.htod_async(self.scratch.d_eid_ids.ptr, unsafe { std::slice::from_raw_parts(win_exps[bi].as_ptr() as *const u8, nb * 4) }, self.cu.st_main)?;
                            let mut c_max = 0usize;
                            for &e in win_exps[bi].iter() {
                                let k = cnts[e as usize].max(0) as usize;
                                if k > c_max { c_max = k; }
                            }
                            let gz = (((c_max + 63) / 64).max(1)) as u32;
                            let ny = nb as u32;
                            let (mut p_sl, mut p_et, mut p_ct, mut p_ot) =
                                (self.scratch.d_bank_gu.ptr, self.scratch.d_eid_ids.ptr, sort_cnt, sort_off);
                            let (mut p_xq, mut p_hq, mut ty_g, mut nin_g, mut nout_g, mut bt, mut lbt) = (
                                self.scratch.d_pf_x_q8.ptr, self.scratch.d_moe_situ_q8.ptr, gu_ty_i,
                                n_embd as i32, n_ff as i32, beta_s, lb_s,
                            );
                            self.kernels.launch(
                                &self.cu, self.kernels.moe_fused_gu_tc, ((n_ff / 64) as u32, ny, gz), (256, 1, 1), 0, self.cu.st_main,
                                &mut [cptr(&mut p_sl), cptr(&mut p_et), cptr(&mut p_ct), cptr(&mut p_ot), cptr(&mut p_xq), cptr(&mut p_hq), cptr(&mut ty_g), cptr(&mut nin_g), cptr(&mut nout_g), cptr(&mut bt), cptr(&mut lbt)],
                            )?;
                            let (mut p_sd, mut p_dl, mut p_rm, mut p_wt, mut ty_d, mut nin_d, mut nout_d) = (
                                self.scratch.d_bank_dn.ptr, self.scratch.d_delta.ptr, self.scratch.d_pf_rows.ptr,
                                self.scratch.d_pf_wts.ptr, dn_ty_i, n_ff as i32, n_embd as i32,
                            );
                            self.kernels.launch(
                                &self.cu, self.kernels.moe_fused_dn_tc, ((n_embd / 128) as u32, ny, gz), (256, 1, 1), 0, self.cu.st_main,
                                &mut [cptr(&mut p_sd), cptr(&mut p_et), cptr(&mut p_ct), cptr(&mut p_ot), cptr(&mut p_hq), cptr(&mut p_dl), cptr(&mut p_rm), cptr(&mut p_wt), cptr(&mut ty_d), cptr(&mut nin_d), cptr(&mut nout_d)],
                            )?;
                        } else {
                        // Compute in <= pf_grp_chunk pick slices: a window carries whole experts'
                        // picks (up to rows*n_used), but a grouped launch fits the 256-group table.
                        let mut p0 = 0usize;
                        while p0 < np {
                            let cc = pf_grp_chunk.min(np - p0);
                            let off = off0 + p0;
                            self.cu.htod_async(self.scratch.d_eid_ids.ptr, unsafe { std::slice::from_raw_parts(ids_all.as_ptr().add(p0) as *const u8, cc * 4) }, self.cu.st_main)?;
                            let (mut p_gs0, mut p_id0, mut xe0, mut cnt0, mut nex0, mut p_grp) =
                                (self.scratch.d_bank_gu.ptr, self.scratch.d_eid_ids.ptr, 1i32, cc as i32, nb as i32, self.scratch.d_moe_groups.ptr);
                            self.kernels.launch(&self.cu, self.kernels.moe_group_gpu, (1, 1, 1), (32, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut p_gs0), cptr(&mut p_id0), cptr(&mut xe0), cptr(&mut cnt0), cptr(&mut nex0), cptr(&mut p_grp)])?;
                            let xq = self.scratch.d_pf_x_q8.ptr + (off * rb_x) as u64;
                            let gy = self.scratch.d_moe_gu_y.ptr + (off * (2 * n_ff) * 4) as u64;
                            let (mut t_gu, mut p_gs, mut p_g1, mut p_x2, mut p_gy, mut nin_gu, mut nout_gu, mut is_dn0) =
                                (gu_ty_i, self.scratch.d_bank_gu.ptr, self.scratch.d_moe_groups.ptr, xq, gy, n_embd as i32, (2 * n_ff) as i32, 0i32);
                            self.kernels.launch(&self.cu, self.kernels.moe_grouped_mmvq, (((2 * n_ff + 3) / 4) as u32, cc as u32, 1), (128, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut t_gu), cptr(&mut p_gs), cptr(&mut p_g1), cptr(&mut p_x2), cptr(&mut p_gy), cptr(&mut nin_gu), cptr(&mut nout_gu), cptr(&mut is_dn0)])?;
                            let sq = self.scratch.d_moe_situ_q8.ptr + (off * rb_s) as u64;
                            let (mut p_gy2, mut p_no2, mut p_sq8, mut nff_i, mut cnt2, mut b_s2, mut lb_s2) =
                                (gy, 0u64, sq, n_ff as i32, cc as i32, beta_s, lb_s);
                            self.kernels.launch(&self.cu, self.kernels.situ_rows, (1, cc as u32, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut p_gy2), cptr(&mut p_no2), cptr(&mut p_sq8), cptr(&mut nff_i), cptr(&mut cnt2), cptr(&mut b_s2), cptr(&mut lb_s2)])?;
                            let dy = self.scratch.d_moe_dn_y.ptr + (off * n_embd * 4) as u64;
                            let (mut t_dn, mut p_ds, mut p_g2, mut p_sq2, mut p_dy, mut nin_dn, mut nout_dn, mut is_dn1) =
                                (dn_ty_i, self.scratch.d_bank_dn.ptr, self.scratch.d_moe_groups.ptr, sq, dy, n_ff as i32, n_embd as i32, 1i32);
                            self.kernels.launch(&self.cu, self.kernels.moe_grouped_mmvq, (((n_embd + 3) / 4) as u32, cc as u32, 1), (128, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut t_dn), cptr(&mut p_ds), cptr(&mut p_g2), cptr(&mut p_sq2), cptr(&mut p_dy), cptr(&mut nin_dn), cptr(&mut nout_dn), cptr(&mut is_dn1)])?;
                            let (mut pdn, mut pr2, mut pw2, mut pdel, mut ne_s, mut kr_d) =
                                (dy, self.scratch.d_pf_rows.ptr + (off * 4) as u64, self.scratch.d_pf_wts.ptr + (off * 4) as u64, self.scratch.d_delta.ptr, n_embd as i32, cc as i32);
                            self.kernels.launch(&self.cu, self.kernels.moe_scatter_add, ((((cc * n_embd) + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut pdn), cptr(&mut pr2), cptr(&mut pw2), cptr(&mut pdel), cptr(&mut ne_s), cptr(&mut kr_d)])?;
                            p0 += cc;
                        }
                        }
                        unsafe {
                            self.cu.api.ck((self.cu.api.cu_event_record)(self.scratch.pf_ev_cmp[bank] as *mut c_void, self.cu.st_main), "ev_pc_r")?;
                            self.cu.kick();
                        }
                    }
                    if v_idx + 1 < nv_visits && !direct_all {
                        stage_dma(&mut self.scratch, &self.cu, &self.kernels, v_idx + 1)?;
                    }
                    if let Some(t) = t_miss {
                        self.prof.pf_miss_copy_ms += copy_ms_local;
                        self.prof.pf_miss_dma_cmp_ms += (t.elapsed().as_secs_f64() * 1000.0 - copy_ms_local).max(0.0);
                    }
                    if self.opts.profile { if let Some(pe) = &self.prof_events { let ev = pe.evs[v_idx * 6 + 5]; self.cu.record_event(ev)?; } }
                } else {

                    {
                        let (mut p_rl, mut ne_e, mut nu_e, mut nr_e, mut p_bi, mut ws_e) =
                            (self.scratch.d_r_logits.ptr, self.spec.n_expert as i32, self.spec.n_used as i32, rows as i32, lw.exp_probs_b.gpu.ptr, self.spec.w_scale);
                        let (mut p_ids, mut p_rw, mut p_sl, mut sf_i, mut ly_i, mut p_xm2, mut p_hxp, mut ne_m) =
                            (self.scratch.d_moe_ids.ptr, self.scratch.d_moe_w.ptr, self.moe.d_gu_slots[il].ptr, skip_from, il as i32, self.scratch.d_x_norm[0].ptr, self.moe.hx_pin.dev, n_embd as i32);
                        let (mut p_bl, mut p_sq, mut p_us) = (self.moe.bell_pin.dev, self.moe.d_seq.ptr, self.moe.d_uses[il].ptr);
                        self.kernels.launch(
                            &self.cu, self.kernels.route_rows_ring, (1, 1, 1), (256, 1, 1), 0, self.cu.st_main,
                            &mut [
                                cptr(&mut p_rl), cptr(&mut ne_e), cptr(&mut nu_e), cptr(&mut nr_e), cptr(&mut p_bi), cptr(&mut ws_e),
                                cptr(&mut p_ids), cptr(&mut p_rw), cptr(&mut p_sl), cptr(&mut sf_i), cptr(&mut ly_i),
                                cptr(&mut p_xm2), cptr(&mut p_hxp), cptr(&mut ne_m), cptr(&mut p_bl), cptr(&mut p_sq), cptr(&mut p_us),
                            ],
                        )?;
                    }
                    if v_idx == 0 || (v_idx & 3) == 3 { self.cu.kick(); }
                    if do_prof {
                        let ev = self.prof_events.as_ref().unwrap().evs[v_idx * 6 + 3];
                        self.cu.record_event(ev)?;
                    }
                    let count_i = (rows * self.spec.n_used) as i32;
                    let has_gpu_exps = self.moe.layer_gpu_count[il] > 0;
                    if has_gpu_exps {
                        if rows > 1 {
                            let (mut p_gs0, mut p_id0, mut xe0, mut cnt0, mut nex0, mut p_grp) =
                                (self.moe.d_gu_slots[il].ptr, self.scratch.d_moe_ids.ptr, self.spec.n_used as i32, count_i, self.spec.n_expert as i32, self.scratch.d_moe_groups.ptr);
                            self.kernels.launch(&self.cu, self.kernels.moe_group_gpu, (1, 1, 1), (32, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut p_gs0), cptr(&mut p_id0), cptr(&mut xe0), cptr(&mut cnt0), cptr(&mut nex0), cptr(&mut p_grp)])?;
                            let (mut t_gu, mut p_gs, mut p_g1, mut p_x2, mut p_gy, mut nin_gu, mut nout_gu, mut is_dn0) =
                                (lw.gu_ty as i32, self.moe.d_gu_slots[il].ptr, self.scratch.d_moe_groups.ptr, self.scratch.d_x_q8[0].ptr, self.scratch.d_moe_gu_y.ptr, n_embd as i32, (2 * n_ff) as i32, 0i32);
                            self.kernels.launch(&self.cu, self.kernels.moe_grouped_mmvq, (((2 * n_ff + 3) / 4) as u32, count_i as u32, 1), (128, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut t_gu), cptr(&mut p_gs), cptr(&mut p_g1), cptr(&mut p_x2), cptr(&mut p_gy), cptr(&mut nin_gu), cptr(&mut nout_gu), cptr(&mut is_dn0)])?;
                            let (mut p_gy2, mut p_no, mut p_sq8, mut nff_i, mut cnt_2, mut b_s, mut lb_s) =
                                (self.scratch.d_moe_gu_y.ptr, 0u64, self.scratch.d_moe_situ_q8.ptr, n_ff as i32, count_i, self.spec.situ_beta, self.spec.situ_lb);
                            self.kernels.launch(&self.cu, self.kernels.situ_rows, (1, count_i as u32, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut p_gy2), cptr(&mut p_no), cptr(&mut p_sq8), cptr(&mut nff_i), cptr(&mut cnt_2), cptr(&mut b_s), cptr(&mut lb_s)])?;
                            self.cu.memset_zero_async(self.scratch.d_moe_dn_y.ptr, (count_i as usize) * n_embd * 4, self.cu.st_main)?;
                            let (mut t_dn, mut p_ds, mut p_g2, mut p_sq8_2, mut p_dy, mut nin_dn, mut nout_dn, mut is_dn1) =
                                (lw.dn_ty as i32, self.moe.d_dn_slots[il].ptr, self.scratch.d_moe_groups.ptr, self.scratch.d_moe_situ_q8.ptr, self.scratch.d_moe_dn_y.ptr, n_ff as i32, n_embd as i32, 1i32);
                            self.kernels.launch(&self.cu, self.kernels.moe_grouped_mmvq, (((n_embd + 3) / 4) as u32, count_i as u32, 1), (128, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut t_dn), cptr(&mut p_ds), cptr(&mut p_g2), cptr(&mut p_sq8_2), cptr(&mut p_dy), cptr(&mut nin_dn), cptr(&mut nout_dn), cptr(&mut is_dn1)])?;
                        } else {
                            let (mut t_gu, mut p_gs, mut p_id2, mut p_x2, mut p_gy, mut xe_1, mut cnt_1, mut nin_gu, mut nout_gu, mut nex_i, mut zm_0) =
                                (lw.gu_ty as i32, self.moe.d_gu_slots[il].ptr, self.scratch.d_moe_ids.ptr, self.scratch.d_x_q8[0].ptr, self.scratch.d_moe_gu_y.ptr, self.spec.n_used as i32, count_i, n_embd as i32, (2 * n_ff) as i32, self.spec.n_expert as i32, 0i32);
                            self.kernels.launch(&self.cu, self.kernels.moe_ids_mmvq, (((2 * n_ff + 3) / 4) as u32, count_i as u32, 1), (128, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut t_gu), cptr(&mut p_gs), cptr(&mut p_id2), cptr(&mut p_x2), cptr(&mut p_gy), cptr(&mut xe_1), cptr(&mut cnt_1), cptr(&mut nin_gu), cptr(&mut nout_gu), cptr(&mut nex_i), cptr(&mut zm_0)])?;
                            let (mut p_gy2, mut p_no, mut p_sq8, mut nff_i, mut cnt_2, mut b_s, mut lb_s) =
                                (self.scratch.d_moe_gu_y.ptr, 0u64, self.scratch.d_moe_situ_q8.ptr, n_ff as i32, count_i, self.spec.situ_beta, self.spec.situ_lb);
                            self.kernels.launch(&self.cu, self.kernels.situ_rows, (1, count_i as u32, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut p_gy2), cptr(&mut p_no), cptr(&mut p_sq8), cptr(&mut nff_i), cptr(&mut cnt_2), cptr(&mut b_s), cptr(&mut lb_s)])?;
                            let (mut t_dn, mut p_ds, mut p_id3, mut p_sq8_2, mut p_dy, mut xe_2, mut cnt_3, mut nin_dn, mut nout_dn, mut nex_2, mut zm_1) =
                                (lw.dn_ty as i32, self.moe.d_dn_slots[il].ptr, self.scratch.d_moe_ids.ptr, self.scratch.d_moe_situ_q8.ptr, self.scratch.d_moe_dn_y.ptr, 1i32, count_i, n_ff as i32, n_embd as i32, self.spec.n_expert as i32, 1i32);
                            self.kernels.launch(&self.cu, self.kernels.moe_ids_mmvq, (((n_embd + 3) / 4) as u32, count_i as u32, 1), (128, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut t_dn), cptr(&mut p_ds), cptr(&mut p_id3), cptr(&mut p_sq8_2), cptr(&mut p_dy), cptr(&mut xe_2), cptr(&mut cnt_3), cptr(&mut nin_dn), cptr(&mut nout_dn), cptr(&mut nex_2), cptr(&mut zm_1)])?;
                        }
                    }
                    if do_prof {
                        let ev = self.prof_events.as_ref().unwrap().evs[v_idx * 6 + 4];
                        self.cu.record_event(ev)?;
                    }
                    let (mut p_dy2, mut p_rw2, mut p_acc, mut ne_a, mut nu_a, mut nr_a, mut p_bl2, mut p_sq2, mut p_hy2) = (
                        if has_gpu_exps { self.scratch.d_moe_dn_y.ptr } else { 0u64 },
                        self.scratch.d_moe_w.ptr, self.scratch.d_delta.ptr, n_embd as i32, self.spec.n_used as i32, rows as i32,
                        self.moe.bell_pin.dev, self.moe.d_seq.ptr, self.moe.hy_pin.dev,
                    );
                    self.kernels.launch(&self.cu, self.kernels.bell_sum_add, (1, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut p_dy2), cptr(&mut p_rw2), cptr(&mut p_acc), cptr(&mut ne_a), cptr(&mut nu_a), cptr(&mut nr_a), cptr(&mut p_bl2), cptr(&mut p_sq2), cptr(&mut p_hy2)])?;
                    if do_prof {
                        let ev = self.prof_events.as_ref().unwrap().evs[v_idx * 6 + 5];
                        self.cu.record_event(ev)?;
                    }
                }

                // 8) ffn_post_conv -> r_ += conv(ffn_delta)
                {
                    let post_norm = 1.0f32 / ((taps + 1) as f32).sqrt();
                    let (mut px, mut pst, mut psnp, mut pw, mut po, mut pacc, mut pk, mut ch_i, mut tp_i, mut r_i, mut nm_f, mut md_i) =
                        (self.scratch.d_delta.ptr, fs_ptr, fsnp, lw.ffn_post_conv.gpu.ptr, self.scratch.d_cur_buf[0].ptr, self.scratch.d_r.ptr, 0u64, n_embd as i32, taps as i32, rows as i32, post_norm, 0i32);
                    self.kernels.launch(&self.cu, self.kernels.ink_conv_update, (((n_embd + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut px), cptr(&mut pst), cptr(&mut psnp), cptr(&mut pw), cptr(&mut po), cptr(&mut pacc), cptr(&mut pk), cptr(&mut ch_i), cptr(&mut tp_i), cptr(&mut r_i), cptr(&mut nm_f), cptr(&mut md_i)])?;
                }
                if let Some(ref tt) = self.scratch.d_taps_tmp {
                    // PolyStrata copies these three taps at the START of the visit, before layer il runs: head_part
                    // does `if (visit == ds_visit_[k]) copy_rows(r_, ds_tap_ + ...)`, so a tap is the residual
                    // ENTERING visits 5/23/41, which inkling2.hpp states as kDsTaps: "three layer runs' inputs, the
                    // final state".  This copy sits at the END of the visit, after that layer's attention and FFN
                    // have added their deltas to d_r, so the same residual is the one from before the layer:
                    // v_idx - 1.  The fourth tap is the post-output_norm state after the last layer in both engines
                    // and does not move.
                    let tap_slot = if v_idx == 4 { Some(0usize) } else if v_idx == 22 { Some(1usize) } else if v_idx == 40 { Some(2usize) } else { None };
                    if let Some(ts) = tap_slot {
                        self.cu.dtod_async(tt[ts].ptr, self.scratch.d_r.ptr, rows * n_embd * 4, self.cu.st_main)?;
                    }
                }
            }

            let nv = self.visits.len();
            if do_prof {
                let ev = self.prof_events.as_ref().unwrap().evs[nv * 6];
                self.cu.record_event(ev)?;
            }
            let has_taps = self.scratch.d_taps_all.is_some();
            if want_logits || has_taps {
                let out_states = [
                    self.scratch.d_bl[0].ptr,
                    self.scratch.d_bl[1].ptr,
                    self.scratch.d_bl[2].ptr,
                    self.scratch.d_bl[3].ptr,
                    self.scratch.d_r.ptr,
                ];
                self.launch_mix(
                    &out_states,
                    self.output_res_query.gpu.ptr,
                    &[self.scratch.d_mix_out[0].ptr],
                    self.output_norm.gpu.ptr,
                    self.scratch.d_x_norm[0].ptr,
                    if want_logits { self.scratch.d_x_q8[0].ptr } else { 0 },
                    rows,
                )?;
                if let (Some(ref tt), Some(ref ta)) = (&self.scratch.d_taps_tmp, &self.scratch.d_taps_all) {
                    let (mut r0, mut r1, mut r2, mut r3, mut pout, mut hh_i, mut rr_i) =
                        (tt[0].ptr, tt[1].ptr, tt[2].ptr, self.scratch.d_x_norm[0].ptr, ta.ptr, n_embd as i32, rows as i32);
                    self.kernels.launch(
                        &self.cu,
                        self.kernels.df2_tap_rows,
                        (((n_embd + 255) / 256) as u32, rows as u32, 1),
                        (256, 1, 1),
                        0,
                        self.cu.st_main,
                        &mut [cptr(&mut r0), cptr(&mut r1), cptr(&mut r2), cptr(&mut r3), cptr(&mut pout), cptr(&mut hh_i), cptr(&mut rr_i)],
                    )?;
                }
                if want_logits {
                    let (logit_rows, q8_src) = if rows > 8 {
                        (1usize, self.scratch.d_x_q8[0].ptr + ((rows - 1) * (n_embd / 32) * 36) as u64)
                    } else {
                        (rows, self.scratch.d_x_q8[0].ptr)
                    };
                    self.launch_mmvq(&self.output_w, q8_src, self.scratch.d_logits.ptr, logit_rows)?;
                    let total = logit_rows * self.spec.n_vocab;
                    let (mut plg, mut nk_i, mut na_i, mut r_i, mut cap_f) =
                        (self.scratch.d_logits.ptr, self.spec.n_unpadded as i32, self.spec.n_vocab as i32, logit_rows as i32, self.spec.softcap);
                    self.kernels.launch(
                        &self.cu,
                        self.kernels.ink_softcap,
                        (((total + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        self.cu.st_main,
                        &mut [cptr(&mut plg), cptr(&mut nk_i), cptr(&mut na_i), cptr(&mut r_i), cptr(&mut cap_f)],
                    )?;
                    let (mut px, mut po, mut n_i, mut st_i, mut r_a) =
                        (self.scratch.d_logits.ptr, self.scratch.d_argmax.ptr, self.spec.n_unpadded as i32, self.spec.n_vocab as i32, logit_rows as i32);
                    self.kernels.launch(
                        &self.cu,
                        self.kernels.argmax_f32,
                        (logit_rows as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        self.cu.st_main,
                        &mut [cptr(&mut px), cptr(&mut po), cptr(&mut n_i), cptr(&mut st_i), cptr(&mut r_a)],
                    )?;
                }
            }

            if do_prof {
                let ev = self.prof_events.as_ref().unwrap().evs[nv * 6 + 1];
                self.cu.record_event(ev)?;
            }
            self.cu.sync()?;
            self.pos += rows;
            self.last_row_idx = if rows > 8 { 0 } else { rows - 1 };
            self.last_eval_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if do_prof {
                let evs = &self.prof_events.as_ref().unwrap().evs;
                self.prof.eval_calls += 1;
                self.prof.eval_wall_ms += self.last_eval_ms;
                for v_idx in 0..nv {
                    let b = v_idx * 6;
                    self.prof.attn_proj_ms += self.cu.elapsed_ms(evs[b], evs[b + 1]) as f64
                        + self.cu.elapsed_ms(evs[b + 2], evs[b + 3]) as f64;
                    self.prof.attn_kern_ms += self.cu.elapsed_ms(evs[b + 1], evs[b + 2]) as f64;
                    self.prof.moe_gpu_ms += self.cu.elapsed_ms(evs[b + 3], evs[b + 4]) as f64;
                    self.prof.bell_wait_ms += self.cu.elapsed_ms(evs[b + 4], evs[b + 5]) as f64;
                    let next_e = if v_idx + 1 < nv { evs[(v_idx + 1) * 6] } else { evs[nv * 6] };
                    self.prof.post_conv_ms += self.cu.elapsed_ms(evs[b + 5], next_e) as f64;
                }
                self.prof.logits_ms += self.cu.elapsed_ms(evs[nv * 6], evs[nv * 6 + 1]) as f64;
            }
            Ok(())
        }

        pub fn last_argmax(&self) -> Result<i32, String> {
            let ids = self.argmax_rows(self.last_row_idx + 1)?;
            Ok(ids[self.last_row_idx])
        }

        pub fn argmax_rows(&self, rows: usize) -> Result<Vec<i32>, String> {
            let mut out = vec![0i32; rows];
            self.cu.dtoh(
                unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, rows * 4) },
                self.scratch.d_argmax.ptr,
            )?;
            Ok(out)
        }

        pub fn download_last_logits(&self, row_idx: usize) -> Result<Vec<f32>, String> {
            let n = self.spec.n_unpadded;
            let mut out = vec![0.0f32; n];
            let ptr = self.scratch.d_logits.ptr + (row_idx * self.spec.n_vocab * 4) as u64;
            self.cu.dtoh(unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) }, ptr)?;
            Ok(out)
        }

        // The verify batch's target candidates: for rows 0..rows (rows <= max_rows, the rows eval_rows put logits on),
        // each row's top `k` logits over the unpadded vocabulary, logit descending / token ascending on ties, out of ONE
        // copy of the whole batch. The padded tail is -inf (ink_softcap), so a -inf or negative-id slot is dropped.
        pub fn target_topk_rows(&self, rows: usize) -> Result<Vec<Vec<(f32, i32)>>, String> {
            let tk = match self.scratch.target_topk.as_ref() {
                Some(t) => t,
                None => return Err("target top-k: no scratch (no draft model loaded)".to_string()),
            };
            if rows < 1 || rows > tk.max_rows {
                return Err(format!("target top-k: {} rows, scratch holds {}", rows, tk.max_rows));
            }
            let part_off = (tk.max_rows * tk.n_blocks * tk.k * 4) as u64;
            let out_off = (tk.max_rows * tk.k * 4) as u64;
            {
                let (mut plg, mut pcv, mut pci, mut nk_i, mut st_i, mut tk_i, mut nb_i) = (
                    self.scratch.d_logits.ptr,
                    tk.d_part.ptr,
                    tk.d_part.ptr + part_off,
                    self.spec.n_unpadded as i32,
                    self.spec.n_vocab as i32,
                    tk.k as i32,
                    tk.n_blocks as i32,
                );
                self.kernels.launch(
                    &self.cu,
                    self.kernels.df2_topk_part,
                    (tk.n_blocks as u32, rows as u32, 1),
                    (256, 1, 1),
                    0,
                    self.cu.st_main,
                    &mut [cptr(&mut plg), cptr(&mut pcv), cptr(&mut pci), cptr(&mut nk_i), cptr(&mut st_i), cptr(&mut tk_i), cptr(&mut nb_i)],
                )?;
                let (mut pcv2, mut pci2, mut pv, mut pi, mut nb2, mut tk2) = (
                    tk.d_part.ptr,
                    tk.d_part.ptr + part_off,
                    tk.d_out.ptr,
                    tk.d_out.ptr + out_off,
                    tk.n_blocks as i32,
                    tk.k as i32,
                );
                self.kernels.launch(
                    &self.cu,
                    self.kernels.df2_topk_merge,
                    (rows as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    self.cu.st_main,
                    &mut [cptr(&mut pcv2), cptr(&mut pci2), cptr(&mut pv), cptr(&mut pi), cptr(&mut nb2), cptr(&mut tk2)],
                )?;
            }
            {
                let host = unsafe { std::slice::from_raw_parts_mut(tk.h_out.host as *mut u8, tk.h_out.bytes) };
                self.cu.dtoh_async(host, tk.d_out.ptr, self.cu.st_main)?;
            }
            self.cu.sync()?;
            let hv = unsafe { std::slice::from_raw_parts(tk.h_out.host as *const f32, tk.max_rows * tk.k) };
            let hi = unsafe { std::slice::from_raw_parts((tk.h_out.host as *const u8).add(out_off as usize) as *const i32, tk.max_rows * tk.k) };
            let mut out = Vec::with_capacity(rows);
            for r in 0..rows {
                let mut row: Vec<(f32, i32)> = Vec::with_capacity(tk.k);
                for j in 0..tk.k {
                    let v = hv[r * tk.k + j];
                    let id = hi[r * tk.k + j];
                    if id >= 0 && v.is_finite() {
                        row.push((v, id));
                    }
                }
                out.push(row);
            }
            Ok(out)
        }

        // Issue #24: the KV ring is max_context deep and everything below (prefix reuse, the drafter's
        // context feed, the MoE stager) assumes the prompt fits in it. Without this check the first
        // launch past the ring raises CUDA error 700 (illegal address) out of cuLaunchKernel instead of
        // naming the lengths. Two tokens are held back: generate_tokens' loop needs pos + 1 < max_context
        // and the verify window one row of headroom.
        pub fn check_prompt_fits(&self, n_tokens: usize) -> Result<(), String> {
            let max_context = self.opts.max_context;
            if n_tokens + 2 < max_context {
                return Ok(());
            }
            Err(format!(
                "prompt {} tokens exceeds max-context {} (room for {} new tokens)",
                n_tokens,
                max_context,
                max_context.saturating_sub(n_tokens + 2)
            ))
        }

        pub fn prefill_prompt(&mut self, all_tokens: &[i32]) -> Result<usize, String> {
            if all_tokens.is_empty() {
                return Err("Empty token prompt".to_string());
            }
            // before resume_prefix: a reused KV prefix still ends up in eval_rows for the new tail
            self.check_prompt_fits(all_tokens.len())?;
            let reused = self.resume_prefix(all_tokens)?;
            let total = all_tokens.len();
            if reused == total {
                return Ok(reused);
            }
            let t_pf_all = Instant::now();
            if self.opts.profile {
                self.prof = ProfileStats::default();
            }
            let mut idx = reused;
            let mut next_ckpt = if self.sessions.ckpt_every > 0 {
                ((reused / self.sessions.ckpt_every) + 1) * self.sessions.ckpt_every
            } else {
                usize::MAX
            };
            while idx < total {
                let rem = total - idx;
                let step = rem.min(self.scratch.max_rows);
                let is_last = idx + step == total;
                self.eval_rows(&all_tokens[idx..idx + step], is_last, false)?;
                if self.opts.profile {
                    self.prof.pf_tokens += step;
                    self.prof.pf_chunks += 1;
                }
                if let (Some(ref mut df2), Some(ref ta)) = (&mut self.df2, &self.scratch.d_taps_all) {
                    let tf = Instant::now();
                    df2.feed_context_dev(&self.cu, &self.kernels, ta.ptr, step, idx)?;
                    if self.opts.profile { self.prof.pf_df2_feed_ms += tf.elapsed().as_secs_f64() * 1000.0; }
                }
                self.sessions.active_tokens.extend_from_slice(&all_tokens[idx..idx + step]);
                idx += step;
                // Mid-prefill hot-expert warming: promote pack-counted hot misses between chunks so the
                // later chunks hit resident slots instead of re-staging the same expert over PCIe.
                // A promotion costs one expert copy and removes one copy in every later chunk that picks
                // the expert, so the budget is front-loaded (payoff ~ chunks left, not chunks done) and
                // the acceptance margin follows chunks_done/chunks_remaining, which stops the shrinking
                // tail of the prompt from paying for re-ranks it cannot amortise. Prefill-only:
                // warm_margin is set for this one call and put back to 0, so decode keeps its own rule.
                if self.opts.expert_swaps && !self.opts.freeze_experts && !is_last {
                    let tw = Instant::now();
                    let chunk_rows = self.scratch.max_rows.max(1);
                    let done_ck = (idx - reused + chunk_rows - 1) / chunk_rows;
                    let rem_ck = ((total - idx + chunk_rows - 1) / chunk_rows).max(1);
                    let slots = self.moe.assigned_slots.max(1);
                    let warm_burst = if step >= 128 {
                        match done_ck {
                            0 | 1 => slots * 3 / 8,
                            2 => slots / 3,
                            3 => slots / 4,
                            _ => (slots / 8).clamp(96, 160),
                        }
                    } else {
                        64
                    };
                    self.moe.warm_margin = ((done_ck + rem_ck - 1) / rem_ck).max(1) as i64;
                    let _ = self.moe.maybe_swap_hot(&self.cu, &self.spec, &self.layers, warm_burst);
                    self.moe.warm_margin = 0;
                    if self.opts.profile { self.prof.pf_swap_ms += tw.elapsed().as_secs_f64() * 1000.0; }
                }
                if !is_last && self.pos >= next_ckpt {
                    let ck = self.capture_checkpoint(self.pos)?;
                    self.sessions.push_ckpt(ck);
                    while next_ckpt <= self.pos {
                        next_ckpt += self.sessions.ckpt_every;
                    }
                }
            }
            // Phase probe report (issue #30): one sync, then the table, before any decode has
            // re-recorded an event and before the end-of-prompt checkpoint. Base = the chunk's first
            // enqueue; b0..b7 are the visit boundaries in st_main order (docs/handoffs/issue30-phases.md).
            if !self.scratch.ph_evs.is_empty() && std::env::var_os("STRATA8GB_PHASES").is_some() {
                self.cu.sync()?;
                let nv = self.visits.len().min(64);
                let ms = |i: usize| -> f64 {
                    match self.scratch.ph_evs.get(i) {
                        Some(&e) => self.cu.elapsed_ms(self.scratch.ph_evs[0] as *mut c_void, e as *mut c_void) as f64,
                        None => 0.0,
                    }
                };
                let z = |x: f64| -> f64 { if x.abs() < 0.005 { 0.0 } else { x } };
                eprintln!("    phases STRATA8GB_PHASES=1, ms on st_main per visit, GPU order; boundaries b0..b7 of the visit loop:");
                eprintln!("    visit | {:>5} | {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} | {:>6} | {:>6}",
                    "pre", "in0", "qkvp", "kvwr", "attn", "post", "rout", "pack", "dense", "whole");
                let mut tot = [0.0f64; 10];
                for v in 0..nv {
                    let b = |k: usize| ms(1 + 8 * v + k);
                    let (b0, b1, b2, b3, b4, b5, b6, b7) = (b(0), b(1), b(2), b(3), b(4), b(5), b(6), b(7));
                    // pre = from the previous visit's pack (v0: from the chunk's base) to this visit start:
                    // memset+pack gather, the host pack wait, the whole MoE compute, ffn conv, taps.
                    let prev_pack = if v == 0 { ms(0) } else { ms(1 + 8 * (v - 1) + 7) };
                    let pre = b0 - prev_pack;
                    let st = [b1 - b0, b2 - b1, b3 - b2, b4 - b3, b5 - b4, b6 - b5, b7 - b6];
                    let dense = b7 - b0;                       // b0 -> pack DtoH = the dense section
                    let whole = pre + dense;                   // whole visit = dense + its tail
                    eprintln!("      {:3} | {:5.2} | {:6.2} {:6.2} {:6.2} {:6.2} {:6.2} {:6.2} {:6.2} | {:6.2} | {:6.2}",
                        v, z(pre), z(st[0]), z(st[1]), z(st[2]), z(st[3]), z(st[4]), z(st[5]), z(st[6]), z(dense), z(whole));
                    tot[0] += pre;
                    for i in 0..7 { tot[1 + i] += st[i]; }
                    tot[8] += dense;
                    tot[9] += whole;
                }
                eprintln!("    TOTAL over {} visits: pre {:.2}  in0 {:.2}  kvproj {:.2}  kvwrt {:.2}  attn {:.2}  post {:.2}  route {:.2}  pack {:.2} | dense {:.2} | whole {:.2}",
                    nv, z(tot[0]), z(tot[1]), z(tot[2]), z(tot[3]), z(tot[4]), z(tot[5]), z(tot[6]), z(tot[7]), z(tot[8]), z(tot[9]));
                let nd = if nv > 0 { nv as f64 } else { 1.0 };
                eprintln!("    MEAN per visit: pre {:.2}  in0 {:.2}  kvproj {:.2}  kvwrt {:.2}  attn {:.2}  post {:.2}  route {:.2}  pack {:.2} | dense {:.2} | whole {:.2}",
                    z(tot[0] / nd), z(tot[1] / nd), z(tot[2] / nd), z(tot[3] / nd), z(tot[4] / nd), z(tot[5] / nd), z(tot[6] / nd),
                    z(tot[7] / nd), z(tot[8] / nd), z(tot[9] / nd));
            }
            let end_ck = self.capture_prompt_checkpoint(self.pos)?;
            self.sessions.push_ckpt(end_ck);
            if self.opts.expert_swaps && !self.opts.freeze_experts {
                let ts = Instant::now();
                let burst = ((total - reused) / 2).clamp(64, 900);
                let _ = self.moe.maybe_swap_hot(&self.cu, &self.spec, &self.layers, burst);
                if self.opts.profile { self.prof.pf_swap_ms += ts.elapsed().as_secs_f64() * 1000.0; }
            }
            if self.opts.profile {
                self.prof.pf_wall_ms = t_pf_all.elapsed().as_secs_f64() * 1000.0;
            }
            Ok(reused)
        }

        pub fn trim_kv(&mut self, keep_pos: usize, clear_parked: bool) -> Result<usize, String> {
            self.cu.bind()?;
            if clear_parked {
                self.sessions.parked.clear();
            }
            if keep_pos == 0 {
                self.reset()?;
                self.sessions.active_tokens.clear();
                self.sessions.active_ckpts.clear();
                return Ok(0);
            }
            if keep_pos >= self.pos {
                return Ok(self.pos);
            }
            if let Some(best) = self.sessions.active_ckpts.iter().rfind(|c| c.pos <= keep_pos).cloned() {
                let target_toks = self.sessions.active_tokens[..keep_pos].to_vec();
                self.restore_checkpoint(&best)?;
                self.sessions.active_tokens.truncate(best.pos);
                self.sessions.active_ckpts.retain(|c| c.pos <= best.pos);
                let mut idx = best.pos;
                while idx < keep_pos {
                    let step = (keep_pos - idx).min(8);
                    self.eval_rows(&target_toks[idx..idx + step], false, false)?;
                    if let (Some(ref mut df2), Some(ref ta)) = (&mut self.df2, &self.scratch.d_taps_all) {
                        df2.feed_context_dev(&self.cu, &self.kernels, ta.ptr, step, idx)?;
                    }
                    self.sessions.active_tokens.extend_from_slice(&target_toks[idx..idx + step]);
                    idx += step;
                }
                return Ok(self.pos);
            }
            // No checkpoint <= keep_pos: replay saved prefix cleanly
            let toks = self.sessions.active_tokens[..keep_pos].to_vec();
            self.reset()?;
            self.sessions.active_tokens.clear();
            self.sessions.active_ckpts.clear();
            let mut idx = 0;
            while idx < toks.len() {
                let step = (toks.len() - idx).min(8);
                self.eval_rows(&toks[idx..idx + step], false, false)?;
                if let (Some(ref mut df2), Some(ref ta)) = (&mut self.df2, &self.scratch.d_taps_all) {
                    df2.feed_context_dev(&self.cu, &self.kernels, ta.ptr, step, idx)?;
                }
                self.sessions.active_tokens.extend_from_slice(&toks[idx..idx + step]);
                idx += step;
            }
            Ok(self.pos)
        }

        fn verify_sample_row(
            &self,
            row_idx: usize,
            argmax_cache: Option<&[i32]>,
            draft_tok: Option<i32>,
            q: Option<&SamplerDist>,
            cand: Option<&[(f32, i32)]>,
            temp: f32,
            top_k: usize,
            top_p: f32,
            rng: &mut u64,
        ) -> Result<(bool, i32), String> {
            if temp <= 0.0 || top_k == 1 {
                let t = if let Some(ac) = argmax_cache {
                    ac[row_idx]
                } else {
                    self.argmax_rows(row_idx + 1)?[row_idx]
                };
                return Ok((draft_tok == Some(t), t));
            }
            if let Some(cd) = cand {
                if cd.is_empty() {
                    return Err(format!("verify row {}: no target candidates", row_idx));
                }
                // Speculative sampling over the row's GPU top-k candidates, as the reference does it over its
                // top_tokens (split/src/session.cpp:502-521, batch.cpp:186-217): draft row's token stands with
                // probability min(1, p(dr)/q(dr)); else this row's token is drawn from max(0, p - q) normalized and the
                // window ends here. All rows standing: the caller asks again with draft_tok = None for the bonus token,
                // which is a plain draw from p (one rng step, as before).
                let p = make_sampler_dist(cd, temp, top_k, top_p);
                if let Some(dt) = draft_tok {
                    // a draft without q (the selector's argmax, or a position whose candidates were all -inf) is a
                    // point mass on itself: q(dr) = 1, the reference's `fixed`, and the accept test is u < p(dr)
                    let qp = match q {
                        Some(qd) => qd.prob(dt),
                        None => 1.0,
                    };
                    let pp = p.prob(dt);
                    let u = next_spec_u01(rng);
                    if u * qp < pp {
                        return Ok((true, dt));
                    }
                    // the reference's residual: max(0, p - q) over p's candidate ids, renormalized; q on an id p does
                    // not carry is mass where max(0, p - q) = 0. p <= q everywhere means p == q, where a draft is
                    // rejected by rounding alone, so the draw is from p itself
                    let mut rest = 0.0f64;
                    let mut resid = SamplerDist { ids: p.ids.clone(), p: Vec::with_capacity(p.p.len()) };
                    for i in 0..p.ids.len() {
                        let qi = match q {
                            Some(qd) => qd.prob(p.ids[i]),
                            None => {
                                if p.ids[i] == dt {
                                    1.0
                                } else {
                                    0.0
                                }
                            }
                        };
                        let r = (p.p[i] - qi).max(0.0);
                        rest += r;
                        resid.p.push(r);
                    }
                    if rest > 1e-12 {
                        for v in resid.p.iter_mut() {
                            *v /= rest;
                        }
                    } else {
                        resid = p;
                    }
                    let u = next_spec_u01(rng);
                    return Ok((false, resid.draw(u)));
                }
                let u = next_spec_u01(rng);
                return Ok((false, p.draw(u)));
            }
            let logits = self.download_last_logits(row_idx)?;
            let mut pairs: Vec<(f32, i32)> = if top_k > 0 && top_k < logits.len() {
                let mut v: Vec<(f32, i32)> = logits.iter().enumerate().map(|(i, &l)| (l / temp, i as i32)).collect();
                v.select_nth_unstable_by(top_k - 1, |a, b| b.0.total_cmp(&a.0));
                v[..top_k].to_vec()
            } else {
                logits.iter().enumerate().map(|(i, &l)| (l / temp, i as i32)).collect()
            };
            pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
            let m = pairs[0].0;
            let mut exps: Vec<f32> = pairs.iter().map(|&(v, _)| (v - m).exp()).collect();
            let mut sum: f32 = exps.iter().sum();
            if top_p > 0.0 && top_p < 1.0 {
                let mut cum = 0.0f32;
                let mut keep = 0usize;
                for &e in &exps {
                    cum += e / sum;
                    keep += 1;
                    if cum >= top_p {
                        break;
                    }
                }
                pairs.truncate(keep);
                exps.truncate(keep);
                sum = exps.iter().sum();
            }
            if let Some(dt) = draft_tok {
                let p_dt = pairs
                    .iter()
                    .enumerate()
                    .find(|&(_, &(_, id))| id == dt)
                    .map(|(k, _)| (exps[k] / sum) as f64)
                    .unwrap_or(0.0);
                *rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((*rng >> 11) as f64) / ((1u64 << 53) as f64);
                if u <= p_dt {
                    return Ok((true, dt));
                }
                // Residual sampling with q(dt)=1
                for (k, &(_, id)) in pairs.iter().enumerate() {
                    if id == dt {
                        sum -= exps[k];
                        exps[k] = 0.0;
                    }
                }
                if sum <= 0.0 {
                    return Ok((false, pairs[0].1));
                }
            }
            *rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((*rng >> 11) as f64) / ((1u64 << 53) as f64);
            let mut acc = 0.0f64;
            for (k, &e) in exps.iter().enumerate() {
                acc += (e / sum) as f64;
                if u <= acc {
                    return Ok((false, pairs[k].1));
                }
            }
            Ok((false, pairs[0].1))
        }

        pub fn sample_row(&self, row_idx: usize, temp: f32, top_k: usize, top_p: f32, rng: &mut u64) -> Result<i32, String> {
            Ok(self.verify_sample_row(row_idx, None, None, None, None, temp, top_k, top_p, rng)?.1)
        }

        pub fn generate_tokens<F: FnMut(i32) -> bool>(
            &mut self,
            prompt_ids: &[i32],
            max_new: usize,
            temp: f32,
            top_k: usize,
            top_p: f32,
            mut rng: u64,
            stop_tokens: &[i32],
            mut on_token: F,
        ) -> Result<(Vec<i32>, usize, f64, f64, usize, usize), String> {
            self.check_prompt_fits(prompt_ids.len())?;
            self.cu.bind()?;
            let t_pf = Instant::now();
            let reused = self.prefill_prompt(prompt_ids)?;
            let prefill_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
            if max_new == 0 {
                return Ok((Vec::new(), reused, prefill_ms, 0.0, 0, 0));
            }
            let eos_id = self.spec.eos_id;
            let is_stop = |t: i32| -> bool {
                t == eos_id || t == 200006 || stop_tokens.contains(&t)
            };

            let mut out = Vec::new();
            let t_dec = Instant::now();
            if self.opts.profile {
                let pf_keep = (
                    self.prof.pf_tokens, self.prof.pf_chunks, self.prof.pf_wall_ms,
                    self.prof.pf_route_pack_ms, self.prof.pf_res_moe_ms, self.prof.pf_miss_copy_ms,
                    self.prof.pf_miss_dma_cmp_ms, self.prof.pf_df2_feed_ms, self.prof.pf_swap_ms,
                );
                self.prof = ProfileStats::default();
                (
                    self.prof.pf_tokens, self.prof.pf_chunks, self.prof.pf_wall_ms,
                    self.prof.pf_route_pack_ms, self.prof.pf_res_moe_ms, self.prof.pf_miss_copy_ms,
                    self.prof.pf_miss_dma_cmp_ms, self.prof.pf_df2_feed_ms, self.prof.pf_swap_ms,
                ) = pf_keep;
                self.prof_active = true;
                self.moe.prof.reset(true);
            }
            let ts0 = Instant::now();
            let mut cur = self.sample_row(self.last_row_idx, temp, top_k, top_p, &mut rng)?;
            if self.prof_active { self.prof.sample_ms += ts0.elapsed().as_secs_f64() * 1000.0; }
            out.push(cur);
            if !on_token(cur) || is_stop(cur) || out.len() >= max_new {
                let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
                if self.prof_active {
                    self.prof.decode_tokens = out.len();
                    self.prof.decode_wall_ms = dec_ms;
                    self.prof_active = false;
                    self.moe.prof.active.store(false, AtomicOrd::Release);
                }
                return Ok((out, reused, prefill_ms, dec_ms, 0, 0));
            }

            let mut spec_ctrl = SpecController::new(self.opts.max_draft, self.opts.draft_conf);
            let mut spec_drafted = 0usize;
            let mut spec_accepted = 0usize;
            let mut step_idx = 0usize;

            while out.len() < max_new && self.pos + 1 < self.opts.max_context {
                if self.df2.is_some() && spec_ctrl.width > 0 && self.pos + 8 < self.opts.max_context {
                    let td0 = Instant::now();
                    // temp > 0 (and not the top_k == 1 greedy equivalence): the drafts are DRAWN from the drafter's own
                    // distribution q instead of taken as its argmax, as the reference's samp_drafts does
                    // (split/src/batch.cpp:105-119: q = make_dist(last_draft_cands), d = draw(q)), and q is kept per
                    // position for the verify's min(1, p/q) test. Greedy keeps the selector's token, its probability and
                    // its exact byte-for-byte path.
                    let sub_greedy = temp <= 0.0 || top_k == 1;
                    let (mut draft_toks, mut draft_probs, draft_cands) = {
                        let df2 = self.df2.as_mut().unwrap();
                        df2.draft_block(
                            &self.cu,
                            &self.kernels,
                            &self.tok_embd,
                            &self.tok_embd_norm,
                            &self.output_w,
                            self.scratch.d_logits.ptr,
                            self.pos,
                            cur,
                            !sub_greedy,
                        )?
                    };
                    let mut qs: Vec<SamplerDist> = Vec::new();
                    if !sub_greedy {
                        for (i, c) in draft_cands.iter().enumerate() {
                            if c.is_empty() {
                                break;
                            }
                            // A/B (handoff next step): the target's p is soft-capped (cap 30) while the
                            // drafter's raw logits are not, so q is sharper than p at the same temperature.
                            let q = if std::env::var("STRATA8GB_DCAP").is_ok() {
                                let cap = self.spec.softcap;
                                let cc: Vec<(f32, i32)> = c.iter().map(|&(l, id)| (cap * (l / cap).tanh(), id)).collect();
                                make_sampler_dist(&cc, temp, top_k, top_p)
                            } else {
                                make_sampler_dist(c, temp, top_k, top_p)
                            };
                            let u = next_spec_u01(&mut rng);
                            let d = q.draw(u);
                            draft_toks[i] = d;
                            // the confidence filter now reads the drawn token's own q mass (the pre-verify guess at
                            // min(1, p/q)); a position past this break keeps the selector's token and probability, which
                            // is the reference's `fixed` draft: a point mass on the argmax
                            draft_probs[i] = q.prob(d) as f32;
                            qs.push(q);
                        }
                    }
                    if self.prof_active { self.prof.draft_ms += td0.elapsed().as_secs_f64() * 1000.0; }
                    let w = spec_ctrl.filter_drafts(&draft_toks, &draft_probs, self.spec.n_unpadded).min(max_new - out.len());
                    // ... and, on the sampled path only, verify just the depth this run's rows and its
                    // per-position acceptance say pays (poly/main.cpp:648 use.t; guesses.hpp:99-101).  Every
                    // emitted token is still an exact draw from the target's p: a window that stops early only
                    // ends the round sooner.  Greedy keeps the whole width - its token stream is the same argmax
                    // chain either way, but a shorter round count would move the expert-residency trajectory
                    // (`maybe_swap_hot` is keyed on step_idx) and residency is a numerics path: issue #23's PR 27
                    // was bounced by the text gate for exactly that.  So temp 0 stays bit-identical to master.
                    let w = if sub_greedy { w } else { spec_ctrl.depth_for(w) };
                    if w > 0 {
                        let mut verify_ids = Vec::with_capacity(1 + w);
                        verify_ids.push(cur);
                        verify_ids.extend_from_slice(&draft_toks[..w]);
                        let start_pos = self.pos;
                        self.eval_rows(&verify_ids, true, true)?;
                        let ts1 = Instant::now();
                        let argmax_c = if sub_greedy {
                            Some(self.argmax_rows(1 + w)?)
                        } else {
                            None
                        };
                        // the window's target candidates, one copy for every row of the verify and the bonus row
                        let cands = if sub_greedy { Vec::new() } else { self.target_topk_rows(1 + w)? };
                        let mut m = 0usize;
                        let mut next_anchor = None;
                        let mut hit_stop = false;
                        for i in 0..w {
                            let (ok, tok) = self.verify_sample_row(
                                i,
                                argmax_c.as_deref(),
                                Some(draft_toks[i]),
                                qs.get(i),
                                if cands.is_empty() { None } else { Some(cands[i].as_slice()) },
                                temp,
                                top_k,
                                top_p,
                                &mut rng,
                            )?;
                            if ok {
                                m += 1;
                                out.push(tok);
                                let cont = on_token(tok);
                                if !cont || is_stop(tok) || out.len() >= max_new {
                                    hit_stop = true;
                                    break;
                                }
                            } else {
                                next_anchor = Some(tok);
                                break;
                            }
                        }
                        if !hit_stop && m == w && out.len() < max_new {
                            let (_, bonus) = self.verify_sample_row(
                                w,
                                argmax_c.as_deref(),
                                None,
                                None,
                                if cands.is_empty() { None } else { Some(cands[w].as_slice()) },
                                temp,
                                top_k,
                                top_p,
                                &mut rng,
                            )?;
                            next_anchor = Some(bonus);
                        }
                        if self.prof_active { self.prof.sample_ms += ts1.elapsed().as_secs_f64() * 1000.0; }
                        let accepted_rows = 1 + m;
                        if accepted_rows < verify_ids.len() {
                            let trw = Instant::now();
                            self.rewind_speculative(accepted_rows, start_pos + accepted_rows)?;
                            if self.prof_active { self.prof.rewind_ms += trw.elapsed().as_secs_f64() * 1000.0; }
                        }
                        if let (Some(ref mut df2), Some(ref ta)) = (&mut self.df2, &self.scratch.d_taps_all) {
                            let tfd = Instant::now();
                            df2.feed_context_dev(&self.cu, &self.kernels, ta.ptr, accepted_rows, start_pos)?;
                            df2.total_drafts += w;
                            df2.total_accepted += m;
                            if self.prof_active { self.prof.df2_feed_ms += tfd.elapsed().as_secs_f64() * 1000.0; }
                        }
                        self.sessions.active_tokens.extend_from_slice(&verify_ids[..accepted_rows]);
                        spec_ctrl.observe(w, m);
                        // the round's own time, draft included (td0), the quantity guesses.hpp:114-117 prices as ms_[t]:
                        // a shallow window pays a whole draft a round more often, and a verify-only price would hide it
                        spec_ctrl.saw_round(w, m, 1 + w, td0.elapsed().as_secs_f64() * 1000.0);
                        spec_drafted += w;
                        spec_accepted += m;

                        if self.opts.expert_swaps && !self.opts.freeze_experts && ((self.moe.total_swaps < 1600 && (step_idx & 1) == 1) || (step_idx & 7) == 7) {
                            let tsw = Instant::now();
                            let _ = self.moe.maybe_swap_hot(&self.cu, &self.spec, &self.layers, 24);
                            if (step_idx & 7) == 7 {
                                let mut ne_i = self.spec.n_expert as i32;
                                for il in 0..self.spec.n_layer {
                                    let mut pu = self.moe.d_uses[il].ptr;
                                    let _ = self.kernels.launch(&self.cu, self.kernels.decay_uses, (1, 1, 1), (128, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut pu), cptr(&mut ne_i)]);
                                }
                            }
                            if self.prof_active { self.prof.swap_ms += tsw.elapsed().as_secs_f64() * 1000.0; }
                        }
                        step_idx += 1;
                        if hit_stop || out.len() >= max_new {
                            break;
                        }
                        if let Some(na) = next_anchor {
                            out.push(na);
                            let cont = on_token(na);
                            if !cont || is_stop(na) || out.len() >= max_new {
                                break;
                            }
                            cur = na;
                            continue;
                        }
                        break;
                    }
                }

                // Standard autoregressive single-token step
                let next_pos = self.pos;
                self.eval_rows(&[cur], true, false)?;
                if let (Some(ref mut df2), Some(ref ta)) = (&mut self.df2, &self.scratch.d_taps_all) {
                    let tfd = Instant::now();
                    df2.feed_context_dev(&self.cu, &self.kernels, ta.ptr, 1, next_pos)?;
                    if self.prof_active { self.prof.df2_feed_ms += tfd.elapsed().as_secs_f64() * 1000.0; }
                }
                self.sessions.active_tokens.push(cur);
                let ts2 = Instant::now();
                cur = self.sample_row(0, temp, top_k, top_p, &mut rng)?;
                if self.prof_active { self.prof.sample_ms += ts2.elapsed().as_secs_f64() * 1000.0; }
                out.push(cur);
                if self.opts.expert_swaps && !self.opts.freeze_experts && ((self.moe.total_swaps < 1600 && (step_idx & 3) == 3) || (step_idx & 15) == 15) {
                    let tsw = Instant::now();
                    let _ = self.moe.maybe_swap_hot(&self.cu, &self.spec, &self.layers, 20);
                    if (step_idx & 31) == 31 {
                        let mut ne_i = self.spec.n_expert as i32;
                        for il in 0..self.spec.n_layer {
                            let mut pu = self.moe.d_uses[il].ptr;
                            let _ = self.kernels.launch(&self.cu, self.kernels.decay_uses, (1, 1, 1), (128, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut pu), cptr(&mut ne_i)]);
                        }
                    }
                    if self.prof_active { self.prof.swap_ms += tsw.elapsed().as_secs_f64() * 1000.0; }
                }
                step_idx += 1;
                if !on_token(cur) || is_stop(cur) || out.len() >= max_new {
                    break;
                }
            }
            let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            if self.prof_active {
                self.prof.decode_tokens = out.len();
                self.prof.decode_wall_ms = dec_ms;
                self.prof_active = false;
                self.moe.prof.active.store(false, AtomicOrd::Release);
            }
            if let Ok(end_ck) = self.capture_checkpoint(self.pos) {
                self.sessions.push_ckpt(end_ck);
            }
            Ok((out, reused, prefill_ms, dec_ms, spec_drafted, spec_accepted))
        }
    }
}

struct DevBuf<'a> {
    cu: &'a cu::CuContextState,
    ptr: cu::CuDevPtr,
    bytes: usize,
}
impl<'a> DevBuf<'a> {
    fn alloc(cu: &'a cu::CuContextState, bytes: usize) -> Result<Self, String> {
        Ok(Self { cu, ptr: cu.alloc(bytes)?, bytes })
    }
    fn zero(cu: &'a cu::CuContextState, bytes: usize) -> Result<Self, String> {
        Ok(Self { cu, ptr: cu.alloc_zero(bytes)?, bytes })
    }
    fn upload_f32(&self, v: &[f32]) -> Result<(), String> {
        let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
        self.cu.htod(self.ptr, b)
    }
    fn upload_bytes(&self, b: &[u8]) -> Result<(), String> {
        self.cu.htod(self.ptr, b)
    }
    fn download_f32(&self, n: usize) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; n];
        let b = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
        self.cu.dtoh(b, self.ptr)?;
        Ok(out)
    }
    fn download_i32(&self, n: usize) -> Result<Vec<i32>, String> {
        let mut out = vec![0i32; n];
        let b = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
        self.cu.dtoh(b, self.ptr)?;
        Ok(out)
    }
}
impl<'a> Drop for DevBuf<'a> {
    fn drop(&mut self) {
        self.cu.free(self.ptr);
    }
}

fn cptr<T>(v: &mut T) -> *mut c_void {
    v as *mut T as *mut c_void
}

fn self_test_cuda(model_path: &Path, df2_path: &Path, zha_path: &Path) -> Result<(), String> {
    println!("=== strata8gb CUDA Self-Test (RTX 3070 Ti sm_86) ===");
    let cu = cu::CuContextState::new(0)?;
    if std::env::var("STRATA8GB_DMA_BENCH").is_ok() {
        let big = 256usize << 20;
        let h = engine::PinnedAlloc::new(&cu, big)?;
        let d = engine::GpuAlloc::zero(&cu, big)?;
        cu.sync()?;
        let t0 = Instant::now();
        for _ in 0..8 { cu.htod_async(d.ptr, &h.as_slice()[..big], cu.st_main)?; }
        cu.sync()?;
        let s = t0.elapsed().as_secs_f64();
        println!("DMA bench: 8 x 256 MiB H2D = {:.2} GB/s", (8.0 * big as f64 / (1u64 << 30) as f64) / s);
        let chunk = 4usize << 20;
        let n = 512usize;
        let t0 = Instant::now();
        for i in 0..n { let o = (i % 64) * chunk; cu.htod_async(d.ptr, &h.as_slice()[o..o + chunk], cu.st_main)?; }
        cu.sync()?;
        let s = t0.elapsed().as_secs_f64();
        println!("DMA bench: {} x 4 MiB H2D = {:.2} GB/s", n, (n as f64 * chunk as f64 / (1u64 << 30) as f64) / s);
        let chunk = 1usize << 20;
        let n = 2048usize;
        let t0 = Instant::now();
        for i in 0..n { let o = (i % 256) * chunk; cu.htod_async(d.ptr, &h.as_slice()[o..o + chunk], cu.st_main)?; }
        cu.sync()?;
        let s = t0.elapsed().as_secs_f64();
        println!("DMA bench: {} x 1 MiB H2D = {:.2} GB/s", n, (n as f64 * chunk as f64 / (1u64 << 30) as f64) / s);
        return Ok(());
    }
    let t_ptx = Instant::now();
    let k = cuda_src::CudaKernels::compile(&cu)?;
    println!("NVRTC compile/PTX load finished in {:.1} ms", t_ptx.elapsed().as_secs_f64() * 1000.0);

    let g = gguf::GgufFile::open(model_path)?;
    let zr = gguf::ZhaRefsFile::load(zha_path, 8, 128)?;
    let df2 = gguf::Df2Pack::open(df2_path)?;

    // ---------------------------------------------------------------------------------
    // 1. Test MMVQ (Q8_0, IQ3_S, Q5_0, IQ4_NL, Q6_K), SiTU, Softcap, Argmax, Embed, cuBLAS
    // ---------------------------------------------------------------------------------
    let ncols: usize = 5;
    let mut x_host = vec![0.0f32; ncols * 2304];
    for r in 0..ncols {
        for i in 0..2304 {
            x_host[r * 2304 + i] = ((i as f32 * 0.17 + r as f32 * 0.7).sin()) * 0.65
                + ((i as f32 * 0.053 - r as f32 * 0.3).cos()) * 0.35;
        }
    }
    let d_x = DevBuf::alloc(&cu, ncols * 2304 * 4)?;
    d_x.upload_f32(&x_host)?;
    let d_q8 = DevBuf::alloc(&cu, ncols * (2304 / 32) * 36)?;
    let (mut d_xp, mut d_qp, mut nin_i, mut rows_i) = (d_x.ptr, d_q8.ptr, 2304i32, ncols as i32);
    k.launch(
        &cu,
        k.quantize_q8_1,
        (ncols as u32, 1, 1),
        (256, 1, 1),
        0,
        cu.st_main,
        &mut [cptr(&mut d_xp), cptr(&mut d_qp), cptr(&mut nin_i), cptr(&mut rows_i)],
    )?;
    cu.sync()?;

    let mut cpu_deq = vec![0.0f32; 2304];
    for (tname, slice_rows, expert_slice) in [
        ("blk.0.attn_q.weight", 3072usize, false),
        ("blk.0.ffn_gate_up_exps.weight", 2304usize, true),
        ("blk.0.ffn_down_exps.weight", 2304usize, true),
        ("blk.6.ffn_down_exps.weight", 2304usize, true),
        ("output.weight", 512usize, false),
    ] {
        let (ti, raw_all) = g.tensor_bytes(tname).ok_or_else(|| format!("Missing {}", tname))?;
        let n_in = ti.dims[0];
        let rb = ti.ty.row_bytes(n_in);
        let raw = &raw_all[..slice_rows * rb];
        let _ = expert_slice;
        let d_w = DevBuf::alloc(&cu, raw.len())?;
        d_w.upload_bytes(raw)?;
        let d_y = DevBuf::alloc(&cu, ncols * slice_rows * 4)?;
        let mut x_use = d_q8.ptr;
        let d_x_sub;
        let d_q8_sub;
        if n_in != 2304 {
            d_x_sub = Some(DevBuf::alloc(&cu, ncols * n_in * 4)?);
            d_q8_sub = Some(DevBuf::alloc(&cu, ncols * (n_in / 32) * 36)?);
            let mut sub_h = Vec::with_capacity(ncols * n_in);
            for r in 0..ncols {
                sub_h.extend_from_slice(&x_host[r * 2304..r * 2304 + n_in]);
            }
            d_x_sub.as_ref().unwrap().upload_f32(&sub_h)?;
            let (mut px, mut pq, mut ni, mut nr) = (d_x_sub.as_ref().unwrap().ptr, d_q8_sub.as_ref().unwrap().ptr, n_in as i32, ncols as i32);
            k.launch(&cu, k.quantize_q8_1, (ncols as u32, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut px), cptr(&mut pq), cptr(&mut ni), cptr(&mut nr)])?;
            x_use = d_q8_sub.as_ref().unwrap().ptr;
        }
        let (mut ty_i, mut wp, mut xp, mut yp, mut ni, mut no, mut nc) =
            (ti.ty as i32, d_w.ptr, x_use, d_y.ptr, n_in as i32, slice_rows as i32, ncols as i32);
        k.launch(
            &cu,
            k.mmvq,
            (((slice_rows + 3) / 4) as u32, 1, 1),
            (128, 1, 1),
            0,
            cu.st_main,
            &mut [cptr(&mut ty_i), cptr(&mut wp), cptr(&mut xp), cptr(&mut yp), cptr(&mut ni), cptr(&mut no), cptr(&mut nc)],
        )?;
        cu.sync()?;
        let y_gpu = d_y.download_f32(ncols * slice_rows)?;
        let mut max_err = 0.0f32;
        for row in 0..slice_rows.min(64) {
            quant::dequant_row(ti.ty, &raw[row * rb..(row + 1) * rb], &mut cpu_deq[..n_in]);
            for col in 0..ncols {
                let mut s = 0.0f32;
                for i in 0..n_in {
                    s += cpu_deq[i] * x_host[col * 2304 + i];
                }
                max_err = max_err.max((s - y_gpu[col * slice_rows + row]).abs());
            }
        }
        println!("CUDA MMVQ {} ({:?}, {}x{}, ncols={}): max_err={:.5}", tname, ti.ty, slice_rows, n_in, ncols, max_err);
        if max_err > 0.12 {
            return Err(format!("MMVQ error too high for {}: {}", tname, max_err));
        }

        // Also test cuBLAS FP16 GEMM (dequant_to_f16 + f32_to_f16) on blk.0.attn_q.weight
        if tname == "blk.0.attn_q.weight" {
            let d_w16 = DevBuf::alloc(&cu, slice_rows * n_in * 2)?;
            let d_x16 = DevBuf::alloc(&cu, ncols * n_in * 2)?;
            let d_ycb = DevBuf::alloc(&cu, ncols * slice_rows * 4)?;
            let (mut w_in, mut w_out, mut ty_c, mut ci, mut co) = (d_w.ptr, d_w16.ptr, ti.ty as i32, n_in as i32, slice_rows as i32);
            k.launch(&cu, k.dequant_to_f16, (slice_rows as u32, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut w_in), cptr(&mut w_out), cptr(&mut ty_c), cptr(&mut ci), cptr(&mut co)])?;
            let (mut fx, mut fy, mut fn_) = (d_x.ptr, d_x16.ptr, (ncols * n_in) as usize);
            k.launch(&cu, k.f32_to_f16, (((ncols * n_in + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut fx), cptr(&mut fy), cptr(&mut fn_)])?;
            cu.gemm_f16_f32(slice_rows as i32, ncols as i32, n_in as i32, d_w16.ptr, d_x16.ptr, d_ycb.ptr)?;
            cu.sync()?;
            let y_cb = d_ycb.download_f32(ncols * slice_rows)?;
            let mut cb_err = 0.0f32;
            for row in 0..slice_rows.min(64) {
                quant::dequant_row(ti.ty, &raw[row * rb..(row + 1) * rb], &mut cpu_deq[..n_in]);
                for col in 0..ncols {
                    let mut s = 0.0f32;
                    for i in 0..n_in {
                        s += cpu_deq[i] * x_host[col * 2304 + i];
                    }
                    cb_err = cb_err.max((s - y_cb[col * slice_rows + row]).abs());
                }
            }
            println!("CUDA cuBLAS FP16 {} ({}x{}, ncols={}): max_err={:.5}", tname, slice_rows, n_in, ncols, cb_err);
            if cb_err > 0.05 {
                return Err(format!("cuBLAS error too high: {}", cb_err));
            }
        }
    }

    // Test SiTU + embed_lookup + softcap + argmax
    {
        let n_ff = 1152usize;
        let rows = 3usize;
        let mut gu = vec![0.0f32; rows * 2 * n_ff];
        for i in 0..gu.len() {
            gu[i] = ((i as f32 * 0.21).sin()) * 3.0;
        }
        let d_gu = DevBuf::alloc(&cu, gu.len() * 4)?;
        let d_situ = DevBuf::zero(&cu, rows * n_ff * 4)?;
        d_gu.upload_f32(&gu)?;
        let (mut p_gu, mut p_out, mut p_q8, mut n_i, mut r_i, mut beta, mut lb) =
            (d_gu.ptr, d_situ.ptr, 0u64, n_ff as i32, rows as i32, 4.0f32, 25.0f32);
        k.launch(
            &cu,
            k.situ_rows,
            (1, rows as u32, 1),
            (256, 1, 1),
            0,
            cu.st_main,
            &mut [cptr(&mut p_gu), cptr(&mut p_out), cptr(&mut p_q8), cptr(&mut n_i), cptr(&mut r_i), cptr(&mut beta), cptr(&mut lb)],
        )?;
        cu.sync()?;
        let got = d_situ.download_f32(rows * n_ff)?;
        let mut serr = 0.0f32;
        let mut worst = (0usize, 0usize, 0.0f32, 0.0f32);
        for r in 0..rows {
            for i in 0..n_ff {
                let refv = quant::situ(gu[r * 2 * n_ff + i], gu[r * 2 * n_ff + n_ff + i], 4.0, 25.0);
                let d = (refv - got[r * n_ff + i]).abs();
                if d > serr {
                    serr = d;
                    worst = (r, i, refv, got[r * n_ff + i]);
                }
            }
        }
        println!("CUDA SiTU: situ_err={:.7} worst={:?} got0..4={:?}", serr, worst, &got[..4]);
        if serr > 1e-5 {
            return Err(format!("SiTU mismatch {}", serr));
        }

        let (ti, emb_bytes) = g.tensor_bytes("token_embd.weight").ok_or("Missing token_embd.weight")?;
        let rb = ti.ty.row_bytes(2304);
        let test_ids = [1i32, 200i32, 32269i32];
        let d_emb = DevBuf::alloc(&cu, 40000 * rb)?;
        d_emb.upload_bytes(&emb_bytes[..40000 * rb])?;
        let d_ids = DevBuf::alloc(&cu, 12)?;
        let ids_b = unsafe { std::slice::from_raw_parts(test_ids.as_ptr() as *const u8, 12) };
        d_ids.upload_bytes(ids_b)?;
        let d_eout = DevBuf::alloc(&cu, 3 * 2304 * 4)?;
        let (mut pe, mut pt, mut pi, mut po, mut ne, mut nr) = (d_emb.ptr, ti.ty as i32, d_ids.ptr, d_eout.ptr, 2304i32, 3i32);
        k.launch(&cu, k.embed_lookup, (3, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut pe), cptr(&mut pt), cptr(&mut pi), cptr(&mut po), cptr(&mut ne), cptr(&mut nr)])?;
        cu.sync()?;
        let eg = d_eout.download_f32(3 * 2304)?;
        let mut eerr = 0.0f32;
        for (ri, &tokid) in test_ids.iter().enumerate() {
            quant::dequant_row(ti.ty, &emb_bytes[tokid as usize * rb..(tokid as usize + 1) * rb], &mut cpu_deq);
            for j in 0..2304 {
                eerr = eerr.max((cpu_deq[j] - eg[ri * 2304 + j]).abs());
            }
        }
        println!("CUDA embed_lookup {:?} max_err={:.7}", ti.ty, eerr);
        if eerr > 1e-5 {
            return Err(format!("embed_lookup mismatch {}", eerr));
        }
    }

    // ---------------------------------------------------------------------------------
    // 2. Test Inkling kernels: ink_mix, ink_ctrl_down + ink_control3_gate,
    //    ink_qkv_win + ink_flash_exact (FP16, FP8, Q8_0, K8V4), MoE doorbell
    // ---------------------------------------------------------------------------------
    {
        let h = 2304usize;
        let rows = 2usize;
        let mut states = vec![vec![0.0f32; rows * h]; 3];
        for s in 0..3 {
            for r in 0..rows {
                for i in 0..h {
                    states[s][r * h + i] = ((i as f32 * 0.03 * (s + 1) as f32 + r as f32).sin()) * 0.5;
                }
            }
        }
        let mut query = vec![0.0f32; 2 * h];
        for j in 0..2 {
            for i in 0..h {
                query[j * h + i] = ((i as f32 * 0.07 + j as f32).cos()) * 0.4;
            }
        }
        let norm_w: Vec<f32> = (0..h).map(|i| 0.8 + 0.4 * (i as f32 * 0.01).sin()).collect();
        let mut d_s = Vec::new();
        for s in 0..3 {
            let b = DevBuf::alloc(&cu, rows * h * 4)?;
            b.upload_f32(&states[s])?;
            d_s.push(b);
        }
        let d_out0 = DevBuf::alloc(&cu, rows * h * 4)?;
        let d_out1 = DevBuf::alloc(&cu, rows * h * 4)?;
        let d_q = DevBuf::alloc(&cu, 2 * h * 4)?;
        let d_nw = DevBuf::alloc(&cu, h * 4)?;
        let d_nout = DevBuf::alloc(&cu, rows * h * 4)?;
        d_q.upload_f32(&query)?;
        d_nw.upload_f32(&norm_w)?;
        let mut margs = cuda_src::MixKernelArgs {
            s: [d_s[0].ptr, d_s[1].ptr, d_s[2].ptr, 0, 0, 0],
            out: [d_out0.ptr, d_out1.ptr, 0, 0],
            query: d_q.ptr,
            norm_w: d_nw.ptr,
            norm_out: d_nout.ptr,
            q8_out: 0,
            n_states: 3,
            nq: 2,
            n_embd: h as i32,
            ffn_norm: 0,
            eps: 1e-6,
            pad: 0,
        };
        k.launch(&cu, k.ink_mix, (rows as u32, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut margs)])?;
        cu.sync()?;
        let gpu_nout = d_nout.download_f32(rows * h)?;
        let mut max_merr = 0.0f32;
        for r in 0..rows {
            let mut inv = [0.0f32; 3];
            let mut sum_s = [0.0f32; 3];
            for s in 0..3 {
                let mut ss = 0.0f32;
                for i in 0..h {
                    let v = states[s][r * h + i];
                    ss += v * v;
                }
                sum_s[s] = ss;
                inv[s] = 1.0f32 / (ss / h as f32 + 1e-6).sqrt();
            }
            let sc = 1.0f32 / (h as f32).sqrt();
            let mut dots = [0.0f32; 3];
            let mut mx = f32::NEG_INFINITY;
            for s in 0..3 {
                let mut d = 0.0f32;
                for i in 0..h {
                    d += states[s][r * h + i] * query[i];
                }
                dots[s] = d * inv[s] * sc;
                mx = mx.max(dots[s]);
            }
            let exps: Vec<f32> = dots.iter().map(|v| (v - mx).exp()).collect();
            let tot: f32 = exps.iter().sum();
            let mut acc = vec![0.0f32; h];
            let mut ss = 0.0f32;
            for i in 0..h {
                let mut a = 0.0f32;
                for s in 0..3 {
                    a += (exps[s] / tot) * inv[s] * states[s][r * h + i];
                }
                acc[i] = a;
                ss += a * a;
            }
            let nsc = 1.0f32 / (ss / h as f32 + 1e-6).sqrt();
            for i in 0..h {
                max_merr = max_merr.max((acc[i] * nsc * norm_w[i] - gpu_nout[r * h + i]).abs());
            }
        }
        println!("CUDA ink_mix max_err={:.7}", max_merr);
        if max_merr > 2e-5 {
            return Err(format!("ink_mix mismatch {}", max_merr));
        }

        // Test ink_qkv_win + ink_flash_exact across all 4 KV formats: 0=FP16, 1=FP8, 2=Q8_0, 3=K8V4
        let (n_head, n_kv, dim, n_rel, extent, taps) = (24usize, 8usize, 128usize, 16usize, 1024usize, 4usize);
        let qrows = 4usize;
        let q_init: Vec<f32> = (0..qrows * n_head * dim).map(|i| ((i as f32 * 0.07).sin()) * 0.4).collect();
        let r_init: Vec<f32> = (0..qrows * n_head * n_rel).map(|i| ((i as f32 * 0.13).cos()) * 0.4).collect();
        let kraw_h: Vec<f32> = (0..qrows * n_kv * dim).map(|i| ((i as f32 * 0.11).sin()) * 0.6).collect();
        let vraw_h: Vec<f32> = (0..qrows * n_kv * dim).map(|i| ((i as f32 * 0.19).cos()) * 0.6).collect();
        let kw_h: Vec<f32> = (0..n_kv * dim * taps).map(|i| ((i as f32 * 0.05).sin()) * 0.15).collect();
        let vw_h: Vec<f32> = (0..n_kv * dim * taps).map(|i| ((i as f32 * 0.09).cos()) * 0.15).collect();
        let sink_h: Vec<f32> = (0..qrows * n_head).map(|i| -0.2 + 0.1 * (i as f32)).collect();
        let rel_bias_h: Vec<f32> = (0..extent * n_rel).map(|i| ((i as f32 * 0.03).sin()) * 0.25).collect();

        // issue #34: the tensor-core kernel's gap to ink_flash_exact per KV layout, collected so every format's number
        // prints before the self-test decides (a tolerance is the manager's call, not the kernel's)
        let mut tc_over: Vec<(&str, f32, f32)> = Vec::new();
        for (kv_fmt, fname, tol) in [(0, "FP16", 2e-3), (1, "FP8", 0.08), (2, "Q8_0", 0.02), (3, "K8V4", 0.10), (4, "Q4_0", 0.12)] {
            let ring = 64usize;
            let k_rb = match kv_fmt {
                0 => n_kv * dim * 2,
                1 => n_kv * dim + n_kv * 4,
                4 => n_kv * (dim / 2) + n_kv * (dim / 32) * 2,
                _ => n_kv * dim + n_kv * (dim / 32) * 2,
            };
            let v_rb = match kv_fmt {
                3 | 4 => n_kv * (dim / 2) + n_kv * (dim / 32) * 2,
                _ => k_rb,
            };
            let dq = DevBuf::alloc(&cu, q_init.len() * 4)?; dq.upload_f32(&q_init)?;
            let dr = DevBuf::alloc(&cu, r_init.len() * 4)?; dr.upload_f32(&r_init)?;
            let dkraw = DevBuf::alloc(&cu, kraw_h.len() * 4)?; dkraw.upload_f32(&kraw_h)?;
            let dvraw = DevBuf::alloc(&cu, vraw_h.len() * 4)?; dvraw.upload_f32(&vraw_h)?;
            let dk = DevBuf::alloc(&cu, qrows * n_kv * dim * 4)?;
            let dv = DevBuf::alloc(&cu, qrows * n_kv * dim * 4)?;
            let dks = DevBuf::zero(&cu, (taps - 1) * n_kv * dim * 4)?;
            let dvs = DevBuf::zero(&cu, (taps - 1) * n_kv * dim * 4)?;
            let dkw = DevBuf::alloc(&cu, kw_h.len() * 4)?; dkw.upload_f32(&kw_h)?;
            let dvw = DevBuf::alloc(&cu, vw_h.len() * 4)?; dvw.upload_f32(&vw_h)?;
            let dkc = DevBuf::zero(&cu, ring * k_rb)?;
            let dvc = DevBuf::zero(&cu, ring * v_rb)?;
            let dsink = DevBuf::alloc(&cu, sink_h.len() * 4)?; dsink.upload_f32(&sink_h)?;
            let drb = DevBuf::alloc(&cu, rel_bias_h.len() * 4)?; drb.upload_f32(&rel_bias_h)?;
            let dout = DevBuf::alloc(&cu, q_init.len() * 4)?;

            let (mut pq, mut pr, mut pqs, mut prs, mut pkr, mut pvr, mut pk, mut pv) =
                (dq.ptr, dr.ptr, 0u64, 0u64, dkraw.ptr, dvraw.ptr, dk.ptr, dv.ptr);
            let (mut pks, mut pvs, mut pksp, mut pvsp, mut pkw, mut pvw, mut pkd, mut pvd) =
                (dks.ptr, dvs.ptr, 0u64, 0u64, dkw.ptr, dvw.ptr, 0u64, 0u64);
            let (mut pkc, mut pvc, mut nh_i, mut nkv_i, mut dim_i, mut nr_i, mut tp_i) =
                (dkc.ptr, dvc.ptr, n_head as i32, n_kv as i32, dim as i32, n_rel as i32, taps as i32);
            let (mut qt, mut rt, mut al, mut fl, mut ep, mut kn, mut vn) =
                (22.627417f32, 8.0f32, 0.1f32, 8192.0f32, 1e-6f32, 0.9f32, 0.9f32);
            let (mut pos0_i, mut rows_i, mut ring_i, mut fmt_i) = (0i64, qrows as i32, ring as i32, kv_fmt);
            k.launch(
                &cu,
                k.ink_qkv_win,
                ((2 * qrows * n_head + 2 * n_kv) as u32, 1, 1),
                (128, 1, 1),
                0,
                cu.st_main,
                &mut [
                    cptr(&mut pq), cptr(&mut pr), cptr(&mut pqs), cptr(&mut prs), cptr(&mut pkr), cptr(&mut pvr), cptr(&mut pk), cptr(&mut pv),
                    cptr(&mut pks), cptr(&mut pvs), cptr(&mut pksp), cptr(&mut pvsp), cptr(&mut pkw), cptr(&mut pvw), cptr(&mut pkd), cptr(&mut pvd),
                    cptr(&mut pkc), cptr(&mut pvc), cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut dim_i), cptr(&mut nr_i),
                    cptr(&mut tp_i), cptr(&mut qt), cptr(&mut rt), cptr(&mut al), cptr(&mut fl), cptr(&mut ep),
                    cptr(&mut kn), cptr(&mut vn), cptr(&mut pos0_i), cptr(&mut rows_i), cptr(&mut ring_i), cptr(&mut fmt_i),
                ],
            )?;
            let qscale = 1.0f32 / (dim as f32).sqrt();
            let (mut p_q, mut p_r, mut p_sk, mut p_rb, mut p_kc, mut p_vc, mut p_o) =
                (dq.ptr, dr.ptr, dsink.ptr, drb.ptr, dkc.ptr, dvc.ptr, dout.ptr);
            let (mut ext_i, mut win_i, mut qs_f) = (extent as i32, 1024i32, qscale);
            k.launch(
                &cu,
                k.ink_flash_exact,
                (n_head as u32, qrows as u32, 1),
                (128, 1, 1),
                0,
                cu.st_main,
                &mut [
                    cptr(&mut p_q), cptr(&mut p_r), cptr(&mut p_sk), cptr(&mut p_rb),
                    cptr(&mut p_kc), cptr(&mut p_vc), cptr(&mut p_o),
                    cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut dim_i), cptr(&mut nr_i), cptr(&mut ext_i),
                    cptr(&mut win_i), cptr(&mut ring_i), cptr(&mut fmt_i), cptr(&mut qs_f), cptr(&mut pos0_i), cptr(&mut rows_i),
                ],
            )?;
            cu.sync()?;

            let q_g = dq.download_f32(q_init.len())?;
            let r_g = dr.download_f32(r_init.len())?;
            let k_g = dk.download_f32(qrows * n_kv * dim)?;
            let v_g = dv.download_f32(qrows * n_kv * dim)?;
            let o_g = dout.download_f32(q_init.len())?;

            // Exact CPU attention over the exact clipped Q/R/K/V
            let mut aerr = 0.0f32;
            for t in 0..qrows {
                for hd in 0..n_head {
                    let gidx = hd / (n_head / n_kv);
                    let qp = &q_g[(t * n_head + hd) * dim..(t * n_head + hd + 1) * dim];
                    let rp = &r_g[(t * n_head + hd) * n_rel..(t * n_head + hd + 1) * n_rel];
                    let sk = sink_h[t * n_head + hd];
                    let mut m = 0.0f32;
                    let mut l = 1.0f32; // sink=0.0 virtual logit
                    let mut o = vec![0.0f32; dim];
                    for kp in 0..=t {
                        let kvec = &k_g[(kp * n_kv + gidx) * dim..(kp * n_kv + gidx + 1) * dim];
                        let vvec = &v_g[(kp * n_kv + gidx) * dim..(kp * n_kv + gidx + 1) * dim];
                        let mut dot = 0.0f32;
                        for d in 0..dim {
                            dot += (qp[d] * qscale) * kvec[d];
                        }
                        let dist = t - kp;
                        for d in 0..n_rel {
                            dot += rel_bias_h[dist * n_rel + d] * rp[d];
                        }
                        let sc = dot - sk;
                        let mn = m.max(sc);
                        let corr = (m - mn).exp();
                        let pw = (sc - mn).exp();
                        l = l * corr + pw;
                        for d in 0..dim {
                            o[d] = o[d] * corr + pw * vvec[d];
                        }
                        m = mn;
                    }
                    for d in 0..dim {
                        aerr = aerr.max((o[d] / l - o_g[(t * n_head + hd) * dim + d]).abs());
                    }
                }
            }
            println!("CUDA ink_flash_exact ({}): max_err={:.5}", fname, aerr);
            if aerr > tol {
                return Err(format!("ink_flash_exact ({}) err {} > {}", fname, aerr, tol));
            }

            // Same vector, same tolerance, the tiled prefill kernel (issue #22): it keeps ink_flash_gqa3_kernel's
            // four partial softmaxes per row, so its output must equal ink_flash_exact's bit for bit; the printed
            // max|new-old| is the check that the tiling changed nothing but the memory traffic.
            let dout_t = DevBuf::alloc(&cu, q_init.len() * 4)?;
            let (mut p_qt, mut p_rt, mut p_skt, mut p_rbt, mut p_kct, mut p_vct, mut p_ot) =
                (dq.ptr, dr.ptr, dsink.ptr, drb.ptr, dkc.ptr, dvc.ptr, dout_t.ptr);
            let (mut nh_t, mut nkv_t, mut dim_t, mut nr_t, mut ext_t, mut win_t, mut r_t, mut fmt_t, mut qs_t, mut p0_t, mut rw_t) =
                (n_head as i32, n_kv as i32, dim as i32, n_rel as i32, extent as i32, 1024i32, ring as i32, kv_fmt, qscale, 0i64, qrows as i32);
            k.launch(
                &cu,
                k.ink_flash_gqa3_tile,
                (((qrows + 15) / 16) as u32, n_kv as u32, 1),
                (512, 1, 1),
                0,
                cu.st_main,
                &mut [
                    cptr(&mut p_qt), cptr(&mut p_rt), cptr(&mut p_skt), cptr(&mut p_rbt),
                    cptr(&mut p_kct), cptr(&mut p_vct), cptr(&mut p_ot),
                    cptr(&mut nh_t), cptr(&mut nkv_t), cptr(&mut dim_t), cptr(&mut nr_t), cptr(&mut ext_t),
                    cptr(&mut win_t), cptr(&mut r_t), cptr(&mut fmt_t), cptr(&mut qs_t), cptr(&mut p0_t), cptr(&mut rw_t),
                ],
            )?;
            cu.sync()?;
            let o_t = dout_t.download_f32(q_init.len())?;
            let mut tdiff = 0.0f32;
            for i in 0..o_g.len() {
                tdiff = tdiff.max((o_g[i] - o_t[i]).abs());
            }
            println!("CUDA ink_flash_gqa3_tile ({}): max|tiled-one-row|={:.7}", fname, tdiff);
            if tdiff > tol {
                return Err(format!("ink_flash_gqa3_tile ({}) differs from ink_flash_exact by {} > {}", fname, tdiff, tol));
            }

            // The tensor-core prefill kernel (issue #34) against the same trusted one-row kernel.  It rounds q and the
            // weights to halves as the reference does, so this is NOT bit-for-bit: the printed number is the f16
            // rounding's own scale.  Two runs: pos0 = 0 exercises one 64-key tile (the keys past the block's last row
            // are zeros, which the mask drops), pos0 = 128 walks three tiles through the double buffer with the ring's
            // 64 cells wrapped twice, so the k0 loop, the prefetch and the running softmax are all crossed.
            if cu.sm_major >= 8 {
                let run_at = |f: crate::cu::CuFunction, grid: (u32, u32, u32), blk: u32, smem: u32, p0v: i64, outp: u64| -> Result<(), String> {
                    let (mut a_q, mut a_r, mut a_sk, mut a_rb, mut a_kc, mut a_vc, mut a_o) =
                        (dq.ptr, dr.ptr, dsink.ptr, drb.ptr, dkc.ptr, dvc.ptr, outp);
                    let (mut i_nh, mut i_nkv, mut i_dim, mut i_nr, mut i_ext) =
                        (n_head as i32, n_kv as i32, dim as i32, n_rel as i32, extent as i32);
                    let (mut i_win, mut i_ring, mut i_fmt, mut f_qs, mut i_p0, mut i_rows) =
                        (1024i32, ring as i32, kv_fmt, qscale, p0v, qrows as i32);
                    k.launch(&cu, f, grid, (blk, 1, 1), smem, cu.st_main, &mut [
                        cptr(&mut a_q), cptr(&mut a_r), cptr(&mut a_sk), cptr(&mut a_rb),
                        cptr(&mut a_kc), cptr(&mut a_vc), cptr(&mut a_o),
                        cptr(&mut i_nh), cptr(&mut i_nkv), cptr(&mut i_dim), cptr(&mut i_nr), cptr(&mut i_ext),
                        cptr(&mut i_win), cptr(&mut i_ring), cptr(&mut i_fmt), cptr(&mut f_qs), cptr(&mut i_p0), cptr(&mut i_rows),
                    ])
                };
                let mut tc_err = [0.0f32; 2];
                for (ri, &p0v) in [0i64, 128i64].iter().enumerate() {
                    run_at(k.ink_flash_exact, (n_head as u32, qrows as u32, 1), 128, 0, p0v, dout.ptr)?;
                    run_at(k.ink_flash_tc, (1, n_kv as u32, 1), 384, cuda_src::INK_TC_SMEM_BYTES, p0v, dout_t.ptr)?;
                    cu.sync()?;
                    let oe = dout.download_f32(q_init.len())?;
                    let ot = dout_t.download_f32(q_init.len())?;
                    for i in 0..oe.len() {
                        let e = (oe[i] - ot[i]).abs();
                        if e > tc_err[ri] { tc_err[ri] = e; }
                    }
                }
                println!("CUDA ink_flash_tc ({}): max|tc-exact|={:.7} (1 key tile, pos0=0)", fname, tc_err[0]);
                println!("CUDA ink_flash_tc ({}): max|tc-exact|={:.7} (3 key tiles, pos0=128)", fname, tc_err[1]);
                let te = if tc_err[0] > tc_err[1] { tc_err[0] } else { tc_err[1] };
                if te > tol {
                    println!("tolerance decision needed: max err {:.7} > {} for {}", te, tol, fname);
                    tc_over.push((fname, te, tol));
                }
            } else {
                println!("CUDA ink_flash_tc ({}): skipped, sm_{}{} has no mma.m16n8k16", fname, cu.sm_major, cu.sm_minor);
            }
        }
        if !tc_over.is_empty() {
            return Err(format!(
                "ink_flash_tc exceeds the existing tolerances for {:?} - tolerance decision needed (the numbers are printed above; f16 q and weight rounding with f32 accumulation is the expected scale)",
                tc_over
            ));
        }
    }

    // ---------------------------------------------------------------------------------
    // 3. Test Live GPU + CPU Doorbell MoE (route_rows_ring + moe_ids_mmvq + bell_sum_add)
    // ---------------------------------------------------------------------------------
    {
        let (n_embd, n_ff, n_expert, n_used, rows) = (2304usize, 1152usize, 128usize, 8usize, 2usize);
        let (ti_gu, raw_gu) = g.tensor_bytes("blk.0.ffn_gate_up_exps.weight").ok_or("missing gu")?;
        let (ti_dn, raw_dn) = g.tensor_bytes("blk.0.ffn_down_exps.weight").ok_or("missing dn")?;
        let rb_gu = ti_gu.ty.row_bytes(n_embd) * (2 * n_ff);
        let rb_dn = ti_dn.ty.row_bytes(n_ff) * n_embd;

        // Cache first 64 experts on GPU (slots[0..64] != 0), leave 64..128 on CPU!
        let n_gpu_slots = 64usize;
        let d_gu_cache = DevBuf::alloc(&cu, n_gpu_slots * rb_gu)?;
        let d_dn_cache = DevBuf::alloc(&cu, n_gpu_slots * rb_dn)?;
        d_gu_cache.upload_bytes(&raw_gu[..n_gpu_slots * rb_gu])?;
        d_dn_cache.upload_bytes(&raw_dn[..n_gpu_slots * rb_dn])?;

        let mut gu_slots_h = vec![0u64; n_expert];
        let mut dn_slots_h = vec![0u64; n_expert];
        for e in 0..n_gpu_slots {
            gu_slots_h[e] = d_gu_cache.ptr + (e * rb_gu) as u64;
            dn_slots_h[e] = d_dn_cache.ptr + (e * rb_dn) as u64;
        }
        let d_gu_slots = DevBuf::alloc(&cu, n_expert * 8)?;
        let d_dn_slots = DevBuf::alloc(&cu, n_expert * 8)?;
        d_gu_slots.upload_bytes(unsafe { std::slice::from_raw_parts(gu_slots_h.as_ptr() as *const u8, n_expert * 8) })?;
        d_dn_slots.upload_bytes(unsafe { std::slice::from_raw_parts(dn_slots_h.as_ptr() as *const u8, n_expert * 8) })?;

        let mut r_logits = vec![0.0f32; rows * n_expert];
        for r in 0..rows {
            for e in 0..n_expert {
                r_logits[r * n_expert + e] = ((e as f32 * 0.37 + r as f32 * 1.1).sin()) * 2.5;
            }
        }
        let d_rlogits = DevBuf::alloc(&cu, r_logits.len() * 4)?;
        d_rlogits.upload_f32(&r_logits)?;
        let d_ids = DevBuf::alloc(&cu, rows * n_used * 4)?;
        let d_rw = DevBuf::alloc(&cu, rows * n_used * 4)?;
        let d_x_moe = DevBuf::alloc(&cu, rows * n_embd * 4)?;
        let x_moe_h: Vec<f32> = (0..rows * n_embd).map(|i| ((i as f32 * 0.09).sin()) * 0.4).collect();
        d_x_moe.upload_f32(&x_moe_h)?;
        let d_xq8 = DevBuf::alloc(&cu, rows * (n_embd / 32) * 36)?;
        let (mut p_xm, mut p_xq, mut ne_i, mut r_i) = (d_x_moe.ptr, d_xq8.ptr, n_embd as i32, rows as i32);
        k.launch(&cu, k.quantize_q8_1, (rows as u32, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut p_xm), cptr(&mut p_xq), cptr(&mut ne_i), cptr(&mut r_i)])?;

        let (bell_h, bell_d) = cu.alloc_pinned(std::mem::size_of::<cuda_src::ExpertBell>())?;
        let (hx_h, hx_d) = cu.alloc_pinned(rows * n_embd * 4)?;
        let (hy_h, hy_d) = cu.alloc_pinned(rows * n_embd * 4)?;
        let d_seq = DevBuf::zero(&cu, 8)?;
        let d_gu_y = DevBuf::alloc(&cu, rows * n_used * 2 * n_ff * 4)?;
        let d_sy = DevBuf::alloc(&cu, rows * n_used * (n_ff / 32) * 36)?;
        let d_dn_y = DevBuf::alloc(&cu, rows * n_used * n_embd * 4)?;
        let d_acc = DevBuf::alloc(&cu, rows * n_embd * 4)?;

        // Spawn live Bell thread to handle uncached experts via AVX2+FMA WorkerPool
        let stop_bell = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop_bell);
        let bell_addr = bell_h as usize;
        let hx_addr = hx_h as usize;
        let hy_addr = hy_h as usize;
        let gu_off = (raw_gu.as_ptr() as usize, rb_gu, ti_gu.ty);
        let dn_off = (raw_dn.as_ptr() as usize, rb_dn, ti_dn.ty);
        let handle = std::thread::spawn(move || {
            let pool = quant::WorkerPool::new(8);
            let bell = unsafe { &mut *(bell_addr as *mut cuda_src::ExpertBell) };
            let hx = unsafe { std::slice::from_raw_parts(hx_addr as *const f32, rows * n_embd) };
            let hy = unsafe { std::slice::from_raw_parts_mut(hy_addr as *mut f32, rows * n_embd) };
            let raw_gu_s = unsafe { std::slice::from_raw_parts(gu_off.0 as *const u8, n_expert * gu_off.1) };
            let raw_dn_s = unsafe { std::slice::from_raw_parts(dn_off.0 as *const u8, n_expert * dn_off.1) };
            let mut last = 0u32;
            while !stop_clone.load(AtomicOrd::Acquire) {
                let r = unsafe { ptr::read_volatile(&bell.ring) };
                if r == last {
                    std::hint::spin_loop();
                    continue;
                }
                last = r;
                std::sync::atomic::fence(AtomicOrd::Acquire);
                let nj = bell.n as usize;
                let nr = bell.rows as usize;
                let mut xq_in = vec![0u8; nr * gu_off.2.q8_act_type().row_bytes(n_embd)];
                let qrb = gu_off.2.q8_act_type().row_bytes(n_embd);
                for rr in 0..nr {
                    quant::quantize_for_type(gu_off.2, &hx[rr * n_embd..(rr + 1) * n_embd], &mut xq_in[rr * qrb..(rr + 1) * qrb]);
                }
                hy.fill(0.0);
                let act_dn_rb = dn_off.2.q8_act_type().row_bytes(n_ff);
                for j in 0..nj {
                    let eid = bell.e[j] as usize;
                    let wgt = bell.w[j];
                    let row = bell.row[j] as usize;
                    let gu_sl = &raw_gu_s[eid * gu_off.1..(eid + 1) * gu_off.1];
                    let dn_sl = &raw_dn_s[eid * dn_off.1..(eid + 1) * dn_off.1];
                    let mut gu_out = vec![0.0f32; 2 * n_ff];
                    let xq_r = &xq_in[row * qrb..(row + 1) * qrb];
                    let gu_ptr = gu_out.as_mut_ptr() as usize;
                    pool.run(|tid, nt| {
                        let r0 = tid * (2 * n_ff) / nt;
                        let r1 = (tid + 1) * (2 * n_ff) / nt;
                        let dst = unsafe { std::slice::from_raw_parts_mut(gu_ptr as *mut f32, 2 * n_ff) };
                        quant::gemv_slice_cpu(gu_off.2, n_embd, r0, r1, gu_sl, xq_r, dst);
                    });
                    let mut h_act = vec![0.0f32; n_ff];
                    for i in 0..n_ff {
                        h_act[i] = quant::situ(gu_out[i], gu_out[n_ff + i], 4.0, 25.0);
                    }
                    let mut aq_dn = vec![0u8; act_dn_rb];
                    quant::quantize_for_type(dn_off.2, &h_act, &mut aq_dn);
                    let mut dn_out = vec![0.0f32; n_embd];
                    let dn_ptr = dn_out.as_mut_ptr() as usize;
                    pool.run(|tid, nt| {
                        let r0 = tid * n_embd / nt;
                        let r1 = (tid + 1) * n_embd / nt;
                        let dst = unsafe { std::slice::from_raw_parts_mut(dn_ptr as *mut f32, n_embd) };
                        quant::gemv_slice_cpu(dn_off.2, n_ff, r0, r1, dn_sl, &aq_dn, dst);
                    });
                    for i in 0..n_embd {
                        hy[row * n_embd + i] += wgt * dn_out[i];
                    }
                }
                std::sync::atomic::fence(AtomicOrd::Release);
                unsafe { ptr::write_volatile(&mut bell.ack, r) };
            }
        });

        let (mut p_rl, mut ne_e, mut nu_e, mut nr_e, mut p_bi, mut ws_e) =
            (d_rlogits.ptr, n_expert as i32, n_used as i32, rows as i32, 0u64, 8.0f32);
        let (mut p_ids, mut p_rw, mut p_sl, mut sf_i, mut ly_i, mut p_xm2, mut p_hxp, mut ne_m) =
            (d_ids.ptr, d_rw.ptr, d_gu_slots.ptr, n_used as i32, 0i32, d_x_moe.ptr, hx_d, n_embd as i32);
        let (mut p_bl, mut p_sq, mut p_us) = (bell_d, d_seq.ptr, 0u64);
        k.launch(
            &cu,
            k.route_rows_ring,
            (1, 1, 1),
            (256, 1, 1),
            0,
            cu.st_main,
            &mut [
                cptr(&mut p_rl), cptr(&mut ne_e), cptr(&mut nu_e), cptr(&mut nr_e), cptr(&mut p_bi), cptr(&mut ws_e),
                cptr(&mut p_ids), cptr(&mut p_rw), cptr(&mut p_sl), cptr(&mut sf_i), cptr(&mut ly_i),
                cptr(&mut p_xm2), cptr(&mut p_hxp), cptr(&mut ne_m), cptr(&mut p_bl), cptr(&mut p_sq), cptr(&mut p_us),
            ],
        )?;
        let count_i = (rows * n_used) as i32;
        let (mut t_gu, mut p_gs, mut p_id2, mut p_x2, mut p_gy, mut xe_1, mut cnt_1, mut nin_gu, mut nout_gu, mut nex_i, mut zm_1) =
            (ti_gu.ty as i32, d_gu_slots.ptr, d_ids.ptr, d_xq8.ptr, d_gu_y.ptr, n_used as i32, count_i, n_embd as i32, (2 * n_ff) as i32, n_expert as i32, 0i32);
        k.launch(
            &cu,
            k.moe_ids_mmvq,
            (((2 * n_ff + 3) / 4) as u32, count_i as u32, 1),
            (128, 1, 1),
            0,
            cu.st_main,
            &mut [
                cptr(&mut t_gu), cptr(&mut p_gs), cptr(&mut p_id2), cptr(&mut p_x2), cptr(&mut p_gy),
                cptr(&mut xe_1), cptr(&mut cnt_1), cptr(&mut nin_gu), cptr(&mut nout_gu), cptr(&mut nex_i), cptr(&mut zm_1),
            ],
        )?;
        let (mut p_gy2, mut p_no, mut p_sq8, mut nff_i, mut cnt_2, mut b_s, mut lb_s) =
            (d_gu_y.ptr, 0u64, d_sy.ptr, n_ff as i32, count_i, 4.0f32, 25.0f32);
        k.launch(
            &cu,
            k.situ_rows,
            (1, count_i as u32, 1),
            (256, 1, 1),
            0,
            cu.st_main,
            &mut [cptr(&mut p_gy2), cptr(&mut p_no), cptr(&mut p_sq8), cptr(&mut nff_i), cptr(&mut cnt_2), cptr(&mut b_s), cptr(&mut lb_s)],
        )?;
        let (mut t_dn, mut p_ds, mut p_id3, mut p_sq8_2, mut p_dy, mut xe_2, mut cnt_3, mut nin_dn, mut nout_dn, mut nex_2, mut zm_0) =
            (ti_dn.ty as i32, d_dn_slots.ptr, d_ids.ptr, d_sy.ptr, d_dn_y.ptr, 1i32, count_i, n_ff as i32, n_embd as i32, n_expert as i32, 1i32);
        k.launch(
            &cu,
            k.moe_ids_mmvq,
            (((n_embd + 3) / 4) as u32, count_i as u32, 1),
            (128, 1, 1),
            0,
            cu.st_main,
            &mut [
                cptr(&mut t_dn), cptr(&mut p_ds), cptr(&mut p_id3), cptr(&mut p_sq8_2), cptr(&mut p_dy),
                cptr(&mut xe_2), cptr(&mut cnt_3), cptr(&mut nin_dn), cptr(&mut nout_dn), cptr(&mut nex_2), cptr(&mut zm_0),
            ],
        )?;
        let (mut p_dy2, mut p_rw2, mut p_acc, mut ne_a, mut nu_a, mut nr_a, mut p_bl2, mut p_sq2, mut p_hy2) =
            (d_dn_y.ptr, d_rw.ptr, d_acc.ptr, n_embd as i32, n_used as i32, rows as i32, bell_d, d_seq.ptr, hy_d);
        k.launch(
            &cu,
            k.bell_sum_add,
            (1, 1, 1),
            (256, 1, 1),
            0,
            cu.st_main,
            &mut [
                cptr(&mut p_dy2), cptr(&mut p_rw2), cptr(&mut p_acc), cptr(&mut ne_a), cptr(&mut nu_a),
                cptr(&mut nr_a), cptr(&mut p_bl2), cptr(&mut p_sq2), cptr(&mut p_hy2),
            ],
        )?;
        cu.sync()?;
        stop_bell.store(true, AtomicOrd::Release);
        let _ = handle.join();

        let ids_g = d_ids.download_i32(rows * n_used)?;
        let rw_g = d_rw.download_f32(rows * n_used)?;
        let acc_g = d_acc.download_f32(rows * n_embd)?;
        let mut cpu_acc = vec![0.0f32; rows * n_embd];
        let rb_row_gu = ti_gu.ty.row_bytes(n_embd);
        let rb_row_dn = ti_dn.ty.row_bytes(n_ff);
        let mut drow_gu = vec![0.0f32; n_embd];
        let mut drow_dn = vec![0.0f32; n_ff];
        for r in 0..rows {
            for slot in 0..n_used {
                let eid = ids_g[r * n_used + slot] as usize;
                let wgt = rw_g[r * n_used + slot];
                let gu_sl = &raw_gu[eid * rb_gu..(eid + 1) * rb_gu];
                let dn_sl = &raw_dn[eid * rb_dn..(eid + 1) * rb_dn];
                let mut hact = vec![0.0f32; n_ff];
                for i in 0..n_ff {
                    quant::dequant_row(ti_gu.ty, &gu_sl[i * rb_row_gu..(i + 1) * rb_row_gu], &mut drow_gu);
                    let mut g_v = 0.0f32;
                    for j in 0..n_embd { g_v += drow_gu[j] * x_moe_h[r * n_embd + j]; }
                    quant::dequant_row(ti_gu.ty, &gu_sl[(n_ff + i) * rb_row_gu..(n_ff + i + 1) * rb_row_gu], &mut drow_gu);
                    let mut u_v = 0.0f32;
                    for j in 0..n_embd { u_v += drow_gu[j] * x_moe_h[r * n_embd + j]; }
                    hact[i] = quant::situ(g_v, u_v, 4.0, 25.0);
                }
                for i in 0..n_embd {
                    quant::dequant_row(ti_dn.ty, &dn_sl[i * rb_row_dn..(i + 1) * rb_row_dn], &mut drow_dn);
                    let mut dv = 0.0f32;
                    for j in 0..n_ff { dv += drow_dn[j] * hact[j]; }
                    cpu_acc[r * n_embd + i] += wgt * dv;
                }
            }
        }
        let mut merr = 0.0f32;
        for i in 0..acc_g.len() {
            merr = merr.max((acc_g[i] - cpu_acc[i]).abs());
        }
        println!("CUDA Hybrid GPU+CPU Doorbell MoE (ids={:?}): max_err={:.5}", &ids_g, merr);
        cu.free_pinned(bell_h);
        cu.free_pinned(hx_h);
        cu.free_pinned(hy_h);
        if merr > 0.15 {
            return Err(format!("Hybrid MoE doorbell mismatch {}", merr));
        }
    }

    // ---------------------------------------------------------------------------------
    // 4. Test ZHA kernels (store_q4 -> build_chunk -> score_select -> pool_fill -> attend)
    // ---------------------------------------------------------------------------------
    {
        let (n_head, n_kv, hd, n_rel, extent, csz, rcnt, p_slots, max_sel) =
            (24usize, 8usize, 128usize, 16usize, 1024usize, zr.chunk_size, zr.refs_per_head, 8usize, 2usize);
        let n_tok = 140usize; // 2 chunks (128 tokens) + 12 recent tail
        let n_chunks = n_tok / csz;
        let ring = 128usize;
        let max_ctx = 256usize;
        let (lkc_h, lkc_d) = cu.alloc_pinned(max_ctx * n_kv * (hd / 2))?;
        let (lks_h, lks_d) = cu.alloc_pinned(max_ctx * n_kv * 4 * 2)?;
        let (lvc_h, lvc_d) = cu.alloc_pinned(max_ctx * n_kv * (hd / 2))?;
        let (lvs_h, lvs_d) = cu.alloc_pinned(max_ctx * n_kv * 4 * 2)?;
        let d_refs = DevBuf::alloc(&cu, zr.refs[0].len() * 4)?;
        d_refs.upload_f32(&zr.refs[0])?;
        let d_khc = DevBuf::alloc(&cu, 8 * rcnt * n_kv * (hd / 2))?;
        let d_khs = DevBuf::alloc(&cu, 8 * rcnt * n_kv * 4 * 2)?;
        let d_vhc = DevBuf::alloc(&cu, 8 * rcnt * n_kv * (hd / 2))?;
        let d_vhs = DevBuf::alloc(&cu, 8 * rcnt * n_kv * 4 * 2)?;
        let d_bhat = DevBuf::alloc(&cu, 8 * rcnt * n_kv * 4)?;
        let d_pkc = DevBuf::alloc(&cu, n_kv * p_slots * csz * (hd / 2))?;
        let d_pks = DevBuf::alloc(&cu, n_kv * p_slots * csz * 4 * 2)?;
        let d_pvc = DevBuf::alloc(&cu, n_kv * p_slots * csz * (hd / 2))?;
        let d_pvs = DevBuf::alloc(&cu, n_kv * p_slots * csz * 4 * 2)?;
        let d_cmap = DevBuf::alloc(&cu, n_kv * 8 * 4)?;
        let neg1 = vec![-1i32; n_kv * p_slots.max(8)];
        d_cmap.upload_bytes(unsafe { std::slice::from_raw_parts(neg1.as_ptr() as *const u8, n_kv * 8 * 4) })?;
        let d_owner = DevBuf::alloc(&cu, n_kv * p_slots * 4)?;
        d_owner.upload_bytes(unsafe { std::slice::from_raw_parts(neg1.as_ptr() as *const u8, n_kv * p_slots * 4) })?;
        let d_hand = DevBuf::zero(&cu, n_kv * 4)?;
        let d_sel_ids = DevBuf::alloc(&cu, n_kv * max_sel * 4)?;
        let d_sel_cnt = DevBuf::alloc(&cu, n_kv * 4)?;

        let kv_q8_rb = n_kv * hd + n_kv * (hd / 32) * 2;
        let d_rk = DevBuf::zero(&cu, ring * kv_q8_rb)?;
        let d_rv = DevBuf::zero(&cu, ring * kv_q8_rb)?;
        let k_all: Vec<f32> = (0..n_tok * n_kv * hd).map(|i| ((i as f32 * 0.031).sin()) * 0.6).collect();
        let v_all: Vec<f32> = (0..n_tok * n_kv * hd).map(|i| ((i as f32 * 0.047).cos()) * 0.6).collect();
        let d_k = DevBuf::alloc(&cu, k_all.len() * 4)?; d_k.upload_f32(&k_all)?;
        let d_v = DevBuf::alloc(&cu, v_all.len() * 4)?; d_v.upload_f32(&v_all)?;
        let q_dec: Vec<f32> = (0..n_head * hd).map(|i| ((i as f32 * 0.071).sin()) * 0.5).collect();
        let r_dec: Vec<f32> = (0..n_head * n_rel).map(|i| ((i as f32 * 0.09).cos()) * 0.3).collect();
        let sink_d: Vec<f32> = vec![0.1f32; n_head];
        let rb_d: Vec<f32> = (0..extent * n_rel).map(|i| ((i as f32 * 0.02).sin()) * 0.2).collect();
        let d_q = DevBuf::alloc(&cu, q_dec.len() * 4)?; d_q.upload_f32(&q_dec)?;
        let d_r = DevBuf::alloc(&cu, r_dec.len() * 4)?; d_r.upload_f32(&r_dec)?;
        let d_sk = DevBuf::alloc(&cu, sink_d.len() * 4)?; d_sk.upload_f32(&sink_d)?;
        let d_rb = DevBuf::alloc(&cu, rb_d.len() * 4)?; d_rb.upload_f32(&rb_d)?;
        let d_out = DevBuf::alloc(&cu, q_dec.len() * 4)?;

        // Also store into Q8_0 recent ring via ink_qkv_win with zero conv weights? Or just run zha_store_q4 + manual/kernel ring!
        // Run zha_store_q4 on all n_tok rows, and store tail 12 rows into Q8_0 ring cleanly via ink_qkv_win with identity conv (taps=1->no, pass k_all+v_all via dummy or simple identity conv w=0).
        // With conv weights w=0, dyn=0, norm=1.0: (past[0] + 0) * 1.0 == x[t]! Wait: store_kv_head normalizes/clips k & v first!
        // So let's fill ring[128..140] directly using ink_qkv_win on k_all[128..] with w=0 and capture k_g, v_g, OR fill tail=0..0? No, test tail > 0 cleanly:
        let dkstate = DevBuf::zero(&cu, 3 * n_kv * hd * 4)?;
        let dvstate = DevBuf::zero(&cu, 3 * n_kv * hd * 4)?;
        let dkw0 = DevBuf::zero(&cu, n_kv * hd * 4 * 4)?;
        let dvw0 = DevBuf::zero(&cu, n_kv * hd * 4 * 4)?;
        let dk_tail_out = DevBuf::alloc(&cu, (n_tok - 128) * n_kv * hd * 4)?;
        let dv_tail_out = DevBuf::alloc(&cu, (n_tok - 128) * n_kv * hd * 4)?;
        // First zha_store_q4 for chunks 0..128
        {
            let (mut pk, mut pv, mut plkc, mut plks, mut plvc, mut plvs) = (d_k.ptr, d_v.ptr, lkc_d, lks_d, lvc_d, lvs_d);
            let (mut nkv_i, mut hd_i, mut p0_i, mut nr_i) = (n_kv as i32, hd as i32, 0i64, n_tok as i32);
            k.launch(&cu, k.zha_store_q4, (n_tok as u32, n_kv as u32, 1), (128, 1, 1), 0, cu.st_main, &mut [cptr(&mut pk), cptr(&mut pv), cptr(&mut plkc), cptr(&mut plks), cptr(&mut plvc), cptr(&mut plvs), cptr(&mut nkv_i), cptr(&mut hd_i), cptr(&mut p0_i), cptr(&mut nr_i)])?;
        }
        {
            // Store tail rows 128..140 into Q8_0 recent ring via ink_qkv_win
            let (mut pq, mut pr, mut pqs, mut prs, mut pkr, mut pvr, mut pk, mut pv) =
                (d_q.ptr, d_r.ptr, 0u64, 0u64, d_k.ptr + (128 * n_kv * hd * 4) as u64, d_v.ptr + (128 * n_kv * hd * 4) as u64, dk_tail_out.ptr, dv_tail_out.ptr);
            let (mut pks, mut pvs, mut pksp, mut pvsp, mut pkw, mut pvw, mut pkd, mut pvd) = (dkstate.ptr, dvstate.ptr, 0u64, 0u64, dkw0.ptr, dvw0.ptr, 0u64, 0u64);
            let (mut pkc, mut pvc, mut nh_i, mut nkv_i, mut dim_i, mut nr_i, mut tp_i) = (d_rk.ptr, d_rv.ptr, n_head as i32, n_kv as i32, hd as i32, n_rel as i32, 4i32);
            let (mut qt, mut rt, mut al, mut fl, mut ep, mut kn, mut vn) = (100.0f32, 100.0f32, 0.0f32, 1.0f32, 1e-6f32, 1.0f32, 1.0f32);
            let (mut pos0_i, mut rows_i, mut ring_i, mut fmt_i) = (128i64, 12i32, ring as i32, 2i32);
            k.launch(&cu, k.ink_qkv_win, ((2 * 12 * n_head + 2 * n_kv) as u32, 1, 1), (128, 1, 1), 0, cu.st_main, &mut [
                cptr(&mut pq), cptr(&mut pr), cptr(&mut pqs), cptr(&mut prs), cptr(&mut pkr), cptr(&mut pvr), cptr(&mut pk), cptr(&mut pv),
                cptr(&mut pks), cptr(&mut pvs), cptr(&mut pksp), cptr(&mut pvsp), cptr(&mut pkw), cptr(&mut pvw), cptr(&mut pkd), cptr(&mut pvd),
                cptr(&mut pkc), cptr(&mut pvc), cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut dim_i), cptr(&mut nr_i),
                cptr(&mut tp_i), cptr(&mut qt), cptr(&mut rt), cptr(&mut al), cptr(&mut fl), cptr(&mut ep),
                cptr(&mut kn), cptr(&mut vn), cptr(&mut pos0_i), cptr(&mut rows_i), cptr(&mut ring_i), cptr(&mut fmt_i),
            ])?;
        }
        {
            let (mut plkc, mut plks, mut plvc, mut plvs, mut pre, mut pkhc, mut pkhs, mut pvhc, mut pvhs, mut pbh) =
                (lkc_d, lks_d, lvc_d, lvs_d, d_refs.ptr, d_khc.ptr, d_khs.ptr, d_vhc.ptr, d_vhs.ptr, d_bhat.ptr);
            let (mut nkv_i, mut hd_i, mut c_i, mut r_i, mut c0_i, mut nc_i, mut mc_i) =
                (n_kv as i32, hd as i32, csz as i32, rcnt as i32, 0i32, n_chunks as i32, 8i32);
            k.launch(&cu, k.zha_build_chunk, (n_chunks as u32, n_kv as u32, 1), (128, 1, 1), 0, cu.st_main, &mut [
                cptr(&mut plkc), cptr(&mut plks), cptr(&mut plvc), cptr(&mut plvs), cptr(&mut pre),
                cptr(&mut pkhc), cptr(&mut pkhs), cptr(&mut pvhc), cptr(&mut pvhs), cptr(&mut pbh),
                cptr(&mut nkv_i), cptr(&mut hd_i), cptr(&mut c_i), cptr(&mut r_i), cptr(&mut c0_i), cptr(&mut nc_i), cptr(&mut mc_i),
            ])?;
        }
        let qsc = 1.0f32 / (hd as f32).sqrt();
        {
            let (mut pq, mut pkhc, mut pkhs, mut pbh, mut pcm, mut psi, mut psc) =
                (d_q.ptr, d_khc.ptr, d_khs.ptr, d_bhat.ptr, d_cmap.ptr, d_sel_ids.ptr, d_sel_cnt.ptr);
            let (mut nh_i, mut nkv_i, mut hd_i, mut r_i, mut nc_i, mut mc_i, mut p_i, mut ms_i, mut qs_f) =
                (n_head as i32, n_kv as i32, hd as i32, rcnt as i32, n_chunks as i32, 8i32, p_slots as i32, max_sel as i32, qsc);
            k.launch(&cu, k.zha_score_select_dec, (n_kv as u32, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [
                cptr(&mut pq), cptr(&mut pkhc), cptr(&mut pkhs), cptr(&mut pbh), cptr(&mut pcm), cptr(&mut psi), cptr(&mut psc),
                cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut hd_i), cptr(&mut r_i), cptr(&mut nc_i), cptr(&mut mc_i), cptr(&mut p_i), cptr(&mut ms_i), cptr(&mut qs_f),
            ])?;
        }
        {
            let (mut plkc, mut plks, mut plvc, mut plvs, mut pcm, mut pow, mut phn, mut psi, mut psc, mut ppkc, mut ppks, mut ppvc, mut ppvs) =
                (lkc_d, lks_d, lvc_d, lvs_d, d_cmap.ptr, d_owner.ptr, d_hand.ptr, d_sel_ids.ptr, d_sel_cnt.ptr, d_pkc.ptr, d_pks.ptr, d_pvc.ptr, d_pvs.ptr);
            let (mut nkv_i, mut hd_i, mut c_i, mut p_i, mut mc_i, mut ms_i) =
                (n_kv as i32, hd as i32, csz as i32, p_slots as i32, 8i32, max_sel as i32);
            k.launch(&cu, k.zha_pool_fill, (n_kv as u32, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [
                cptr(&mut plkc), cptr(&mut plks), cptr(&mut plvc), cptr(&mut plvs),
                cptr(&mut pcm), cptr(&mut pow), cptr(&mut phn), cptr(&mut psi), cptr(&mut psc),
                cptr(&mut ppkc), cptr(&mut ppks), cptr(&mut ppvc), cptr(&mut ppvs),
                cptr(&mut nkv_i), cptr(&mut hd_i), cptr(&mut c_i), cptr(&mut p_i), cptr(&mut mc_i), cptr(&mut ms_i),
            ])?;
        }
        {
            let (mut pq, mut pr, mut psk, mut prb, mut ppkc, mut ppks, mut ppvc, mut ppvs) =
                (d_q.ptr, d_r.ptr, d_sk.ptr, d_rb.ptr, d_pkc.ptr, d_pks.ptr, d_pvc.ptr, d_pvs.ptr);
            let (mut prk, mut prv, mut ring_i, mut fmt_i, mut pcm, mut psi, mut psc, mut po) =
                (d_rk.ptr, d_rv.ptr, ring as i32, 2i32, d_cmap.ptr, d_sel_ids.ptr, d_sel_cnt.ptr, d_out.ptr);
            let (mut nh_i, mut nkv_i, mut hd_i, mut nr_i, mut ext_i, mut c_i, mut p_i, mut nc_i, mut mc_i, mut ms_i, mut qs_f, mut pos_i) =
                (n_head as i32, n_kv as i32, hd as i32, n_rel as i32, extent as i32, csz as i32, p_slots as i32, n_chunks as i32, 8i32, max_sel as i32, qsc, 139i64);
            k.launch(&cu, k.zha_attend_exact_dec, (n_head as u32, 1, 1), (128, 1, 1), 0, cu.st_main, &mut [
                cptr(&mut pq), cptr(&mut pr), cptr(&mut psk), cptr(&mut prb),
                cptr(&mut ppkc), cptr(&mut ppks), cptr(&mut ppvc), cptr(&mut ppvs),
                cptr(&mut prk), cptr(&mut prv), cptr(&mut ring_i), cptr(&mut fmt_i),
                cptr(&mut pcm), cptr(&mut psi), cptr(&mut psc), cptr(&mut po),
                cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut hd_i), cptr(&mut nr_i), cptr(&mut ext_i),
                cptr(&mut c_i), cptr(&mut p_i), cptr(&mut nc_i), cptr(&mut mc_i), cptr(&mut ms_i), cptr(&mut qs_f), cptr(&mut pos_i),
            ])?;
        }
        cu.sync()?;

        // Check ZHA output against CPU using pinned Q4 leaves + tail K/V!
        let zha_out = d_out.download_f32(q_dec.len())?;
        let kt_g = dk_tail_out.download_f32(12 * n_kv * hd)?;
        let vt_g = dv_tail_out.download_f32(12 * n_kv * hd)?;
        let lkc_sl = unsafe { std::slice::from_raw_parts(lkc_h as *const u8, max_ctx * n_kv * (hd / 2)) };
        let lks_sl = unsafe { std::slice::from_raw_parts(lks_h as *const u16, max_ctx * n_kv * 4) };
        let lvc_sl = unsafe { std::slice::from_raw_parts(lvc_h as *const u8, max_ctx * n_kv * (hd / 2)) };
        let lvs_sl = unsafe { std::slice::from_raw_parts(lvs_h as *const u16, max_ctx * n_kv * 4) };
        let mut zerr = 0.0f32;
        for h in 0..n_head {
            let gidx = h / (n_head / n_kv);
            let qp = &q_dec[h * hd..(h + 1) * hd];
            let rp = &r_dec[h * n_rel..(h + 1) * n_rel];
            let mut m = 0.0f32;
            let mut l = 1.0f32;
            let mut o = vec![0.0f32; hd];
            for kp in 0..140usize {
                let mut dot = 0.0f32;
                let mut vv = [0.0f32; 128];
                if kp < 128 {
                    let base = (kp * n_kv + gidx) * (hd / 2);
                    let sbase = (kp * n_kv + gidx) * 4;
                    for d in 0..hd {
                        let kb = lkc_sl[base + (d >> 1)];
                        let kq = if (d & 1) != 0 { kb >> 4 } else { kb & 15 } as i32 - 8;
                        let kd = quant::f16_to_f32(lks_sl[sbase + (d >> 5)]);
                        let vb = lvc_sl[base + (d >> 1)];
                        let vq = if (d & 1) != 0 { vb >> 4 } else { vb & 15 } as i32 - 8;
                        let vd = quant::f16_to_f32(lvs_sl[sbase + (d >> 5)]);
                        dot += (qp[d] * qsc) * (kq as f32 * kd);
                        vv[d] = vq as f32 * vd;
                    }
                } else {
                    let t = kp - 128;
                    for d in 0..hd {
                        dot += (qp[d] * qsc) * kt_g[(t * n_kv + gidx) * hd + d];
                        vv[d] = vt_g[(t * n_kv + gidx) * hd + d];
                    }
                }
                let dist = 139 - kp;
                for d in 0..n_rel {
                    dot += rb_d[dist * n_rel + d] * rp[d];
                }
                let sc = dot - sink_d[h];
                let mn = m.max(sc);
                let corr = (m - mn).exp();
                let pw = (sc - mn).exp();
                l = l * corr + pw;
                for d in 0..hd {
                    o[d] = o[d] * corr + pw * vv[d];
                }
                m = mn;
            }
            for d in 0..hd {
                zerr = zerr.max((o[d] / l - zha_out[h * hd + d]).abs());
            }
        }
        println!("CUDA ZHA store_q4 + build + select + pool_fill + attend_exact: max_err={:.5}", zerr);
        cu.free_pinned(lkc_h); cu.free_pinned(lks_h); cu.free_pinned(lvc_h); cu.free_pinned(lvs_h);
        if zerr > 0.03 {
            return Err(format!("ZHA mismatch {}", zerr));
        }
    }

    // ---------------------------------------------------------------------------------
    // 5. Test DFlash2 kernels (df2_q4_tile, df2_rms_quant, df2_gemm_tc, df2_norm_rope_qk, df2_attn_bf16, topk, select_q4)
    // ---------------------------------------------------------------------------------
    {
        let (tinfo, tbytes) = df2.tensor_slice("layers.0.mlp.gate_proj.weight")?;
        let (n_out, n_in, ncols_df2) = (tinfo.rows, tinfo.cols, 6usize);
        let nb = n_in / 32;
        let out_pad = ((n_out + 15) / 16) * 16;
        let d_src = DevBuf::alloc(&cu, tbytes.len())?; d_src.upload_bytes(tbytes)?;
        let d_wq = DevBuf::alloc(&cu, out_pad * nb * 32)?;
        let d_wd = DevBuf::alloc(&cu, out_pad * nb * 2)?;
        let (mut ps, mut pq, mut pd, mut no_i, mut ni_i) = (d_src.ptr, d_wq.ptr, d_wd.ptr, n_out as i32, n_in as i32);
        k.launch(&cu, k.df2_q4_tile, (((n_out + 15) / 16) as u32, ((nb + 15) / 16) as u32, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut ps), cptr(&mut pq), cptr(&mut pd), cptr(&mut no_i), cptr(&mut ni_i)])?;

        let mut h_in = vec![0.0f32; ncols_df2 * n_in];
        for r in 0..ncols_df2 {
            for i in 0..n_in {
                h_in[r * n_in + i] = ((i as f32 * 0.11 + r as f32 * 0.6).sin()) * 0.8;
            }
        }
        let gamma_h: Vec<f32> = (0..n_in).map(|i| 0.9 + 0.2 * (i as f32 * 0.03).cos()).collect();
        let d_h = DevBuf::alloc(&cu, h_in.len() * 4)?; d_h.upload_f32(&h_in)?;
        let d_gam = DevBuf::alloc(&cu, gamma_h.len() * 4)?; d_gam.upload_f32(&gamma_h)?;
        let d_xq = DevBuf::alloc(&cu, nb * 8 * 32)?;
        let d_xd = DevBuf::alloc(&cu, nb * 8 * 4)?;
        let d_y = DevBuf::alloc(&cu, ncols_df2 * n_out * 4)?;
        let (mut ph, mut pg, mut pxn, mut ni_r, mut eps_r, mut pxq, mut pxd) =
            (d_h.ptr, d_gam.ptr, 0u64, n_in as i32, 1e-6f32, d_xq.ptr, d_xd.ptr);
        k.launch(&cu, k.df2_rms_quant, (ncols_df2 as u32, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut ph), cptr(&mut pg), cptr(&mut pxn), cptr(&mut ni_r), cptr(&mut eps_r), cptr(&mut pxq), cptr(&mut pxd)])?;
        let (mut pwq, mut pwd, mut pxq2, mut pxd2, mut py, mut ni_g, mut no_g, mut nc_g) =
            (d_wq.ptr, d_wd.ptr, d_xq.ptr, d_xd.ptr, d_y.ptr, n_in as i32, n_out as i32, ncols_df2 as i32);
        k.launch(&cu, k.df2_gemm_tc, (((n_out + 63) / 64) as u32, 1, 1), (128, 1, 1), 0, cu.st_main, &mut [cptr(&mut pwq), cptr(&mut pwd), cptr(&mut pxq2), cptr(&mut pxd2), cptr(&mut py), cptr(&mut ni_g), cptr(&mut no_g), cptr(&mut nc_g)])?;
        cu.sync()?;

        let y_df2 = d_y.download_f32(ncols_df2 * n_out)?;
        // CPU reference with RMSNorm + Q4_0 dequant
        let mut h_normed = vec![0.0f32; ncols_df2 * n_in];
        for r in 0..ncols_df2 {
            let ss: f32 = h_in[r * n_in..(r + 1) * n_in].iter().map(|v| v * v).sum();
            let sc = 1.0f32 / (ss / n_in as f32 + 1e-6).sqrt();
            for i in 0..n_in {
                h_normed[r * n_in + i] = h_in[r * n_in + i] * sc * gamma_h[i];
            }
        }
        let rb_q4 = quant::GgmlType::Q4_0.row_bytes(n_in);
        let mut max_rel = 0.0f32;
        let mut max_abs = 0.0f32;
        for row in [0usize, 17, 127, 2000, 6911] {
            quant::dequant_row(quant::GgmlType::Q4_0, &tbytes[row * rb_q4..(row + 1) * rb_q4], &mut cpu_deq[..n_in]);
            for col in 0..ncols_df2 {
                let mut refv = 0.0f32;
                for i in 0..n_in {
                    refv += cpu_deq[i] * h_normed[col * n_in + i];
                }
                let diff = (refv - y_df2[col * n_out + row]).abs();
                max_abs = max_abs.max(diff);
                if refv.abs() > 0.1 {
                    max_rel = max_rel.max(diff / refv.abs());
                }
            }
        }
        println!("CUDA df2_q4_tile + df2_rms_quant + df2_gemm_tc (6912x2304 ncols=6): max_abs={:.5} max_rel={:.5}", max_abs, max_rel);
        if max_abs > 0.15 {
            return Err(format!("df2_gemm_tc error too high: {}", max_abs));
        }

        // Also verify fc.weight (2304 x 9216, ncols=8) with df2_quant_rows + df2_gemm_tc
        {
            let (fc_info, fc_bytes) = df2.tensor_slice("fc.weight")?;
            let (fc_out, fc_in, fc_cols) = (fc_info.rows, fc_info.cols, 8usize);
            let fc_nb = fc_in / 32;
            let fc_pad = ((fc_out + 15) / 16) * 16;
            let fc_src = DevBuf::alloc(&cu, fc_bytes.len())?; fc_src.upload_bytes(fc_bytes)?;
            let fc_wq = DevBuf::alloc(&cu, fc_pad * fc_nb * 32)?;
            let fc_wd = DevBuf::alloc(&cu, fc_pad * fc_nb * 2)?;
            let (mut ps, mut pq, mut pd, mut no_i, mut ni_i) = (fc_src.ptr, fc_wq.ptr, fc_wd.ptr, fc_out as i32, fc_in as i32);
            k.launch(&cu, k.df2_q4_tile, (((fc_out + 15) / 16) as u32, ((fc_nb + 15) / 16) as u32, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut ps), cptr(&mut pq), cptr(&mut pd), cptr(&mut no_i), cptr(&mut ni_i)])?;
            let mut fc_x = vec![0.0f32; fc_cols * fc_in];
            for r in 0..fc_cols {
                for i in 0..fc_in {
                    fc_x[r * fc_in + i] = ((i as f32 * 0.031 + r as f32 * 0.47).sin()) * 3.5;
                }
            }
            let fc_dx = DevBuf::alloc(&cu, fc_x.len() * 4)?; fc_dx.upload_f32(&fc_x)?;
            let fc_xq = DevBuf::alloc(&cu, fc_nb * 8 * 32)?;
            let fc_xd = DevBuf::alloc(&cu, fc_nb * 8 * 4)?;
            let fc_dy = DevBuf::alloc(&cu, fc_cols * fc_out * 4)?;
            let (mut px, mut pxq, mut pxd, mut nki) = (fc_dx.ptr, fc_xq.ptr, fc_xd.ptr, fc_in as i32);
            k.launch(&cu, k.df2_quant_rows, (fc_cols as u32, fc_nb as u32, 1), (32, 1, 1), 0, cu.st_main, &mut [cptr(&mut px), cptr(&mut pxq), cptr(&mut pxd), cptr(&mut nki)])?;
            let (mut pwq, mut pwd, mut pxq2, mut pxd2, mut py, mut ni_g, mut no_g, mut nc_g) =
                (fc_wq.ptr, fc_wd.ptr, fc_xq.ptr, fc_xd.ptr, fc_dy.ptr, fc_in as i32, fc_out as i32, fc_cols as i32);
            k.launch(&cu, k.df2_gemm_tc, (((fc_out + 63) / 64) as u32, 1, 1), (128, 1, 1), 0, cu.st_main, &mut [cptr(&mut pwq), cptr(&mut pwd), cptr(&mut pxq2), cptr(&mut pxd2), cptr(&mut py), cptr(&mut ni_g), cptr(&mut no_g), cptr(&mut nc_g)])?;
            cu.sync()?;
            let y_fc = fc_dy.download_f32(fc_cols * fc_out)?;
            let rb_fc = quant::GgmlType::Q4_0.row_bytes(fc_in);
            let mut fc_deq = vec![0.0f32; fc_in];
            let mut fc_max_abs = 0.0f32;
            let mut fc_max_rel = 0.0f32;
            for row in [0usize, 15, 16, 127, 1024, 2303] {
                quant::dequant_row(quant::GgmlType::Q4_0, &fc_bytes[row * rb_fc..(row + 1) * rb_fc], &mut fc_deq);
                for col in 0..fc_cols {
                    let mut refv = 0.0f32;
                    for i in 0..fc_in {
                        refv += fc_deq[i] * fc_x[col * fc_in + i];
                    }
                    let diff = (refv - y_fc[col * fc_out + row]).abs();
                    fc_max_abs = fc_max_abs.max(diff);
                    if refv.abs() > 0.25 {
                        fc_max_rel = fc_max_rel.max(diff / refv.abs());
                    }
                }
            }
            println!("CUDA df2 fc.weight (2304x9216 ncols=8): max_abs={:.5} max_rel={:.5}", fc_max_abs, fc_max_rel);
            if fc_max_abs > 1.5 {
                return Err(format!("df2 fc.weight error too high: {}", fc_max_abs));
            }
        }

        // Test df2_topk_part + df2_topk_merge + df2_select_q4 on 200058 logits
        let n_keep = 200058usize;
        let topk = 16usize;
        let rows_tk = 2usize;
        let mut logits_h = vec![-5.0f32; rows_tk * n_keep];
        logits_h[42] = 9.5;
        logits_h[199999] = 8.2;
        logits_h[n_keep + 77777] = 11.1;
        let n_blocks = (n_keep + 2047) / 2048;
        let d_lg = DevBuf::alloc(&cu, logits_h.len() * 4)?; d_lg.upload_f32(&logits_h)?;
        let d_cv = DevBuf::alloc(&cu, rows_tk * n_blocks * topk * 4)?;
        let d_ci = DevBuf::alloc(&cu, rows_tk * n_blocks * topk * 4)?;
        let d_tkv = DevBuf::alloc(&cu, rows_tk * topk * 4)?;
        let d_tki = DevBuf::alloc(&cu, rows_tk * topk * 4)?;
        let (mut plg, mut pcv, mut pci, mut nk_i, mut st_i, mut tk_i, mut nb_i) =
            (d_lg.ptr, d_cv.ptr, d_ci.ptr, n_keep as i32, n_keep as i32, topk as i32, n_blocks as i32);
        k.launch(&cu, k.df2_topk_part, (n_blocks as u32, rows_tk as u32, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut plg), cptr(&mut pcv), cptr(&mut pci), cptr(&mut nk_i), cptr(&mut st_i), cptr(&mut tk_i), cptr(&mut nb_i)])?;
        let (mut pcv2, mut pci2, mut ptv, mut pti, mut nb_2, mut tk_2) = (d_cv.ptr, d_ci.ptr, d_tkv.ptr, d_tki.ptr, n_blocks as i32, topk as i32);
        k.launch(&cu, k.df2_topk_merge, (rows_tk as u32, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut pcv2), cptr(&mut pci2), cptr(&mut ptv), cptr(&mut pti), cptr(&mut nb_2), cptr(&mut tk_2)])?;
        cu.sync()?;
        let tki_g = d_tki.download_i32(rows_tk * topk)?;
        println!("CUDA df2_topk (200058 -> top16): row0_top2={:?}, row1_top1={}", &tki_g[0..2], tki_g[topk]);
        if tki_g[0] != 42 || tki_g[1] != 199999 || tki_g[topk] != 77777 {
            return Err(format!("df2_topk wrong ids: {:?}", tki_g));
        }

        // Also test df2_select_q4 on pinned predecessor_codebook / successor_codebook
        let (_, pred_bytes) = df2.tensor_slice("candidate_selector.predecessor_codebook")?;
        let (_, succ_bytes) = df2.tensor_slice("candidate_selector.successor_codebook")?;
        let (pred_h, pred_d) = cu.alloc_pinned(pred_bytes.len())?;
        let (succ_h, succ_d) = cu.alloc_pinned(succ_bytes.len())?;
        unsafe {
            ptr::copy_nonoverlapping(pred_bytes.as_ptr(), pred_h as *mut u8, pred_bytes.len());
            ptr::copy_nonoverlapping(succ_bytes.as_ptr(), succ_h as *mut u8, succ_bytes.len());
        }
        let rank = 256usize;
        let hp_h: Vec<f32> = (0..rows_tk * rank).map(|i| ((i as f32 * 0.13).sin()) * 0.5).collect();
        let d_hp = DevBuf::alloc(&cu, hp_h.len() * 4)?; d_hp.upload_f32(&hp_h)?;
        let d_out_tok = DevBuf::alloc(&cu, rows_tk * 4)?;
        let d_out_prob = DevBuf::alloc(&cu, rows_tk * 4)?;
        let (mut php, mut pun, mut ptki, mut ppr, mut psu, mut rnk_i, mut tk_3, mut nr_3, mut anc_i, mut pot, mut pop) =
            (d_hp.ptr, d_tkv.ptr, d_tki.ptr, pred_d, succ_d, rank as i32, topk as i32, rows_tk as i32, 32269i32, d_out_tok.ptr, d_out_prob.ptr);
        k.launch(&cu, k.df2_select_q4, (1, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [
            cptr(&mut php), cptr(&mut pun), cptr(&mut ptki), cptr(&mut ppr), cptr(&mut psu),
            cptr(&mut rnk_i), cptr(&mut tk_3), cptr(&mut nr_3), cptr(&mut anc_i), cptr(&mut pot), cptr(&mut pop),
        ])?;
        cu.sync()?;
        let ot = d_out_tok.download_i32(rows_tk)?;
        let op = d_out_prob.download_f32(rows_tk)?;
        println!("CUDA df2_select_q4 (pinned codebooks 28.9MiB x2): toks={:?} probs={:?}", ot, op);
        cu.free_pinned(pred_h);
        cu.free_pinned(succ_h);
        if ot[0] < 0 || !(0.0..=1.0).contains(&op[0]) {
            return Err("df2_select_q4 invalid output".to_string());
        }

        // Test df2_conv_quant + df2_conv_rms_quant + df2_norm_rope_qk + df2_attn_bf16
        {
            let h_dim = 2304usize;
            let grp = 16usize;
            let groups = h_dim / grp;
            let dyn_stride = 4 * groups;
            let rows_c = 8usize;
            let nb_c = h_dim / 32;
            let x_c: Vec<f32> = (0..rows_c * h_dim).map(|i| ((i as f32 * 0.07).sin()) * 0.5).collect();
            let dyn_c: Vec<f32> = (0..rows_c * dyn_stride).map(|i| ((i as f32 * 0.13).cos()) * 0.3).collect();
            let base_c: Vec<f32> = (0..4 * h_dim).map(|i| ((i as f32 * 0.05).sin()) * 0.4).collect();
            let res_c: Vec<f32> = (0..rows_c * h_dim).map(|i| ((i as f32 * 0.03).cos()) * 0.25).collect();
            let gam_c: Vec<f32> = (0..h_dim).map(|i| 0.8 + 0.3 * (i as f32 * 0.01).sin()).collect();
            let dx = DevBuf::alloc(&cu, x_c.len() * 4)?; dx.upload_f32(&x_c)?;
            let ddyn = DevBuf::alloc(&cu, dyn_c.len() * 4)?; ddyn.upload_f32(&dyn_c)?;
            let dbase = DevBuf::alloc(&cu, base_c.len() * 4)?; dbase.upload_f32(&base_c)?;
            let dhc = DevBuf::alloc(&cu, res_c.len() * 4)?; dhc.upload_f32(&res_c)?;
            let dgamc = DevBuf::alloc(&cu, gam_c.len() * 4)?; dgamc.upload_f32(&gam_c)?;
            let dxnc = DevBuf::alloc(&cu, rows_c * h_dim * 4)?;
            let dxq_c = DevBuf::alloc(&cu, nb_c * 8 * 32)?;
            let dxd_c = DevBuf::alloc(&cu, nb_c * 8 * 4)?;

            let (mut px, mut pd, mut ds_i, mut pb, mut nr_i, mut hh_i, mut gr_i, mut pxq, mut pxd) =
                (dx.ptr, ddyn.ptr, dyn_stride as i32, dbase.ptr, rows_c as i32, h_dim as i32, grp as i32, dxq_c.ptr, dxd_c.ptr);
            k.launch(&cu, k.df2_conv_quant, (rows_c as u32, ((nb_c + 7) / 8) as u32, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut px), cptr(&mut pd), cptr(&mut ds_i), cptr(&mut pb), cptr(&mut nr_i), cptr(&mut hh_i), cptr(&mut gr_i), cptr(&mut pxq), cptr(&mut pxd)])?;
            cu.sync()?;
            let mut h_xq = vec![0u8; dxq_c.bytes];
            let mut h_xd = vec![0.0f32; nb_c * 8];
            cu.dtoh(&mut h_xq, dxq_c.ptr)?;
            cu.dtoh(unsafe { std::slice::from_raw_parts_mut(h_xd.as_mut_ptr() as *mut u8, h_xd.len() * 4) }, dxd_c.ptr)?;
            let mut max_conv_err = 0.0f32;
            for r in 0..rows_c {
                for c in 0..h_dim {
                    let mut acc = 0.0f32;
                    for o in 0..2 {
                        if r >= o {
                            let kv = base_c[o * h_dim + c] + dyn_c[r * dyn_stride + o * groups + c / grp];
                            acc += kv * x_c[(r - o) * h_dim + c];
                        }
                    }
                    let blk = c / 32;
                    let lane = c & 31;
                    let qv = (h_xq[(blk * 8 + r) * 32 + lane] as i8) as f32 * h_xd[blk * 8 + r];
                    max_conv_err = max_conv_err.max((acc - qv).abs());
                }
            }

            let (mut px2, mut pd2, mut ds2, mut pb2, mut ph2, mut pg2, mut pxn2, mut nr2, mut hh2, mut gr2, mut ep2, mut pxq2, mut pxd2) =
                (dx.ptr, ddyn.ptr + (2 * groups * 4) as u64, dyn_stride as i32, dbase.ptr + (2 * h_dim * 4) as u64, dhc.ptr, dgamc.ptr, dxnc.ptr, rows_c as i32, h_dim as i32, grp as i32, 1e-6f32, dxq_c.ptr, dxd_c.ptr);
            k.launch(&cu, k.df2_conv_rms_quant, (rows_c as u32, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut px2), cptr(&mut pd2), cptr(&mut ds2), cptr(&mut pb2), cptr(&mut ph2), cptr(&mut pg2), cptr(&mut pxn2), cptr(&mut nr2), cptr(&mut hh2), cptr(&mut gr2), cptr(&mut ep2), cptr(&mut pxq2), cptr(&mut pxd2)])?;
            cu.sync()?;
            let xn_gpu = dxnc.download_f32(rows_c * h_dim)?;
            let mut max_crm_err = 0.0f32;
            for r in 0..rows_c {
                let mut hv = vec![0.0f32; h_dim];
                for c in 0..h_dim {
                    let mut acc = 0.0f32;
                    for o in 0..2 {
                        if r >= o {
                            let kv = base_c[(2 + o) * h_dim + c] + dyn_c[r * dyn_stride + (2 + o) * groups + c / grp];
                            acc += kv * x_c[(r - o) * h_dim + c];
                        }
                    }
                    hv[c] = res_c[r * h_dim + c] + acc;
                }
                let ss: f32 = hv.iter().map(|v| v * v).sum();
                let sc = 1.0f32 / (ss / h_dim as f32 + 1e-6).sqrt();
                for c in 0..h_dim {
                    max_crm_err = max_crm_err.max((hv[c] * sc * gam_c[c] - xn_gpu[r * h_dim + c]).abs());
                }
            }
            println!("CUDA df2_conv_quant + df2_conv_rms_quant: conv_q8_err={:.5} rms_err={:.7}", max_conv_err, max_crm_err);
            if max_conv_err > 0.015 || max_crm_err > 1e-4 {
                return Err(format!("df2_conv error: {} {}", max_conv_err, max_crm_err));
            }

            // Test df2_norm_rope_qk + df2_attn_bf16 (ctx + bidirectional block)
            let (nq_a, nkv_a, hd_a, rs_a, win_a) = (32usize, 8usize, 128usize, 64usize, 64usize);
            let (s_ctx, blk_r) = (5usize, 4usize);
            let k_ctx_raw: Vec<f32> = (0..s_ctx * nkv_a * hd_a).map(|i| ((i as f32 * 0.17).sin()) * 0.4).collect();
            let v_ctx_raw: Vec<f32> = (0..s_ctx * nkv_a * hd_a).map(|i| ((i as f32 * 0.11).cos()) * 0.4).collect();
            let q_blk_raw: Vec<f32> = (0..blk_r * nq_a * hd_a).map(|i| ((i as f32 * 0.09).sin()) * 0.4).collect();
            let k_blk_raw: Vec<f32> = (0..blk_r * nkv_a * hd_a).map(|i| ((i as f32 * 0.13).cos()) * 0.4).collect();
            let v_blk_raw: Vec<f32> = (0..blk_r * nkv_a * hd_a).map(|i| ((i as f32 * 0.19).sin()) * 0.4).collect();
            let gq_a: Vec<f32> = vec![1.0; hd_a];
            let gk_a: Vec<f32> = vec![1.0; hd_a];
            let dk_ctx = DevBuf::alloc(&cu, k_ctx_raw.len() * 4)?; dk_ctx.upload_f32(&k_ctx_raw)?;
            let dv_ctx = DevBuf::alloc(&cu, v_ctx_raw.len() * 4)?; dv_ctx.upload_f32(&v_ctx_raw)?;
            let dq_blk = DevBuf::alloc(&cu, q_blk_raw.len() * 4)?; dq_blk.upload_f32(&q_blk_raw)?;
            let dk_blk = DevBuf::alloc(&cu, k_blk_raw.len() * 4)?; dk_blk.upload_f32(&k_blk_raw)?;
            let dv_blk = DevBuf::alloc(&cu, v_blk_raw.len() * 4)?; dv_blk.upload_f32(&v_blk_raw)?;
            let dgq = DevBuf::alloc(&cu, hd_a * 4)?; dgq.upload_f32(&gq_a)?;
            let dgk = DevBuf::alloc(&cu, hd_a * 4)?; dgk.upload_f32(&gk_a)?;
            let dkr = DevBuf::zero(&cu, nkv_a * rs_a * hd_a * 2)?;
            let dvr = DevBuf::zero(&cu, nkv_a * rs_a * hd_a * 2)?;
            let dqn = DevBuf::zero(&cu, blk_r * nq_a * hd_a * 4)?;
            let dkb = DevBuf::zero(&cu, blk_r * nkv_a * hd_a * 4)?;
            let dao = DevBuf::zero(&cu, blk_r * nq_a * hd_a * 4)?;

            {
                let (mut pq, mut pk, mut pv, mut pgq, mut pgk, mut p0, mut th) = (0u64, dk_ctx.ptr, dv_ctx.ptr, dgq.ptr, dgk.ptr, 0i32, 10000.0f32);
                let (mut pqo, mut pko, mut pkr, mut pvr, mut nq_i, mut nkv_i, mut rs_i, mut nr_i, mut ep_f, mut wr_i) = (0u64, 0u64, dkr.ptr, dvr.ptr, nq_a as i32, nkv_a as i32, rs_a as i32, s_ctx as i32, 1e-6f32, 1i32);
                k.launch(&cu, k.df2_norm_rope_qk, (s_ctx as u32, nkv_a as u32, 1), (128, 1, 1), 0, cu.st_main, &mut [cptr(&mut pq), cptr(&mut pk), cptr(&mut pv), cptr(&mut pgq), cptr(&mut pgk), cptr(&mut p0), cptr(&mut th), cptr(&mut pqo), cptr(&mut pko), cptr(&mut pkr), cptr(&mut pvr), cptr(&mut nq_i), cptr(&mut nkv_i), cptr(&mut rs_i), cptr(&mut nr_i), cptr(&mut ep_f), cptr(&mut wr_i)])?;
            }
            {
                let (mut pq, mut pk, mut pv, mut pgq, mut pgk, mut p0, mut th) = (dq_blk.ptr, dk_blk.ptr, dv_blk.ptr, dgq.ptr, dgk.ptr, s_ctx as i32, 10000.0f32);
                let (mut pqo, mut pko, mut pkr, mut pvr, mut nq_i, mut nkv_i, mut rs_i, mut nr_i, mut ep_f, mut wr_i) = (dqn.ptr, dkb.ptr, 0u64, 0u64, nq_a as i32, nkv_a as i32, rs_a as i32, blk_r as i32, 1e-6f32, 0i32);
                k.launch(&cu, k.df2_norm_rope_qk, (blk_r as u32, (nq_a + nkv_a) as u32, 1), (128, 1, 1), 0, cu.st_main, &mut [cptr(&mut pq), cptr(&mut pk), cptr(&mut pv), cptr(&mut pgq), cptr(&mut pgk), cptr(&mut p0), cptr(&mut th), cptr(&mut pqo), cptr(&mut pko), cptr(&mut pkr), cptr(&mut pvr), cptr(&mut nq_i), cptr(&mut nkv_i), cptr(&mut rs_i), cptr(&mut nr_i), cptr(&mut ep_f), cptr(&mut wr_i)])?;
            }
            {
                let (mut pq, mut pkr, mut pvr, mut pkb, mut pvb, mut pout) = (dqn.ptr, dkr.ptr, dvr.ptr, dkb.ptr, dv_blk.ptr, dao.ptr);
                let (mut s_i, mut lo_i, mut nq_i, mut nkv_i, mut w_i, mut rs_i, mut br_i, mut bl_i) = (s_ctx as i32, 0i32, nq_a as i32, nkv_a as i32, win_a as i32, rs_a as i32, blk_r as i32, blk_r as i32);
                k.launch(&cu, k.df2_attn_bf16, (nq_a as u32, blk_r as u32, 1), (128, 1, 1), 0, cu.st_main, &mut [cptr(&mut pq), cptr(&mut pkr), cptr(&mut pvr), cptr(&mut pkb), cptr(&mut pvb), cptr(&mut pout), cptr(&mut s_i), cptr(&mut lo_i), cptr(&mut nq_i), cptr(&mut nkv_i), cptr(&mut w_i), cptr(&mut rs_i), cptr(&mut br_i), cptr(&mut bl_i)])?;
            }
            cu.sync()?;
            let ao_gpu = dao.download_f32(blk_r * nq_a * hd_a)?;
            let norm_rope_cpu = |src: &[f32], r: usize, heads: usize, h: usize, pos: usize| -> Vec<f32> {
                let sl = &src[(r * heads + h) * hd_a..(r * heads + h + 1) * hd_a];
                let ss: f32 = sl.iter().map(|v| v * v).sum();
                let sc = 1.0f32 / (ss / hd_a as f32 + 1e-6).sqrt();
                let y: Vec<f32> = sl.iter().map(|v| v * sc).collect();
                let mut out = vec![0.0f32; hd_a];
                for d in 0..hd_a {
                    let i = d & 63;
                    let ang = (pos as f64) * 10000.0f64.powf(-2.0 * (i as f64) / 128.0);
                    let (sn, cs) = (ang as f32).sin_cos();
                    out[d] = if d < 64 { y[d] * cs - y[d + 64] * sn } else { y[d] * cs + y[d - 64] * sn };
                }
                out
            };
            let mut max_attn_err = 0.0f32;
            for r in 0..blk_r {
                for h in 0..nq_a {
                    let g = h / (nq_a / nkv_a);
                    let qv = norm_rope_cpu(&q_blk_raw, r, nq_a, h, s_ctx + r);
                    let nkeys = s_ctx + blk_r;
                    let mut scs = vec![0.0f32; nkeys];
                    for j in 0..nkeys {
                        let kv = if j < s_ctx {
                            norm_rope_cpu(&k_ctx_raw, j, nkv_a, g, j)
                        } else {
                            norm_rope_cpu(&k_blk_raw, j - s_ctx, nkv_a, g, s_ctx + (j - s_ctx))
                        };
                        scs[j] = qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum::<f32>() / (hd_a as f32).sqrt();
                    }
                    let mx = scs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let ex: Vec<f32> = scs.iter().map(|v| (v - mx).exp()).collect();
                    let sm: f32 = ex.iter().sum();
                    for d in 0..hd_a {
                        let mut acc = 0.0f32;
                        for j in 0..nkeys {
                            let vv = if j < s_ctx {
                                v_ctx_raw[(j * nkv_a + g) * hd_a + d]
                            } else {
                                v_blk_raw[((j - s_ctx) * nkv_a + g) * hd_a + d]
                            };
                            acc += (ex[j] / sm) * vv;
                        }
                        max_attn_err = max_attn_err.max((acc - ao_gpu[(r * nq_a + h) * hd_a + d]).abs());
                    }
                }
            }
            println!("CUDA df2_norm_rope_qk + df2_attn_bf16 (ctx+bidir): max_err={:.6}", max_attn_err);
            if max_attn_err > 0.004 {
                return Err(format!("df2_attn_bf16 error too high: {}", max_attn_err));
            }
        }
    }

    // ---------------------------------------------------------------------------------
    // 6. Test BasinKV 1M kernels (store_wht4 -> build_index [Sphere & Quest] -> score -> select -> promote -> attend_slab)
    // ---------------------------------------------------------------------------------
    {
        let (n_head, n_kv, hd, n_rel, extent, bsz, w_blks, max_blks, n_tok) = (24usize, 8usize, 128usize, 16usize, 1024usize, 64usize, 4usize, 8usize, 140usize);
        let n_blks = n_tok / bsz; // 2 sealed blocks (128 tok) + 12 recent tail
        let ring = 128usize;
        let qsc = 1.0f32 / (hd as f32).sqrt();
        let (hkc_h, hkc_d) = cu.alloc_pinned(256 * n_kv * 64)?;
        let (hks_h, hks_d) = cu.alloc_pinned(256 * n_kv * 4)?;
        let (hvc_h, hvc_d) = cu.alloc_pinned(256 * n_kv * 64)?;
        let (hvs_h, hvs_d) = cu.alloc_pinned(256 * n_kv * 4)?;
        let k_all: Vec<f32> = (0..n_tok * n_kv * hd).map(|i| ((i as f32 * 0.037).sin()) * 0.6).collect();
        let v_all: Vec<f32> = (0..n_tok * n_kv * hd).map(|i| ((i as f32 * 0.051).cos()) * 0.6).collect();
        let q_dec: Vec<f32> = (0..n_head * hd).map(|i| ((i as f32 * 0.067).sin()) * 0.5).collect();
        let r_dec: Vec<f32> = (0..n_head * n_rel).map(|i| ((i as f32 * 0.089).cos()) * 0.3).collect();
        let sink_d: Vec<f32> = vec![0.1f32; n_head];
        let rb_d: Vec<f32> = (0..extent * n_rel).map(|i| ((i as f32 * 0.023).sin()) * 0.2).collect();
        let d_k = DevBuf::alloc(&cu, k_all.len() * 4)?; d_k.upload_f32(&k_all)?;
        let d_v = DevBuf::alloc(&cu, v_all.len() * 4)?; d_v.upload_f32(&v_all)?;
        let d_q = DevBuf::alloc(&cu, q_dec.len() * 4)?; d_q.upload_f32(&q_dec)?;
        let d_r = DevBuf::alloc(&cu, r_dec.len() * 4)?; d_r.upload_f32(&r_dec)?;
        let d_sk = DevBuf::alloc(&cu, sink_d.len() * 4)?; d_sk.upload_f32(&sink_d)?;
        let d_rb = DevBuf::alloc(&cu, rb_d.len() * 4)?; d_rb.upload_f32(&rb_d)?;
        let d_out = DevBuf::alloc(&cu, q_dec.len() * 4)?;
        let kv_q8_rb = n_kv * hd + n_kv * (hd / 32) * 2;
        let d_rk = DevBuf::zero(&cu, ring * kv_q8_rb)?;
        let d_rv = DevBuf::zero(&cu, ring * kv_q8_rb)?;
        // Store 12 tail tokens [128..140) into Q8_0 recent ring (identity conv)
        let dks0 = DevBuf::zero(&cu, 3 * n_kv * hd * 4)?;
        let dvs0 = DevBuf::zero(&cu, 3 * n_kv * hd * 4)?;
        let dkw0 = DevBuf::zero(&cu, n_kv * hd * 4 * 4)?;
        let dvw0 = DevBuf::zero(&cu, n_kv * hd * 4 * 4)?;
        let dkt = DevBuf::alloc(&cu, 12 * n_kv * hd * 4)?;
        let dvt = DevBuf::alloc(&cu, 12 * n_kv * hd * 4)?;
        {
            let (mut pq, mut pr, mut pqs, mut prs, mut pkr, mut pvr, mut pk, mut pv) =
                (d_q.ptr, d_r.ptr, 0u64, 0u64, d_k.ptr + (128 * n_kv * hd * 4) as u64, d_v.ptr + (128 * n_kv * hd * 4) as u64, dkt.ptr, dvt.ptr);
            let (mut pks, mut pvs, mut pksp, mut pvsp, mut pkw, mut pvw, mut pkd, mut pvd) = (dks0.ptr, dvs0.ptr, 0u64, 0u64, dkw0.ptr, dvw0.ptr, 0u64, 0u64);
            let (mut pkc, mut pvc, mut nh_i, mut nkv_i, mut dim_i, mut nr_i, mut tp_i) = (d_rk.ptr, d_rv.ptr, n_head as i32, n_kv as i32, hd as i32, n_rel as i32, 4i32);
            let (mut qt, mut rt, mut al, mut fl, mut ep, mut kn, mut vn) = (100.0f32, 100.0f32, 0.0f32, 1.0f32, 1e-6f32, 1.0f32, 1.0f32);
            let (mut pos0_i, mut rows_i, mut ring_i, mut fmt_i) = (128i64, 12i32, ring as i32, 2i32);
            k.launch(&cu, k.ink_qkv_win, ((2 * 12 * n_head + 2 * n_kv) as u32, 1, 1), (128, 1, 1), 0, cu.st_main, &mut [
                cptr(&mut pq), cptr(&mut pr), cptr(&mut pqs), cptr(&mut prs), cptr(&mut pkr), cptr(&mut pvr), cptr(&mut pk), cptr(&mut pv),
                cptr(&mut pks), cptr(&mut pvs), cptr(&mut pksp), cptr(&mut pvsp), cptr(&mut pkw), cptr(&mut pvw), cptr(&mut pkd), cptr(&mut pvd),
                cptr(&mut pkc), cptr(&mut pvc), cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut dim_i), cptr(&mut nr_i),
                cptr(&mut tp_i), cptr(&mut qt), cptr(&mut rt), cptr(&mut al), cptr(&mut fl), cptr(&mut ep),
                cptr(&mut kn), cptr(&mut vn), cptr(&mut pos0_i), cptr(&mut rows_i), cptr(&mut ring_i), cptr(&mut fmt_i),
            ])?;
        }
        {
            let (mut pk, mut pv, mut phkc, mut phks, mut phvc, mut phvs) = (d_k.ptr, d_v.ptr, hkc_d, hks_d, hvc_d, hvs_d);
            let (mut nkv_i, mut p0_i, mut nr_i, mut hcap_i) = (n_kv as i32, 0i64, n_tok as i32, 256i64);
            k.launch(&cu, k.basin_store_wht4, (((n_tok * n_kv + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, cu.st_main, &mut [cptr(&mut pk), cptr(&mut pv), cptr(&mut phkc), cptr(&mut phks), cptr(&mut phvc), cptr(&mut phvs), cptr(&mut nkv_i), cptr(&mut p0_i), cptr(&mut nr_i), cptr(&mut hcap_i)])?;
        }
        cu.sync()?;
        let kt_g = dkt.download_f32(12 * n_kv * hd)?;
        let vt_g = dvt.download_f32(12 * n_kv * hd)?;
        let q_g = d_q.download_f32(q_dec.len())?;
        let r_g = d_r.download_f32(r_dec.len())?;

        // Exact FP32 CPU reference over all 140 tokens (blocks 0..2 exact k_all/v_all + tail 128..140 kt_g/vt_g)
        let mut cpu_ref = vec![0.0f32; n_head * hd];
        for h in 0..n_head {
            let gidx = h / (n_head / n_kv);
            let qp = &q_g[h * hd..(h + 1) * hd];
            let rp = &r_g[h * n_rel..(h + 1) * n_rel];
            let (mut m, mut l, mut o) = (0.0f32, 1.0f32, vec![0.0f32; hd]);
            for kp in 0..140usize {
                let (kv, vv) = if kp < 128 {
                    (&k_all[(kp * n_kv + gidx) * hd..(kp * n_kv + gidx + 1) * hd], &v_all[(kp * n_kv + gidx) * hd..(kp * n_kv + gidx + 1) * hd])
                } else {
                    let t = kp - 128;
                    (&kt_g[(t * n_kv + gidx) * hd..(t * n_kv + gidx + 1) * hd], &vt_g[(t * n_kv + gidx) * hd..(t * n_kv + gidx + 1) * hd])
                };
                let mut dot = 0.0f32;
                for d in 0..hd { dot += (qp[d] * qsc) * kv[d]; }
                let dist = 139 - kp;
                for d in 0..n_rel { dot += rb_d[dist * n_rel + d] * rp[d]; }
                let sc = dot - sink_d[h];
                let mn = m.max(sc);
                let (corr, pw) = ((m - mn).exp(), (sc - mn).exp());
                l = l * corr + pw;
                for d in 0..hd { o[d] = o[d] * corr + pw * vv[d]; }
                m = mn;
            }
            for d in 0..hd { cpu_ref[h * hd + d] = o[d] / l; }
        }

        for (imode, iname, sfmt, sname, tol) in [(0i32, "Sphere", 2i32, "Q8_0", 0.08f32), (1i32, "Quest", 4i32, "Q4_0", 0.12f32)] {
            let d_idx = DevBuf::zero(&cu, n_kv * max_blks * (if imode == 0 { 72 } else { 260 }))?;
            let d_sc = DevBuf::zero(&cu, n_kv * max_blks * 4)?;
            let d_sk_sl = DevBuf::zero(&cu, n_kv * w_blks * bsz * (if sfmt == 4 { 72 } else { 136 }))?;
            let d_sv_sl = DevBuf::zero(&cu, n_kv * w_blks * bsz * (if sfmt == 4 { 72 } else { 136 }))?;
            let neg1 = vec![-1i32; n_kv * max_blks];
            let d_cm = DevBuf::alloc(&cu, n_kv * max_blks * 4)?;
            d_cm.upload_bytes(unsafe { std::slice::from_raw_parts(neg1.as_ptr() as *const u8, n_kv * max_blks * 4) })?;
            let d_ow = DevBuf::alloc(&cu, n_kv * w_blks * 4)?;
            d_ow.upload_bytes(unsafe { std::slice::from_raw_parts(neg1.as_ptr() as *const u8, n_kv * w_blks * 4) })?;
            let d_hn = DevBuf::zero(&cu, n_kv * 4)?;
            let d_si = DevBuf::zero(&cu, n_kv * w_blks * 4)?;
            let d_sn = DevBuf::zero(&cu, n_kv * 4)?;
            {
                let (mut phkc, mut phks, mut pidx, mut nkv_i, mut bs_i, mut b0_i, mut nb_i, mut mb_i, mut im_i) =
                    (hkc_d, hks_d, d_idx.ptr, n_kv as i32, bsz as i32, 0i32, n_blks as i32, max_blks as i32, imode);
                k.launch(&cu, k.basin_build_index, (n_blks as u32, n_kv as u32, 1), (32, 1, 1), 0, cu.st_main, &mut [cptr(&mut phkc), cptr(&mut phks), cptr(&mut pidx), cptr(&mut nkv_i), cptr(&mut bs_i), cptr(&mut b0_i), cptr(&mut nb_i), cptr(&mut mb_i), cptr(&mut im_i)])?;
            }
            {
                let (mut pq, mut pidx, mut pcm, mut nh_i, mut nkv_i, mut nr_i, mut nb_i, mut mb_i, mut im_i, mut qs_f, mut al_f, mut st_f, mut psc_o) =
                    (d_q.ptr, d_idx.ptr, d_cm.ptr, n_head as i32, n_kv as i32, 1i32, n_blks as i32, max_blks as i32, imode, qsc, 0.25f32, 1.0f32, d_sc.ptr);
                k.launch(&cu, k.basin_score_blocks, (1, n_kv as u32, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut pq), cptr(&mut pidx), cptr(&mut pcm), cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut nr_i), cptr(&mut nb_i), cptr(&mut mb_i), cptr(&mut im_i), cptr(&mut qs_f), cptr(&mut al_f), cptr(&mut st_f), cptr(&mut psc_o)])?;
                let (mut psc_i, mut nkv_2, mut nb_2, mut mb_2, mut tk_i, mut wb_i, mut psi_o, mut pscnt_o) =
                    (d_sc.ptr, n_kv as i32, n_blks as i32, max_blks as i32, 2i32, w_blks as i32, d_si.ptr, d_sn.ptr);
                k.launch(&cu, k.basin_select_topk, (n_kv as u32, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut psc_i), cptr(&mut nkv_2), cptr(&mut nb_2), cptr(&mut mb_2), cptr(&mut tk_i), cptr(&mut wb_i), cptr(&mut psi_o), cptr(&mut pscnt_o)])?;
            }
            {
                let (mut phkc, mut phks, mut phvc, mut phvs, mut pcm, mut pow, mut phn, mut psi, mut psc, mut psk, mut psv) =
                    (hkc_d, hks_d, hvc_d, hvs_d, d_cm.ptr, d_ow.ptr, d_hn.ptr, d_si.ptr, d_sn.ptr, d_sk_sl.ptr, d_sv_sl.ptr);
                let (mut nkv_p, mut bsz_p, mut wb_p, mut mb_p, mut sf_p) = (n_kv as i32, bsz as i32, w_blks as i32, max_blks as i32, sfmt);
                k.launch(&cu, k.basin_promote_wht4, (n_kv as u32, 1, 1), (128, 1, 1), 0, cu.st_main, &mut [cptr(&mut phkc), cptr(&mut phks), cptr(&mut phvc), cptr(&mut phvs), cptr(&mut pcm), cptr(&mut pow), cptr(&mut phn), cptr(&mut psi), cptr(&mut psc), cptr(&mut psk), cptr(&mut psv), cptr(&mut nkv_p), cptr(&mut bsz_p), cptr(&mut wb_p), cptr(&mut mb_p), cptr(&mut sf_p)])?;
            }
            {
                let (mut pq3, mut pr3, mut psk3, mut prb3, mut pslk, mut pslv, mut sf3) = (d_q.ptr, d_r.ptr, d_sk.ptr, d_rb.ptr, d_sk_sl.ptr, d_sv_sl.ptr, sfmt);
                let (mut prk3, mut prv3, mut ring_3, mut rfmt_3, mut pcm3, mut psi3, mut psc3, mut po3) = (d_rk.ptr, d_rv.ptr, ring as i32, 2i32, d_cm.ptr, d_si.ptr, d_sn.ptr, d_out.ptr);
                let (mut nh_3, mut nkv_3, mut hd_3, mut nr_3, mut ext_3, mut bsz_3, mut wb_3, mut nb_3, mut mb_3, mut qs_3, mut pos_3, mut rows_3) =
                    (n_head as i32, n_kv as i32, hd as i32, n_rel as i32, extent as i32, bsz as i32, w_blks as i32, n_blks as i32, max_blks as i32, qsc, 139i64, 1i32);
                k.launch(&cu, k.basin_attend_slab, (n_head as u32, 1, 1), (128, 1, 1), 0, cu.st_main, &mut [
                    cptr(&mut pq3), cptr(&mut pr3), cptr(&mut psk3), cptr(&mut prb3), cptr(&mut pslk), cptr(&mut pslv), cptr(&mut sf3),
                    cptr(&mut prk3), cptr(&mut prv3), cptr(&mut ring_3), cptr(&mut rfmt_3), cptr(&mut pcm3), cptr(&mut psi3), cptr(&mut psc3), cptr(&mut po3),
                    cptr(&mut nh_3), cptr(&mut nkv_3), cptr(&mut hd_3), cptr(&mut nr_3), cptr(&mut ext_3), cptr(&mut bsz_3), cptr(&mut wb_3), cptr(&mut nb_3), cptr(&mut mb_3), cptr(&mut qs_3), cptr(&mut pos_3), cptr(&mut rows_3),
                ])?;
            }
            cu.sync()?;
            let got = d_out.download_f32(q_dec.len())?;
            let mut berr = 0.0f32;
            for i in 0..got.len() { berr = berr.max((got[i] - cpu_ref[i]).abs()); }
            println!("CUDA BasinKV WHT-INT4 ({} + {} slab): max_err={:.5}", iname, sname, berr);
            if berr > tol { return Err(format!("BasinKV ({}/{}) mismatch {} > {}", iname, sname, berr, tol)); }
        }
        cu.free_pinned(hkc_h); cu.free_pinned(hks_h); cu.free_pinned(hvc_h); cu.free_pinned(hvs_h);
    }

    println!("=== ALL CUDA SELF-TESTS PASSED ===");
    Ok(())
}

// =====================================================================================================================
// SECTION 9: CLI Options & OpenAI/KV HTTP Server (--serve, --port)
// =====================================================================================================================
mod server {
    use super::*;
    use std::time::UNIX_EPOCH;

    pub struct Utf8Stream {
        buf: Vec<u8>,
    }

    impl Utf8Stream {
        pub fn new() -> Self {
            Self { buf: Vec::new() }
        }
        pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
            self.buf.extend_from_slice(bytes);
            let mut out = String::new();
            loop {
                match std::str::from_utf8(&self.buf) {
                    Ok(s) => {
                        out.push_str(s);
                        self.buf.clear();
                        break;
                    }
                    Err(e) => {
                        let v = e.valid_up_to();
                        if v > 0 {
                            out.push_str(unsafe { std::str::from_utf8_unchecked(&self.buf[..v]) });
                        }
                        if let Some(err_len) = e.error_len() {
                            out.push('\u{FFFD}');
                            self.buf.drain(..v + err_len);
                        } else {
                            self.buf.drain(..v);
                            break;
                        }
                    }
                }
            }
            out
        }
        pub fn finish(&mut self) -> String {
            if self.buf.is_empty() {
                return String::new();
            }
            let s = String::from_utf8_lossy(&self.buf).into_owned();
            self.buf.clear();
            s
        }
    }

    pub struct CliConfig {
        pub model: PathBuf,
        pub zha: Option<PathBuf>,
        pub run_opts: engine::RunOptions,
        pub serve: bool,
        pub host: String,
        pub port: u16,
        pub api_key: String,
        pub prompt: Option<String>,
        pub system: Option<String>,
        pub tokens: Option<Vec<i32>>,
        pub raw_prompt: bool,
        pub enable_thinking: bool,
        pub reasoning_effort: String,
        pub max_new: usize,
        pub temp: f32,
        pub top_k: usize,
        pub top_p: f32,
        pub seed: u64,
        pub quiet: bool,
        pub show_tokens: bool,
        pub self_test_cpu: bool,
        pub self_test_cuda: bool,
        pub smoke: bool,
        pub help: bool,
    }

    pub fn print_usage() {
        eprintln!(
            "strata8gb - Single-file Rust + CUDA/AVX2 engine for Inkling 2 Mini (RTX 3070 Ti 8GB + DDR5)\n\
             \n\
             USAGE:\n\
             \x20 strata8gb [OPTIONS]\n\
             \n\
             MODEL & KV OPTIONS:\n\
             \x20 --model <PATH>              GGUF model path (default D:\\models\\inkling-unbound\\Inkling-2-Mini-Unbound-v3.1-IQ3_M.gguf)\n\
             \x20 --draft-model <PATH>        DFlash2 DF2P .pack path (--use-df2 uses default path)\n\
             \x20 --zha <PATH>                ZHAR hierarchical sparse KV reference file (--use-zha uses default path)\n\
             \x20 --zha-pool <N>              ZHA resident chunks per KV head (default 48)\n\
             \x20 --zha-max-sel <N>           ZHA selected top chunks per step (default 16)\n\
             \x20 --use-basin                 Enable BasinKV 1M-context host/NVMe KV offload (WHT-INT4 + Quest/Sphere)\n\
             \x20 --basin-resident <N>        Fixed GPU resident KV tokens per full-attn head (default 2048)\n\
             \x20 --basin-host-mib <N>        Pinned host RAM budget MiB for BasinKV WHT-INT4 (default 12288)\n\
             \x20 --basin-index <quest|sphere> BasinKV GPU block index mode (default auto: quest<=256K, sphere>256K)\n\
             \x20 --basin-nvme <PATH>         Optional NVMe spill file prefix for blocks past --basin-host-mib\n\
             \x20 --kv <fp16|fp8|q8_0|k8v4|q4_0>  KV cache format (default q8_0)\n\
Part (B1) — BasinKV 1M-Context Host/NVMe Offload: CUDA Megakernels + Win32 NVMe Backing File

Architecture (BasinKV / OasisKV ported natively for 1,048,576 tokens on 8 GB VRAM + 31 GB RAM + optional NVMe):

Host KV compression (WHT-INT4): Randomized orthonormal 128-point in-warp Walsh-Hadamard transform + symmetric 4-bit quant (68 B/vector = 8.50 GiB for 1M tokens across all 8 full-attention visits; optional Win32 NVMe file spills blocks beyond --basin-host-mib)[1][2].

GPU block index (1M addressing = 16,384 blocks of 64 tokens): Selectable --basin-index quest (Shrunk-Box INT8 alpha = 0.25) or --basin-index sphere (72 B/block WHT-INT4 centroid + FP32 scale + 2× FP16 subspace radii r_lo, r_hi = 72 MiB total VRAM at 1M tokens!)[3][4].

Fixed static GPU working-set slab: [n_kv, W_blocks, 64] in Q8_0/Q4_0 (~34 MiB total VRAM for W = 2048 tokens/head across all 8 visits!), populated asynchronously over PCIe UVA on st_swap with 1-hop successor (b + 1) co-fetch and cache stickiness[1][3].
             \x20 --attn-requant <q8_0|q5_0|none>  Attn projection requantization (default none)\n\
             \x20 --loop-bf16                 BF16 loop controller rounding\n\
             \x20 --max-context <N>           Maximum sequence context length (default 4096)\n\
             \x20 --vram-reserve-mib <N>      VRAM reserve above buffers/MoE slots (default 384)\n\
             \x20 --gpu-experts <N>           Cap GPU resident expert slots\n\
             \x20 --no-expert-swaps           Disable hot expert swapping\n\
             \x20 --threads <N>               CPU threads for hybrid Bell MoE (default 12)\n\
             \x20 --session-reuse / --no-session-reuse  Prefix KV reuse (default on)\n\
             \x20 --park-mib <N>              Host RAM session parking budget MiB (default 1024)\n\
             \x20 --checkpoints <N>           Active prefix checkpoints per session (default 6)\n\
             \x20 --ckpt-every <N>            Checkpoint stride in tokens (default 2048)\n\
             \x20 --draft-conf <F>            DFlash2 min selector probability filter (default 0.0)\n\
             \x20 --max-draft <N>             DFlash2 max draft width 1..7 (default 7)\n\
             \n\
             GENERATION OPTIONS:\n\
             \x20 --prompt, -p <TEXT>         Prompt string (rendered with Inkling 2 chat template)\n\
             \x20 --system <TEXT>             Optional system message\n\
             \x20 --raw-prompt                Encode --prompt without chat template\n\
             \x20 --tokens <CSV>              Raw comma-separated token IDs\n\
             \x20 --tokens-file <PATH>        Read token IDs from a file (CSV/whitespace; for long prompts)\n\
             \x20 --no-think                  Disable thinking mode\n\
             \x20 --effort <LEVEL>            Reasoning effort: none|minimal|low|medium|high|xhigh\n\
             \x20 --max-new, -n <N>           Maximum generated tokens (default 512)\n\
             \x20 --temp <F>                  Sampling temperature (0 = greedy, default 0.0)\n\
             \x20 --top-k <N>                 Top-k filter (0 = disabled, default 0)\n\
             \x20 --top-p <F>                 Top-p nucleus filter (default 1.0)\n\
             \x20 --seed <N>                  RNG seed (default 42)\n\
             \n\
             SERVER & DIAGNOSTICS:\n\
             \x20 --serve                     Start OpenAI + KV HTTP server\n\
             \x20 --host <ADDR>               Bind host (default 127.0.0.1)\n\
             \x20 --port <PORT>               Bind port (default 8080)\n\
             \x20 --api-key <SECRET>          Bearer token required for non-OPTIONS routes\n\
             \x20 --profile                   Print per-phase per-token timing breakdown\n\
             \x20 --self-test-cpu             Run CPU GGUF/quant/tokenizer tests\n\
             \x20 --self-test-cuda            Run CUDA/ZHA/MoE/DFlash2 kernel tests"
        );
    }

    pub fn parse_cli(args: &[String]) -> Result<CliConfig, String> {
        let mut cfg = CliConfig {
            model: PathBuf::from(r"D:\models\inkling-unbound\Inkling-2-Mini-Unbound-v3.1-IQ3_M.gguf"),
            zha: None,
            run_opts: engine::RunOptions::default(),
            serve: false,
            host: "127.0.0.1".to_string(),
            port: 8080,
            api_key: String::new(),
            prompt: None,
            system: None,
            tokens: None,
            raw_prompt: false,
            enable_thinking: true,
            reasoning_effort: "high".to_string(),
            max_new: 512,
            temp: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 42,
            quiet: false,
            show_tokens: false,
            self_test_cpu: false,
            self_test_cuda: false,
            smoke: false,
            help: false,
        };
        let mut i = 1usize;
        let next_val = |args: &[String], idx: &mut usize, flag: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("Missing value for {}", flag))
        };
        while i < args.len() {
            let a = args[i].as_str();
            match a {
                "-h" | "--help" => cfg.help = true,
                "--profile" => cfg.run_opts.profile = true,
                "--parity-dump" => cfg.run_opts.parity_dump = true,
                "--self-test-cpu" => cfg.self_test_cpu = true,
                "--self-test-cuda" => cfg.self_test_cuda = true,
                "--smoke" => {
                    cfg.smoke = true;
                    if cfg.run_opts.max_context == 4096 {
                        cfg.run_opts.max_context = 2048;
                    }
                    if cfg.max_new == 512 {
                        cfg.max_new = 24;
                    }
                }
                "--use-zha" => {
                    cfg.zha = Some(PathBuf::from(r"D:\PolyStrata-v3\terminal\data\zha\inkling-2-mini-refs-c64-r4.bin"));
                }
                "--use-df2" => {
                    cfg.run_opts.draft_model = Some(PathBuf::from(r"D:\models\inkling-unbound\inkling-dflash2-q4.pack"));
                }
                "--model" => cfg.model = PathBuf::from(next_val(args, &mut i, a)?),
                "--draft-model" | "--draft" => cfg.run_opts.draft_model = Some(PathBuf::from(next_val(args, &mut i, a)?)),
                "--zha" => cfg.zha = Some(PathBuf::from(next_val(args, &mut i, a)?)),
                "--zha-pool" => cfg.run_opts.zha_pool = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --zha-pool")?,
                "--zha-max-sel" => cfg.run_opts.zha_max_sel = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --zha-max-sel")?,
                "--use-basin" | "--basinkv" => cfg.run_opts.use_basin = true,
                "--basin-resident" => cfg.run_opts.basin_resident = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --basin-resident")?,
                "--basin-host-mib" => cfg.run_opts.basin_host_mib = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --basin-host-mib")?,
                "--basin-index" => {
                    let v = next_val(args, &mut i, a)?;
                    cfg.run_opts.basin_index = match v.trim().to_ascii_lowercase().as_str() {
                        "sphere" => 0,
                        "quest" => 1,
                        "auto" => -1,
                        _ => return Err(format!("Bad --basin-index '{}' (expected quest|sphere|auto)", v)),
                    };
                }
                "--basin-nvme" => cfg.run_opts.basin_nvme = Some(PathBuf::from(next_val(args, &mut i, a)?)),
                "--kv" => cfg.run_opts.kv_fmt = engine::KvFmt::parse(&next_val(args, &mut i, a)?)?,
                "--attn-requant" => {
                    let v = next_val(args, &mut i, a)?;
                    cfg.run_opts.attn_requant = match v.trim().to_ascii_lowercase().as_str() {
                        "none" | "off" => None,
                        "q8_0" | "q8" => Some(quant::GgmlType::Q8_0),
                        "q5_0" | "q5" => Some(quant::GgmlType::Q5_0),
                        _ => return Err(format!("Bad --attn-requant '{}'", v)),
                    };
                }
                "--loop-bf16" => cfg.run_opts.loop_bf16 = true,
                "--max-context" => cfg.run_opts.max_context = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --max-context")?,
                "--vram-reserve-mib" => cfg.run_opts.vram_reserve_mib = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --vram-reserve-mib")?,
                "--gpu-experts" => cfg.run_opts.gpu_experts_limit = Some(next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --gpu-experts")?),
                "--no-expert-swaps" | "--freeze-experts" => { cfg.run_opts.expert_swaps = false; cfg.run_opts.freeze_experts = true; }
                "--tail-skip" => cfg.run_opts.tail_skip = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --tail-skip")?,
                "--prefill-batch" => cfg.run_opts.prefill_batch = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --prefill-batch")?,
                "--pinned-experts" => cfg.run_opts.pinned_experts_mib = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --pinned-experts")?,
                "--threads" => cfg.run_opts.threads = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --threads")?,
                "--session-reuse" => cfg.run_opts.session_reuse = true,
                "--no-session-reuse" => cfg.run_opts.session_reuse = false,
                "--park-mib" => cfg.run_opts.park_mib = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --park-mib")?,
                "--checkpoints" => cfg.run_opts.checkpoints = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --checkpoints")?,
                "--ckpt-every" => cfg.run_opts.ckpt_every = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --ckpt-every")?,
                "--draft-conf" => cfg.run_opts.draft_conf = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --draft-conf")?,
                "--max-draft" => cfg.run_opts.max_draft = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --max-draft")?,
                "--msg-mode" => cfg.run_opts.msg_state_mode = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --msg-mode")?,
                "--serve" => cfg.serve = true,
                "--host" => cfg.host = next_val(args, &mut i, a)?,
                "--port" => cfg.port = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --port")?,
                "--api-key" => cfg.api_key = next_val(args, &mut i, a)?,
                "--prompt" | "-p" => cfg.prompt = Some(next_val(args, &mut i, a)?),
                "--system" => cfg.system = Some(next_val(args, &mut i, a)?),
                "--raw-prompt" => cfg.raw_prompt = true,
                "--tokens" => {
                    let s = next_val(args, &mut i, a)?;
                    let mut ids = Vec::new();
                    for part in s.split(',') {
                        let p = part.trim();
                        if !p.is_empty() {
                            ids.push(p.parse::<i32>().map_err(|_| format!("Bad token id '{}'", p))?);
                        }
                    }
                    cfg.tokens = Some(ids);
                }
                "--tokens-file" => {
                    let path = next_val(args, &mut i, a)?;
                    let s = std::fs::read_to_string(&path).map_err(|e| format!("Cannot read tokens file '{}': {}", path, e))?;
                    let mut ids = Vec::new();
                    for part in s.split(|c: char| c == ',' || c == '\n' || c == '\r' || c == ' ' || c == '\t') {
                        let p = part.trim();
                        if !p.is_empty() {
                            ids.push(p.parse::<i32>().map_err(|_| format!("Bad token id '{}'", p))?);
                        }
                    }
                    cfg.tokens = Some(ids);
                }
                "--no-think" => cfg.enable_thinking = false,
                "--effort" => cfg.reasoning_effort = next_val(args, &mut i, a)?,
                "--max-new" | "-n" => cfg.max_new = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --max-new")?,
                "--temp" => cfg.temp = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --temp")?,
                "--top-k" => cfg.top_k = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --top-k")?,
                "--top-p" => cfg.top_p = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --top-p")?,
                "--seed" => cfg.seed = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --seed")?,
                "--quiet" => cfg.quiet = true,
                "--show-tokens" => cfg.show_tokens = true,
                _ => return Err(format!("Unknown argument '{}'. Pass --help for options.", a)),
            }
            i += 1;
        }
        Ok(cfg)
    }

    pub struct ServerState {
        pub engine: engine::InklingEngine,
        pub tok: tok::Tokenizer,
        pub model_id: String,
        pub started_unix: u64,
        pub req_counter: u64,
        pub total_prompt_tokens: usize,
        pub total_completion_tokens: usize,
    }

    struct HttpRequest {
        method: String,
        path: String,
        headers: HashMap<String, String>,
        body: Vec<u8>,
    }

    fn now_unix() -> u64 {
        std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    }

    fn read_http_request(stream: &mut TcpStream) -> Result<Option<HttpRequest>, String> {
        let mut head = Vec::with_capacity(2048);
        let mut tmp = [0u8; 4096];
        let header_end;
        loop {
            let n = stream.read(&mut tmp).map_err(|e| format!("HTTP read error: {}", e))?;
            if n == 0 {
                if head.is_empty() {
                    return Ok(None);
                }
                return Err("Unexpected EOF reading HTTP headers".to_string());
            }
            head.extend_from_slice(&tmp[..n]);
            if let Some(pos) = head.windows(4).position(|w| w == b"\r\n\r\n") {
                header_end = pos;
                break;
            }
            if head.len() > 65536 {
                return Err("HTTP header too large".to_string());
            }
        }

        let header_str = std::str::from_utf8(&head[..header_end]).map_err(|_| "Invalid UTF-8 HTTP header".to_string())?;
        let mut lines = header_str.split("\r\n");
        let req_line = lines.next().ok_or("Missing request line")?;
        let mut parts = req_line.split_whitespace();
        let method = parts.next().ok_or("Missing HTTP method")?.to_ascii_uppercase();
        let raw_target = parts.next().ok_or("Missing HTTP path")?;
        let path = raw_target.split('?').next().unwrap_or(raw_target).to_string();

        let mut headers = HashMap::new();
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
            }
        }
        if headers.get("expect").map(|s| s.eq_ignore_ascii_case("100-continue")).unwrap_or(false) {
            let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
            let _ = stream.flush();
        }
        let content_len: usize = headers
            .get("content-length")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        if content_len > (32 << 20) {
            return Err("Body too large".to_string());
        }
        let mut body = Vec::with_capacity(content_len);
        let already = &head[header_end + 4..];
        let take = already.len().min(content_len);
        body.extend_from_slice(&already[..take]);
        while body.len() < content_len {
            let rem = content_len - body.len();
            let mut chunk = vec![0u8; rem.min(65536)];
            let n = stream.read(&mut chunk).map_err(|e| format!("HTTP body read error: {}", e))?;
            if n == 0 {
                return Err("Unexpected EOF reading HTTP body".to_string());
            }
            body.extend_from_slice(&chunk[..n]);
        }
        Ok(Some(HttpRequest { method, path, headers, body }))
    }

    fn write_http_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &[u8]) {
        let hdr = format!(
            "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n",
            status, content_type, body.len()
        );
        let _ = stream.write_all(hdr.as_bytes());
        let _ = stream.write_all(body);
        let _ = stream.flush();
    }

    fn write_json(stream: &mut TcpStream, status: &str, v: &json::Val) {
        let mut s = String::new();
        json::write_compact(v, false, &mut s);
        write_http_response(stream, status, "application/json; charset=utf-8", s.as_bytes());
    }

    fn write_err(stream: &mut TcpStream, status: &str, msg: &str) {
        let err = json::Val::Obj(vec![(
            "error".to_string(),
            json::Val::Obj(vec![
                ("message".to_string(), json::Val::Str(msg.to_string())),
                ("type".to_string(), json::Val::Str("invalid_request_error".to_string())),
            ]),
        )]);
        write_json(stream, status, &err);
    }

    fn sse_send(stream: &mut TcpStream, v: &json::Val) -> bool {
        let mut s = String::from("data: ");
        json::write_compact(v, false, &mut s);
        s.push_str("\n\n");
        stream.write_all(s.as_bytes()).is_ok() && stream.flush().is_ok()
    }

    fn build_kv_status_json(st: &ServerState) -> json::Val {
        let eng = &st.engine;
        let (kv_vram, kv_host) = eng.kv_stats();
        let zha_chunks_built: usize = eng
            .kvs
            .iter()
            .filter_map(|kv| match kv {
                engine::VisitKv::Zha(z) => Some(z.built_chunks),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let ckpts: Vec<json::Val> = eng
            .sessions
            .active_ckpts
            .iter()
            .map(|c| json::Val::Num(c.pos as f64))
            .collect();
        let parked: Vec<json::Val> = eng
            .sessions
            .parked
            .iter()
            .map(|p| {
                json::Val::Obj(vec![
                    ("pos".to_string(), json::Val::Num(p.ckpts.last().map(|c| c.pos).unwrap_or(0) as f64)),
                    ("tokens".to_string(), json::Val::Num(p.tokens.len() as f64)),
                    ("bytes".to_string(), json::Val::Num(p.bytes as f64)),
                    ("last_used".to_string(), json::Val::Num(p.last_used as f64)),
                ])
            })
            .collect();
        let (df2_on, df2_vram, df2_drafts, df2_acc, df2_rounds) = match &eng.df2 {
            Some(d) => (true, d.vram_bytes, d.total_drafts, d.total_accepted, d.total_rounds),
            None => (false, 0, 0, 0, 0),
        };
        json::Val::Obj(vec![
            ("pos".to_string(), json::Val::Num(eng.pos as f64)),
            ("max_context".to_string(), json::Val::Num(eng.opts.max_context as f64)),
            ("kv_format".to_string(), json::Val::Str(eng.opts.kv_fmt.name().to_string())),
            ("kv_vram_bytes".to_string(), json::Val::Num(kv_vram as f64)),
            ("kv_host_bytes".to_string(), json::Val::Num(kv_host as f64)),
            ("zha_enabled".to_string(), json::Val::Bool(eng.zha_enabled)),
            ("zha_chunks_built".to_string(), json::Val::Num(zha_chunks_built as f64)),
            ("basin_enabled".to_string(), json::Val::Bool(eng.opts.use_basin)),
            ("basin_blocks_built".to_string(), json::Val::Num(eng.kvs.iter().filter_map(|kv| match kv { engine::VisitKv::Basin(b) => Some(b.built_blocks), _ => None }).max().unwrap_or(0) as f64)),
            ("session_reuse".to_string(), json::Val::Bool(eng.opts.session_reuse)),
            ("active_tokens".to_string(), json::Val::Num(eng.sessions.active_tokens.len() as f64)),
            ("checkpoints".to_string(), json::Val::Arr(ckpts)),
            ("parked_sessions".to_string(), json::Val::Arr(parked)),
            ("park_budget_bytes".to_string(), json::Val::Num(eng.sessions.max_park_bytes as f64)),
            ("prefix_hits".to_string(), json::Val::Num(eng.sessions.prefix_hits as f64)),
            ("prefix_tokens_saved".to_string(), json::Val::Num(eng.sessions.prefix_tokens_saved as f64)),
            ("moe_gpu_slots".to_string(), json::Val::Num(eng.moe.assigned_slots as f64)),
            ("moe_total_experts".to_string(), json::Val::Num((eng.spec.n_layer * eng.spec.n_expert) as f64)),
            ("moe_swaps".to_string(), json::Val::Num(eng.moe.total_swaps as f64)),
            ("free_vram_bytes".to_string(), json::Val::Num(eng.cu.free_vram() as f64)),
            ("dflash2_enabled".to_string(), json::Val::Bool(df2_on)),
            ("dflash2_vram_bytes".to_string(), json::Val::Num(df2_vram as f64)),
            ("dflash2_drafts".to_string(), json::Val::Num(df2_drafts as f64)),
            ("dflash2_accepted".to_string(), json::Val::Num(df2_acc as f64)),
            ("dflash2_rounds".to_string(), json::Val::Num(df2_rounds as f64)),
        ])
    }

    fn parse_stops(req: &json::Val) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(s) = req.get("stop") {
            match s {
                json::Val::Str(x) => {
                    if !x.is_empty() {
                        out.push(x.clone());
                    }
                }
                json::Val::Arr(arr) => {
                    for it in arr {
                        if let Some(x) = it.as_str() {
                            if !x.is_empty() {
                                out.push(x.to_string());
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        out
    }

    fn strip_end_tags(s: &str) -> String {
        s.replace("<|content_model_end_sampling|>", "")
            .replace("<|endoftext|>", "")
    }

    fn handle_chat(mut stream: TcpStream, state: &Arc<Mutex<ServerState>>, body: &[u8]) {
        let body_str = match std::str::from_utf8(body) {
            Ok(s) => s,
            Err(_) => {
                write_err(&mut stream, "400 Bad Request", "Invalid UTF-8 JSON body");
                return;
            }
        };
        let req = match json::parse(body_str) {
            Ok(v) => v,
            Err(e) => {
                write_err(&mut stream, "400 Bad Request", &format!("JSON parse error: {}", e));
                return;
            }
        };
        let msgs = match req.get("messages").and_then(|v| v.as_arr()) {
            Some(m) => m.to_vec(),
            None => {
                write_err(&mut stream, "400 Bad Request", "Missing 'messages' array");
                return;
            }
        };
        let tools: Option<Vec<json::Val>> = req.get("tools").and_then(|v| v.as_arr()).map(|a| a.to_vec());
        let enable_thinking = req
            .get("enable_thinking")
            .and_then(|v| v.as_bool())
            .or_else(|| req.get("thinking").and_then(|v| v.as_bool()))
            .or_else(|| {
                req.get("chat_template_kwargs")
                    .and_then(|k| k.get("enable_thinking"))
                    .and_then(|v| v.as_bool())
            })
            .unwrap_or(true);
        let reasoning_effort = req
            .get("reasoning_effort")
            .and_then(|v| v.as_str())
            .or_else(|| {
                req.get("chat_template_kwargs")
                    .and_then(|k| k.get("reasoning_effort"))
                    .and_then(|v| v.as_str())
            });
        let max_new = req
            .get("max_completion_tokens")
            .or_else(|| req.get("max_tokens"))
            .and_then(|v| v.as_i64())
            .unwrap_or(512)
            .max(1) as usize;
        let temp = req.get("temperature").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        let top_k = req.get("top_k").and_then(|v| v.as_i64()).unwrap_or(0).max(0) as usize;
        let top_p = req.get("top_p").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
        let seed = req.get("seed").and_then(|v| v.as_i64()).unwrap_or(42) as u64;
        let do_stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
        let include_usage = req
            .get("stream_options")
            .and_then(|o| o.get("include_usage"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let stops = parse_stops(&req);

        let rendered = tok::render_inkling2_chat(&msgs, tools.as_deref(), reasoning_effort, enable_thinking);
        let mut st = match state.lock() {
            Ok(g) => g,
            Err(_) => {
                write_err(&mut stream, "500 Internal Server Error", "Engine mutex poisoned");
                return;
            }
        };
        let prompt_ids = match st.tok.encode(&rendered, true) {
            Ok(ids) => ids,
            Err(e) => {
                write_err(&mut stream, "400 Bad Request", &format!("Tokenization error: {}", e));
                return;
            }
        };
        if let Err(e) = st.engine.check_prompt_fits(prompt_ids.len()) {
            write_err(&mut stream, "400 Bad Request", &e);
            return;
        }
        st.req_counter += 1;
        let req_id = format!("chatcmpl-strata8gb-{}", st.req_counter);
        let created = now_unix();
        let model_id = st.model_id.clone();

        if do_stream {
            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
            if stream.write_all(hdr.as_bytes()).is_err() || stream.flush().is_err() {
                return;
            }
            let init_chunk = json::Val::Obj(vec![
                ("id".to_string(), json::Val::Str(req_id.clone())),
                ("object".to_string(), json::Val::Str("chat.completion.chunk".to_string())),
                ("created".to_string(), json::Val::Num(created as f64)),
                ("model".to_string(), json::Val::Str(model_id.clone())),
                (
                    "choices".to_string(),
                    json::Val::Arr(vec![json::Val::Obj(vec![
                        ("index".to_string(), json::Val::Num(0.0)),
                        ("delta".to_string(), json::Val::Obj(vec![("role".to_string(), json::Val::Str("assistant".to_string()))])),
                        ("finish_reason".to_string(), json::Val::Null),
                    ])]),
                ),
            ]);
            let _ = sse_send(&mut stream, &init_chunk);
        }

        let mut u8s = Utf8Stream::new();
        let mut parser = tok::InklingStreamParser::new(!enable_thinking);
        let mut all_text = String::new();
        let mut all_reasoning = String::new();
        let mut all_content = String::new();
        let mut all_tool_calls: Vec<(String, String)> = Vec::new();
        let mut hit_custom_stop = false;
        let mut tc_counter = 0usize;

        let tok_ref = &st.tok as *const tok::Tokenizer;
        let stream_ptr = &mut stream as *mut TcpStream;
        let res = st.engine.generate_tokens(
            &prompt_ids,
            max_new,
            temp,
            top_k,
            top_p,
            seed,
            &[],
            |id| {
                let bytes = unsafe { &*tok_ref }.token_bytes(id);
                let piece = strip_end_tags(&u8s.push_bytes(&bytes));
                if piece.is_empty() {
                    return true;
                }
                all_text.push_str(&piece);
                for st_s in &stops {
                    if all_text.contains(st_s.as_str()) {
                        hit_custom_stop = true;
                        break;
                    }
                }
                let delta = parser.feed(&piece, hit_custom_stop);
                all_reasoning.push_str(&delta.reasoning);
                all_content.push_str(&delta.content);
                all_tool_calls.extend(delta.tool_calls.clone());

                if do_stream && (!delta.reasoning.is_empty() || !delta.content.is_empty() || !delta.tool_calls.is_empty()) {
                    let mut df = Vec::new();
                    if !delta.reasoning.is_empty() {
                        df.push(("reasoning_content".to_string(), json::Val::Str(delta.reasoning)));
                    }
                    if !delta.content.is_empty() {
                        df.push(("content".to_string(), json::Val::Str(delta.content)));
                    }
                    if !delta.tool_calls.is_empty() {
                        let tcs: Vec<json::Val> = delta
                            .tool_calls
                            .into_iter()
                            .map(|(nm, ar)| {
                                let idx = tc_counter;
                                tc_counter += 1;
                                json::Val::Obj(vec![
                                    ("index".to_string(), json::Val::Num(idx as f64)),
                                    ("id".to_string(), json::Val::Str(format!("call_{}", idx))),
                                    ("type".to_string(), json::Val::Str("function".to_string())),
                                    (
                                        "function".to_string(),
                                        json::Val::Obj(vec![
                                            ("name".to_string(), json::Val::Str(nm)),
                                            ("arguments".to_string(), json::Val::Str(ar)),
                                        ]),
                                    ),
                                ])
                            })
                            .collect();
                        df.push(("tool_calls".to_string(), json::Val::Arr(tcs)));
                    }
                    let chunk = json::Val::Obj(vec![
                        ("id".to_string(), json::Val::Str(req_id.clone())),
                        ("object".to_string(), json::Val::Str("chat.completion.chunk".to_string())),
                        ("created".to_string(), json::Val::Num(created as f64)),
                        ("model".to_string(), json::Val::Str(model_id.clone())),
                        (
                            "choices".to_string(),
                            json::Val::Arr(vec![json::Val::Obj(vec![
                                ("index".to_string(), json::Val::Num(0.0)),
                                ("delta".to_string(), json::Val::Obj(df)),
                                ("finish_reason".to_string(), json::Val::Null),
                            ])]),
                        ),
                    ]);
                    if !sse_send(unsafe { &mut *stream_ptr }, &chunk) {
                        return false;
                    }
                }
                !hit_custom_stop
            },
        );

        let (gen_ids, reused, pf_ms, dec_ms, sd, sa) = match res {
            Ok(v) => v,
            Err(e) => {
                if !do_stream {
                    write_err(&mut stream, "500 Internal Server Error", &e);
                }
                return;
            }
        };

        let tail = strip_end_tags(&u8s.finish());
        let fin_delta = parser.feed(&tail, true);
        all_reasoning.push_str(&fin_delta.reasoning);
        all_content.push_str(&fin_delta.content);
        all_tool_calls.extend(fin_delta.tool_calls.clone());

        st.total_prompt_tokens += prompt_ids.len();
        st.total_completion_tokens += gen_ids.len();

        let finish_reason = if !all_tool_calls.is_empty() {
            "tool_calls"
        } else if gen_ids.len() >= max_new && !hit_custom_stop {
            "length"
        } else {
            "stop"
        };
        let usage = json::Val::Obj(vec![
            ("prompt_tokens".to_string(), json::Val::Num(prompt_ids.len() as f64)),
            ("completion_tokens".to_string(), json::Val::Num(gen_ids.len() as f64)),
            ("total_tokens".to_string(), json::Val::Num((prompt_ids.len() + gen_ids.len()) as f64)),
            (
                "prompt_tokens_details".to_string(),
                json::Val::Obj(vec![("cached_tokens".to_string(), json::Val::Num(reused as f64))]),
            ),
        ]);

        if do_stream {
            if !fin_delta.reasoning.is_empty() || !fin_delta.content.is_empty() || !fin_delta.tool_calls.is_empty() {
                let mut df = Vec::new();
                if !fin_delta.reasoning.is_empty() {
                    df.push(("reasoning_content".to_string(), json::Val::Str(fin_delta.reasoning)));
                }
                if !fin_delta.content.is_empty() {
                    df.push(("content".to_string(), json::Val::Str(fin_delta.content)));
                }
                if !fin_delta.tool_calls.is_empty() {
                    let tcs: Vec<json::Val> = fin_delta
                        .tool_calls
                        .into_iter()
                        .map(|(nm, ar)| {
                            let idx = tc_counter;
                            tc_counter += 1;
                            json::Val::Obj(vec![
                                ("index".to_string(), json::Val::Num(idx as f64)),
                                ("id".to_string(), json::Val::Str(format!("call_{}", idx))),
                                ("type".to_string(), json::Val::Str("function".to_string())),
                                (
                                    "function".to_string(),
                                    json::Val::Obj(vec![
                                        ("name".to_string(), json::Val::Str(nm)),
                                        ("arguments".to_string(), json::Val::Str(ar)),
                                    ]),
                                ),
                            ])
                        })
                        .collect();
                    df.push(("tool_calls".to_string(), json::Val::Arr(tcs)));
                }
                let fchunk = json::Val::Obj(vec![
                    ("id".to_string(), json::Val::Str(req_id.clone())),
                    ("object".to_string(), json::Val::Str("chat.completion.chunk".to_string())),
                    ("created".to_string(), json::Val::Num(created as f64)),
                    ("model".to_string(), json::Val::Str(model_id.clone())),
                    (
                        "choices".to_string(),
                        json::Val::Arr(vec![json::Val::Obj(vec![
                            ("index".to_string(), json::Val::Num(0.0)),
                            ("delta".to_string(), json::Val::Obj(df)),
                            ("finish_reason".to_string(), json::Val::Null),
                        ])]),
                    ),
                ]);
                let _ = sse_send(&mut stream, &fchunk);
            }
            let stop_chunk = json::Val::Obj(vec![
                ("id".to_string(), json::Val::Str(req_id.clone())),
                ("object".to_string(), json::Val::Str("chat.completion.chunk".to_string())),
                ("created".to_string(), json::Val::Num(created as f64)),
                ("model".to_string(), json::Val::Str(model_id.clone())),
                (
                    "choices".to_string(),
                    json::Val::Arr(vec![json::Val::Obj(vec![
                        ("index".to_string(), json::Val::Num(0.0)),
                        ("delta".to_string(), json::Val::Obj(vec![])),
                        ("finish_reason".to_string(), json::Val::Str(finish_reason.to_string())),
                    ])]),
                ),
            ]);
            let _ = sse_send(&mut stream, &stop_chunk);
            if include_usage {
                let uchunk = json::Val::Obj(vec![
                    ("id".to_string(), json::Val::Str(req_id)),
                    ("object".to_string(), json::Val::Str("chat.completion.chunk".to_string())),
                    ("created".to_string(), json::Val::Num(created as f64)),
                    ("model".to_string(), json::Val::Str(model_id)),
                    ("choices".to_string(), json::Val::Arr(vec![])),
                    ("usage".to_string(), usage),
                ]);
                let _ = sse_send(&mut stream, &uchunk);
            }
            let _ = stream.write_all(b"data: [DONE]\n\n");
            let _ = stream.flush();
            return;
        }

        for st_s in &stops {
            if let Some(pos) = all_content.find(st_s.as_str()) {
                all_content.truncate(pos);
            }
        }
        let mut msg_fields = vec![("role".to_string(), json::Val::Str("assistant".to_string()))];
        msg_fields.push((
            "content".to_string(),
            if all_content.is_empty() && !all_tool_calls.is_empty() {
                json::Val::Null
            } else {
                json::Val::Str(all_content)
            },
        ));
        if !all_reasoning.is_empty() {
            msg_fields.push(("reasoning_content".to_string(), json::Val::Str(all_reasoning)));
        }
        if !all_tool_calls.is_empty() {
            let tcs: Vec<json::Val> = all_tool_calls
                .into_iter()
                .enumerate()
                .map(|(idx, (nm, ar))| {
                    json::Val::Obj(vec![
                        ("id".to_string(), json::Val::Str(format!("call_{}", idx))),
                        ("type".to_string(), json::Val::Str("function".to_string())),
                        (
                            "function".to_string(),
                            json::Val::Obj(vec![
                                ("name".to_string(), json::Val::Str(nm)),
                                ("arguments".to_string(), json::Val::Str(ar)),
                            ]),
                        ),
                    ])
                })
                .collect();
            msg_fields.push(("tool_calls".to_string(), json::Val::Arr(tcs)));
        }
        let tps = if dec_ms > 0.0 { gen_ids.len() as f64 / (dec_ms / 1000.0) } else { 0.0 };
        let resp = json::Val::Obj(vec![
            ("id".to_string(), json::Val::Str(req_id)),
            ("object".to_string(), json::Val::Str("chat.completion".to_string())),
            ("created".to_string(), json::Val::Num(created as f64)),
            ("model".to_string(), json::Val::Str(model_id)),
            (
                "choices".to_string(),
                json::Val::Arr(vec![json::Val::Obj(vec![
                    ("index".to_string(), json::Val::Num(0.0)),
                    ("message".to_string(), json::Val::Obj(msg_fields)),
                    ("finish_reason".to_string(), json::Val::Str(finish_reason.to_string())),
                ])]),
            ),
            ("usage".to_string(), usage),
            (
                "timings".to_string(),
                json::Val::Obj(vec![
                    ("prefill_ms".to_string(), json::Val::Num(pf_ms)),
                    ("decode_ms".to_string(), json::Val::Num(dec_ms)),
                    ("tokens_per_sec".to_string(), json::Val::Num(tps)),
                    ("cached_tokens".to_string(), json::Val::Num(reused as f64)),
                    ("dflash2_drafted".to_string(), json::Val::Num(sd as f64)),
                    ("dflash2_accepted".to_string(), json::Val::Num(sa as f64)),
                ]),
            ),
        ]);
        write_json(&mut stream, "200 OK", &resp);
    }

    fn handle_completions(mut stream: TcpStream, state: &Arc<Mutex<ServerState>>, body: &[u8]) {
        let body_str = match std::str::from_utf8(body) {
            Ok(s) => s,
            Err(_) => {
                write_err(&mut stream, "400 Bad Request", "Invalid UTF-8 JSON body");
                return;
            }
        };
        let req = match json::parse(body_str) {
            Ok(v) => v,
            Err(e) => {
                write_err(&mut stream, "400 Bad Request", &format!("JSON parse error: {}", e));
                return;
            }
        };
        let max_new = req.get("max_tokens").and_then(|v| v.as_i64()).unwrap_or(256).max(1) as usize;
        let temp = req.get("temperature").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        let top_k = req.get("top_k").and_then(|v| v.as_i64()).unwrap_or(0).max(0) as usize;
        let top_p = req.get("top_p").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
        let seed = req.get("seed").and_then(|v| v.as_i64()).unwrap_or(42) as u64;
        let do_stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
        let stops = parse_stops(&req);

        let mut st = match state.lock() {
            Ok(g) => g,
            Err(_) => {
                write_err(&mut stream, "500 Internal Server Error", "Engine mutex poisoned");
                return;
            }
        };
        let prompt_ids: Vec<i32> = match req.get("prompt") {
            Some(json::Val::Str(s)) => match st.tok.encode(s, true) {
                Ok(v) => v,
                Err(e) => {
                    write_err(&mut stream, "400 Bad Request", &e);
                    return;
                }
            },
            Some(json::Val::Arr(arr)) => {
                if arr.iter().all(|v| v.as_i64().is_some()) {
                    arr.iter().filter_map(|v| v.as_i64().map(|x| x as i32)).collect()
                } else if let Some(s) = arr.first().and_then(|v| v.as_str()) {
                    match st.tok.encode(s, true) {
                        Ok(v) => v,
                        Err(e) => {
                            write_err(&mut stream, "400 Bad Request", &e);
                            return;
                        }
                    }
                } else {
                    write_err(&mut stream, "400 Bad Request", "Bad prompt array");
                    return;
                }
            }
            _ => {
                write_err(&mut stream, "400 Bad Request", "Missing 'prompt'");
                return;
            }
        };
        if prompt_ids.is_empty() {
            write_err(&mut stream, "400 Bad Request", "Prompt is empty");
            return;
        }
        if let Err(e) = st.engine.check_prompt_fits(prompt_ids.len()) {
            write_err(&mut stream, "400 Bad Request", &e);
            return;
        }
        st.req_counter += 1;
        let req_id = format!("cmpl-strata8gb-{}", st.req_counter);
        let created = now_unix();
        let model_id = st.model_id.clone();
        if do_stream {
            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
            if stream.write_all(hdr.as_bytes()).is_err() || stream.flush().is_err() {
                return;
            }
        }
        let mut u8s = Utf8Stream::new();
        let mut text = String::new();
        let mut hit_stop = false;
        let tok_ref = &st.tok as *const tok::Tokenizer;
        let stream_ptr = &mut stream as *mut TcpStream;
        let res = st.engine.generate_tokens(&prompt_ids, max_new, temp, top_k, top_p, seed, &[], |id| {
            let bytes = unsafe { &*tok_ref }.token_bytes(id);
            let piece = strip_end_tags(&u8s.push_bytes(&bytes));
            if piece.is_empty() {
                return true;
            }
            text.push_str(&piece);
            for s in &stops {
                if text.contains(s.as_str()) {
                    hit_stop = true;
                    break;
                }
            }
            if do_stream {
                let chunk = json::Val::Obj(vec![
                    ("id".to_string(), json::Val::Str(req_id.clone())),
                    ("object".to_string(), json::Val::Str("text_completion".to_string())),
                    ("created".to_string(), json::Val::Num(created as f64)),
                    ("model".to_string(), json::Val::Str(model_id.clone())),
                    (
                        "choices".to_string(),
                        json::Val::Arr(vec![json::Val::Obj(vec![
                            ("index".to_string(), json::Val::Num(0.0)),
                            ("text".to_string(), json::Val::Str(piece)),
                            ("finish_reason".to_string(), json::Val::Null),
                        ])]),
                    ),
                ]);
                if !sse_send(unsafe { &mut *stream_ptr }, &chunk) {
                    return false;
                }
            }
            !hit_stop
        });
        let (gen_ids, reused, pf_ms, dec_ms, sd, sa) = match res {
            Ok(v) => v,
            Err(e) => {
                if !do_stream {
                    write_err(&mut stream, "500 Internal Server Error", &e);
                }
                return;
            }
        };
        let tail = strip_end_tags(&u8s.finish());
        text.push_str(&tail);
        for s in &stops {
            if let Some(pos) = text.find(s.as_str()) {
                text.truncate(pos);
            }
        }
        st.total_prompt_tokens += prompt_ids.len();
        st.total_completion_tokens += gen_ids.len();
        let finish_reason = if gen_ids.len() >= max_new && !hit_stop { "length" } else { "stop" };
        if do_stream {
            let stop_chunk = json::Val::Obj(vec![
                ("id".to_string(), json::Val::Str(req_id)),
                ("object".to_string(), json::Val::Str("text_completion".to_string())),
                ("created".to_string(), json::Val::Num(created as f64)),
                ("model".to_string(), json::Val::Str(model_id)),
                (
                    "choices".to_string(),
                    json::Val::Arr(vec![json::Val::Obj(vec![
                        ("index".to_string(), json::Val::Num(0.0)),
                        ("text".to_string(), json::Val::Str(tail)),
                        ("finish_reason".to_string(), json::Val::Str(finish_reason.to_string())),
                    ])]),
                ),
            ]);
            let _ = sse_send(&mut stream, &stop_chunk);
            let _ = stream.write_all(b"data: [DONE]\n\n");
            let _ = stream.flush();
            return;
        }
        let resp = json::Val::Obj(vec![
            ("id".to_string(), json::Val::Str(req_id)),
            ("object".to_string(), json::Val::Str("text_completion".to_string())),
            ("created".to_string(), json::Val::Num(created as f64)),
            ("model".to_string(), json::Val::Str(model_id)),
            (
                "choices".to_string(),
                json::Val::Arr(vec![json::Val::Obj(vec![
                    ("index".to_string(), json::Val::Num(0.0)),
                    ("text".to_string(), json::Val::Str(text)),
                    ("finish_reason".to_string(), json::Val::Str(finish_reason.to_string())),
                ])]),
            ),
            (
                "usage".to_string(),
                json::Val::Obj(vec![
                    ("prompt_tokens".to_string(), json::Val::Num(prompt_ids.len() as f64)),
                    ("completion_tokens".to_string(), json::Val::Num(gen_ids.len() as f64)),
                    ("total_tokens".to_string(), json::Val::Num((prompt_ids.len() + gen_ids.len()) as f64)),
                    ("cached_tokens".to_string(), json::Val::Num(reused as f64)),
                ]),
            ),
            (
                "timings".to_string(),
                json::Val::Obj(vec![
                    ("prefill_ms".to_string(), json::Val::Num(pf_ms)),
                    ("decode_ms".to_string(), json::Val::Num(dec_ms)),
                    ("dflash2_drafted".to_string(), json::Val::Num(sd as f64)),
                    ("dflash2_accepted".to_string(), json::Val::Num(sa as f64)),
                ]),
            ),
        ]);
        write_json(&mut stream, "200 OK", &resp);
    }

    pub fn serve_http(host: &str, port: u16, api_key: &str, state: Arc<Mutex<ServerState>>) -> Result<(), String> {
        let is_loopback = host == "127.0.0.1" || host == "localhost" || host == "::1";
        if !is_loopback && api_key.is_empty() {
            return Err("Refusing to bind non-loopback host without --api-key".to_string());
        }
        let addr = format!("{}:{}", host, port);
        let listener = TcpListener::bind(&addr).map_err(|e| format!("Failed to bind {}: {}", addr, e))?;
        let key_arc = Arc::new(api_key.to_string());
        eprintln!(
            "[strata8gb] HTTP server listening on http://{} (OpenAI + KV endpoints ready, auth={})",
            addr,
            if key_arc.is_empty() { "off" } else { "bearer" }
        );
        for conn in listener.incoming() {
            let mut stream = match conn {
                Ok(s) => s,
                Err(_) => continue,
            };
            let st = Arc::clone(&state);
            let k = Arc::clone(&key_arc);
            std::thread::spawn(move || {
                let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
                let req = match read_http_request(&mut stream) {
                    Ok(Some(r)) => r,
                    Ok(None) => return,
                    Err(e) => {
                        write_err(&mut stream, "400 Bad Request", &e);
                        return;
                    }
                };
                if req.method == "OPTIONS" {
                    write_http_response(&mut stream, "204 No Content", "text/plain", b"");
                    return;
                }
                if !k.is_empty() {
                    let expected = format!("Bearer {}", k.as_str());
                    let got = req.headers.get("authorization").map(|s| s.as_str()).unwrap_or("");
                    if got != expected {
                        write_err(&mut stream, "401 Unauthorized", "Invalid or missing Bearer token");
                        return;
                    }
                }
                match (req.method.as_str(), req.path.as_str()) {
                    ("GET", "/health") => {
                        let g = st.lock().unwrap();
                        let mut kv = match build_kv_status_json(&g) {
                            json::Val::Obj(f) => f,
                            _ => Vec::new(),
                        };
                        kv.insert(0, ("status".to_string(), json::Val::Str("ok".to_string())));
                        kv.insert(1, ("model".to_string(), json::Val::Str(g.model_id.clone())));
                        kv.push(("requests".to_string(), json::Val::Num(g.req_counter as f64)));
                        kv.push(("total_prompt_tokens".to_string(), json::Val::Num(g.total_prompt_tokens as f64)));
                        kv.push(("total_completion_tokens".to_string(), json::Val::Num(g.total_completion_tokens as f64)));
                        write_json(&mut stream, "200 OK", &json::Val::Obj(kv));
                    }
                    ("GET", "/v1/models") => {
                        let g = st.lock().unwrap();
                        let resp = json::Val::Obj(vec![
                            ("object".to_string(), json::Val::Str("list".to_string())),
                            (
                                "data".to_string(),
                                json::Val::Arr(vec![json::Val::Obj(vec![
                                    ("id".to_string(), json::Val::Str(g.model_id.clone())),
                                    ("object".to_string(), json::Val::Str("model".to_string())),
                                    ("created".to_string(), json::Val::Num(g.started_unix as f64)),
                                    ("owned_by".to_string(), json::Val::Str("strata8gb".to_string())),
                                    ("max_model_len".to_string(), json::Val::Num(g.engine.opts.max_context as f64)),
                                ])]),
                            ),
                        ]);
                        write_json(&mut stream, "200 OK", &resp);
                    }
                    ("GET", "/v1/kv/status") => {
                        let g = st.lock().unwrap();
                        let v = build_kv_status_json(&g);
                        write_json(&mut stream, "200 OK", &v);
                    }
                    ("POST", "/v1/kv/clear") => {
                        let clear_parked = if req.body.is_empty() {
                            true
                        } else {
                            std::str::from_utf8(&req.body)
                                .ok()
                                .and_then(|s| json::parse(s).ok())
                                .and_then(|v| v.get("clear_parked").and_then(|b| b.as_bool()))
                                .unwrap_or(true)
                        };
                        let mut g = st.lock().unwrap();
                        if let Err(e) = g.engine.trim_kv(0, clear_parked) {
                            write_err(&mut stream, "500 Internal Server Error", &e);
                            return;
                        }
                        let resp = json::Val::Obj(vec![
                            ("status".to_string(), json::Val::Str("cleared".to_string())),
                            ("pos".to_string(), json::Val::Num(g.engine.pos as f64)),
                            ("parked_sessions".to_string(), json::Val::Num(g.engine.sessions.parked.len() as f64)),
                        ]);
                        write_json(&mut stream, "200 OK", &resp);
                    }
                    ("POST", "/v1/kv/trim") => {
                        let parsed = std::str::from_utf8(&req.body)
                            .ok()
                            .and_then(|s| json::parse(s).ok())
                            .unwrap_or(json::Val::Null);
                        let keep = parsed
                            .get("keep_tokens")
                            .or_else(|| parsed.get("max_tokens"))
                            .and_then(|v| v.as_i64())
                            .unwrap_or(0)
                            .max(0) as usize;
                        let clear_parked = parsed.get("clear_parked").and_then(|b| b.as_bool()).unwrap_or(false);
                        let mut g = st.lock().unwrap();
                        match g.engine.trim_kv(keep, clear_parked) {
                            Ok(new_pos) => {
                                let resp = json::Val::Obj(vec![
                                    ("status".to_string(), json::Val::Str("trimmed".to_string())),
                                    ("pos".to_string(), json::Val::Num(new_pos as f64)),
                                    ("parked_sessions".to_string(), json::Val::Num(g.engine.sessions.parked.len() as f64)),
                                ]);
                                write_json(&mut stream, "200 OK", &resp);
                            }
                            Err(e) => write_err(&mut stream, "500 Internal Server Error", &e),
                        }
                    }
                    ("POST", "/v1/chat/completions") => handle_chat(stream, &st, &req.body),
                    ("POST", "/v1/completions") => handle_completions(stream, &st, &req.body),
                    _ => write_err(&mut stream, "404 Not Found", &format!("No route for {} {}", req.method, req.path)),
                }
            });
        }
        Ok(())
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cfg = match server::parse_cli(&args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Error: {}", e);
            std::process::exit(2);
        }
    };
    if cfg.help {
        server::print_usage();
        return;
    }
    if cfg.self_test_cpu {
        let df2 = cfg.run_opts.draft_model.as_deref().or(Some(Path::new(r"D:\models\inkling-unbound\inkling-dflash2-q4.pack")));
        let zha = cfg.zha.as_deref().or(Some(Path::new(r"D:\PolyStrata-v3\terminal\data\zha\inkling-2-mini-refs-c64-r4.bin")));
        if let Err(e) = self_test_cpu(&cfg.model, df2, zha) {
            eprintln!("SELF-TEST FAILED: {}", e);
            std::process::exit(1);
        }
        return;
    }
    if cfg.self_test_cuda {
        let df2 = cfg.run_opts.draft_model.as_deref().unwrap_or(Path::new(r"D:\models\inkling-unbound\inkling-dflash2-q4.pack"));
        let zha = cfg.zha.as_deref().unwrap_or(Path::new(r"D:\PolyStrata-v3\terminal\data\zha\inkling-2-mini-refs-c64-r4.bin"));
        if let Err(e) = self_test_cuda(&cfg.model, df2, zha) {
            eprintln!("CUDA SELF-TEST FAILED: {}", e);
            std::process::exit(1);
        }
        return;
    }

    let eng = match engine::InklingEngine::new(&cfg.model, cfg.zha.as_deref(), cfg.run_opts) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("ENGINE INIT FAILED: {}", e);
            std::process::exit(1);
        }
    };
    let tok = match tok::Tokenizer::from_gguf(&eng.gguf) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("TOKENIZER INIT FAILED: {}", e);
            std::process::exit(1);
        }
    };

    if cfg.serve {
        let model_id = cfg
            .model
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("inkling-2-mini")
            .to_string();
        let started_unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let state = Arc::new(Mutex::new(server::ServerState {
            engine: eng,
            tok,
            model_id,
            started_unix,
            req_counter: 0,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
        }));
        if let Err(e) = server::serve_http(&cfg.host, cfg.port, &cfg.api_key, state) {
            eprintln!("SERVER ERROR: {}", e);
            std::process::exit(1);
        }
        return;
    }

    let mut eng = eng;
    let mut use_parser = false;
    let prompt_ids = if let Some(ref ids) = cfg.tokens {
        ids.clone()
    } else if let Some(ref p) = cfg.prompt {
        if cfg.raw_prompt {
            tok.encode(p, true).unwrap()
        } else {
            use_parser = true;
            let mut msgs = Vec::new();
            if let Some(ref sys) = cfg.system {
                msgs.push(json::Val::Obj(vec![
                    ("role".to_string(), json::Val::Str("system".to_string())),
                    ("content".to_string(), json::Val::Str(sys.clone())),
                ]));
            }
            msgs.push(json::Val::Obj(vec![
                ("role".to_string(), json::Val::Str("user".to_string())),
                ("content".to_string(), json::Val::Str(p.clone())),
            ]));
            let chat = tok::render_inkling2_chat(&msgs, None, Some(&cfg.reasoning_effort), cfg.enable_thinking);
            tok.encode(&chat, true).unwrap()
        }
    } else if cfg.smoke {
        let msg = json::Val::Obj(vec![
            ("role".to_string(), json::Val::Str("user".to_string())),
            ("content".to_string(), json::Val::Str("What is 17 * 23? Reply with just the number.".to_string())),
        ]);
        let chat = tok::render_inkling2_chat(&[msg], None, None, false);
        tok.encode(&chat, true).unwrap()
    } else {
        server::print_usage();
        return;
    };

    if cfg.show_tokens || cfg.smoke {
        println!("Prompt tokens ({}): {:?}", prompt_ids.len(), &prompt_ids);
    }
    let mut u8s = server::Utf8Stream::new();
    let mut parser = tok::InklingStreamParser::new(!cfg.enable_thinking);
    let mut in_think = false;
    let mut out_handle = std::io::stdout();
    let mut raw_pieces = String::new();
    let tok_ref = &tok;
    let res = eng.generate_tokens(&prompt_ids, cfg.max_new, cfg.temp, cfg.top_k, cfg.top_p, cfg.seed, &[], |id| {
        let s = u8s.push_bytes(&tok_ref.token_bytes(id));
        if cfg.smoke || !use_parser {
            raw_pieces.push_str(&s);
            if !cfg.smoke && !cfg.quiet {
                let _ = write!(out_handle, "{}", s);
                let _ = out_handle.flush();
            }
            return true;
        }
        let d = parser.feed(&s, false);
        if !cfg.quiet {
            if !d.reasoning.is_empty() {
                if !in_think {
                    in_think = true;
                    let _ = write!(out_handle, "<think>");
                }
                let _ = write!(out_handle, "{}", d.reasoning);
            }
            if !d.content.is_empty() {
                if in_think {
                    in_think = false;
                    let _ = writeln!(out_handle, "</think>");
                }
                let _ = write!(out_handle, "{}", d.content);
            }
            let _ = out_handle.flush();
        }
        true
    });
    match res {
        Ok((gen_ids, reused, pf_ms, dec_ms, sd, sa)) => {
            if use_parser && !cfg.smoke {
                let tail = u8s.finish();
                let d = parser.feed(&tail, true);
                if !cfg.quiet {
                    if !d.reasoning.is_empty() {
                        if !in_think {
                            in_think = true;
                            let _ = write!(out_handle, "<think>");
                        }
                        let _ = write!(out_handle, "{}", d.reasoning);
                    }
                    if in_think {
                        let _ = writeln!(out_handle, "</think>");
                    }
                    if !d.content.is_empty() {
                        let _ = write!(out_handle, "{}", d.content);
                    }
                    let _ = writeln!(out_handle);
                    let _ = out_handle.flush();
                }
            } else if !cfg.smoke && !cfg.quiet {
                let _ = writeln!(out_handle, "{}", u8s.finish());
            }
            let tps = if dec_ms > 0.0 { gen_ids.len() as f64 / (dec_ms / 1000.0) } else { 0.0 };
            if cfg.smoke {
                println!("Prefill in {:.1} ms (reused={})", pf_ms, reused);
                if sd > 0 {
                    println!(
                        "DFlash2 spec: accepted {}/{} ({:.2}%), mean accept={:.2}",
                        sa,
                        sd,
                        100.0 * sa as f64 / sd as f64,
                        1.0 + sa as f64 / eng.df2.as_ref().map(|d| d.total_rounds.max(1)).unwrap_or(1) as f64
                    );
                }
                println!("Generated {} ids in {:.1} ms ({:.2} tok/s): {:?}", gen_ids.len(), dec_ms, tps, gen_ids);
                println!("Decoded: {:?}", tok.decode(&gen_ids));
            } else {
                eprintln!(
                    "\n[strata8gb] prompt={} (reused={}) prefill={:.1}ms | gen={} decode={:.1}ms ({:.2} tok/s) | swaps={}{}",
                    prompt_ids.len(),
                    reused,
                    pf_ms,
                    gen_ids.len(),
                    dec_ms,
                    tps,
                    eng.moe.total_swaps,
                    if sd > 0 {
                        format!(" | dflash2={}/{} ({:.1}%)", sa, sd, 100.0 * sa as f64 / sd as f64)
                    } else {
                        String::new()
                    }
                );
            }
            if eng.opts.profile {
                eng.print_profile();
            }
            if eng.opts.parity_dump {
                let csv: Vec<String> = gen_ids.iter().map(|x| x.to_string()).collect();
                eprintln!("PARITY_IDS ({}): {}", gen_ids.len(), csv.join(","));
                if let Some(ref d) = eng.df2 {
                    eprintln!("DF2_PARITY: theta={} window={} drafts={} accepted={} rounds={}", d.theta, d.window, d.total_drafts, d.total_accepted, d.total_rounds);
                }
            }
        }
        Err(e) => {
            eprintln!("GENERATION ERROR: {}", e);
            std::process::exit(1);
        }
    }
}

