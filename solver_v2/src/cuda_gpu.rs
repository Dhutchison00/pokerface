//! Zero-dependency native CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) backend for
//! GPU-accelerated `TurnValueNet` inference and exact 48-river Flop checkdown sweeps.
//!
//! Embeds portable `compute_75` PTX compiled from `solver_v2/cuda/turn_net_kernels.cu` so:
//!   - `Cargo.toml` stays 100% zero-dependency and builds without any CUDA SDK installed.
//!   - At runtime, the host NVIDIA driver JIT-compiles PTX natively for Turing / Ampere / Ada /
//!     Hopper / Blackwell (`sm_120`) GPUs.
//!   - If no NVIDIA GPU is available (or `SOLVER_V2_CPU_ONLY=1`), returns `None` and `solver_v2`
//!     transparently falls back to AVX2+FMA CPU execution.

use std::ffi::{c_void, CString};
use std::sync::{Mutex, OnceLock};

const KERNELS_PTX: &[u8] = include_bytes!("../cuda/turn_net_kernels.ptx");

type CuResult = i32;
type CuDevice = i32;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuStream = *mut c_void;
type CuDevicePtr = u64;

const CUDA_SUCCESS: CuResult = 0;
const CU_STREAM_NON_BLOCKING: u32 = 1;

// Dynamic OS loader (`LoadLibraryA`/`GetProcAddress` on Windows, `dlopen`/`dlsym` on Unix).
#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(lpLibFileName: *const i8) -> *mut c_void;
    fn GetProcAddress(hModule: *mut c_void, lpProcName: *const i8) -> *mut c_void;
}

#[cfg(unix)]
#[link(name = "dl")]
extern "C" {
    fn dlopen(filename: *const i8, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const i8) -> *mut c_void;
}

unsafe fn load_cuda_library() -> Option<*mut c_void> {
    #[cfg(windows)]
    {
        let name = b"nvcuda.dll\0";
        let h = LoadLibraryA(name.as_ptr() as *const i8);
        if h.is_null() { None } else { Some(h) }
    }
    #[cfg(unix)]
    {
        for cand in [b"libcuda.so.1\0".as_slice(), b"libcuda.so\0".as_slice()] {
            // RTLD_NOW | RTLD_LOCAL = 2
            let h = dlopen(cand.as_ptr() as *const i8, 2);
            if !h.is_null() {
                return Some(h);
            }
        }
        None
    }
    #[cfg(not(any(windows, unix)))]
    {
        None
    }
}

unsafe fn load_sym(lib: *mut c_void, name: &[u8]) -> Option<*mut c_void> {
    #[cfg(windows)]
    {
        let p = GetProcAddress(lib, name.as_ptr() as *const i8);
        if p.is_null() { None } else { Some(p) }
    }
    #[cfg(unix)]
    {
        let p = dlsym(lib, name.as_ptr() as *const i8);
        if p.is_null() { None } else { Some(p) }
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = (lib, name);
        None
    }
}

struct CudaApi {
    cu_init: unsafe extern "C" fn(u32) -> CuResult,
    cu_device_get: unsafe extern "C" fn(*mut CuDevice, i32) -> CuResult,
    cu_device_get_name: unsafe extern "C" fn(*mut u8, i32, CuDevice) -> CuResult,
    cu_primary_ctx_retain: unsafe extern "C" fn(*mut CuContext, CuDevice) -> CuResult,
    cu_ctx_set_current: unsafe extern "C" fn(CuContext) -> CuResult,
    cu_module_load_data: unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult,
    cu_module_get_func: unsafe extern "C" fn(*mut CuFunction, CuModule, *const i8) -> CuResult,
    cu_stream_create: unsafe extern "C" fn(*mut CuStream, u32) -> CuResult,
    cu_stream_sync: unsafe extern "C" fn(CuStream) -> CuResult,
    cu_mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    cu_memset_d32_async: unsafe extern "C" fn(CuDevicePtr, u32, usize, CuStream) -> CuResult,
    cu_memcpy_htod_async: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult,
    cu_memcpy_dtoh_async: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult,
    cu_launch_kernel: unsafe extern "C" fn(
        CuFunction,
        u32, u32, u32,
        u32, u32, u32,
        u32,
        CuStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
}

unsafe impl Send for CudaApi {}
unsafe impl Sync for CudaApi {}

impl CudaApi {
    unsafe fn load() -> Option<Self> {
        let lib = load_cuda_library()?;
        macro_rules! sym {
            ($name:literal, $ty:ty) => {{
                let p = load_sym(lib, concat!($name, "\0").as_bytes())?;
                std::mem::transmute::<*mut c_void, $ty>(p)
            }};
        }
        Some(Self {
            cu_init: sym!("cuInit", unsafe extern "C" fn(u32) -> CuResult),
            cu_device_get: sym!("cuDeviceGet", unsafe extern "C" fn(*mut CuDevice, i32) -> CuResult),
            cu_device_get_name: sym!("cuDeviceGetName", unsafe extern "C" fn(*mut u8, i32, CuDevice) -> CuResult),
            cu_primary_ctx_retain: sym!("cuDevicePrimaryCtxRetain", unsafe extern "C" fn(*mut CuContext, CuDevice) -> CuResult),
            cu_ctx_set_current: sym!("cuCtxSetCurrent", unsafe extern "C" fn(CuContext) -> CuResult),
            cu_module_load_data: sym!("cuModuleLoadData", unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult),
            cu_module_get_func: sym!("cuModuleGetFunction", unsafe extern "C" fn(*mut CuFunction, CuModule, *const i8) -> CuResult),
            cu_stream_create: sym!("cuStreamCreate", unsafe extern "C" fn(*mut CuStream, u32) -> CuResult),
            cu_stream_sync: sym!("cuStreamSynchronize", unsafe extern "C" fn(CuStream) -> CuResult),
            cu_mem_alloc: sym!("cuMemAlloc_v2", unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult),
            cu_mem_free: sym!("cuMemFree_v2", unsafe extern "C" fn(CuDevicePtr) -> CuResult),
            cu_memset_d32_async: sym!("cuMemsetD32Async", unsafe extern "C" fn(CuDevicePtr, u32, usize, CuStream) -> CuResult),
            cu_memcpy_htod_async: sym!("cuMemcpyHtoDAsync_v2", unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult),
            cu_memcpy_dtoh_async: sym!("cuMemcpyDtoHAsync_v2", unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult),
            cu_launch_kernel: sym!(
                "cuLaunchKernel",
                unsafe extern "C" fn(
                    CuFunction, u32, u32, u32, u32, u32, u32, u32,
                    CuStream, *mut *mut c_void, *mut *mut c_void
                ) -> CuResult
            ),
        })
    }
}

struct CudaRuntime {
    api: CudaApi,
    ctx: CuContext,
    stream: CuStream,
    device_name: String,
    fn_gemm_nt_bias: CuFunction,
    fn_layernorm: CuFunction,
    fn_zero_sum: CuFunction,
    fn_flop_checkdown: CuFunction,
    lock: Mutex<()>,
}

unsafe impl Send for CudaRuntime {}
unsafe impl Sync for CudaRuntime {}

static CUDA_RUNTIME: OnceLock<Option<CudaRuntime>> = OnceLock::new();

fn cpu_only_requested() -> bool {
    match std::env::var("SOLVER_V2_CPU_ONLY") {
        Ok(v) => {
            let s = v.trim().to_ascii_lowercase();
            s == "1" || s == "true" || s == "yes"
        }
        Err(_) => false,
    }
}

fn cuda_runtime() -> Option<&'static CudaRuntime> {
    CUDA_RUNTIME
        .get_or_init(|| {
            if cpu_only_requested() {
                return None;
            }
            unsafe {
                let api = CudaApi::load()?;
                if (api.cu_init)(0) != CUDA_SUCCESS {
                    return None;
                }
                let mut dev: CuDevice = 0;
                if (api.cu_device_get)(&mut dev, 0) != CUDA_SUCCESS {
                    return None;
                }
                let mut name_buf = [0u8; 256];
                let device_name = if (api.cu_device_get_name)(name_buf.as_mut_ptr(), 256, dev) == CUDA_SUCCESS {
                    let end = name_buf.iter().position(|&b| b == 0).unwrap_or(256);
                    String::from_utf8_lossy(&name_buf[..end]).trim().to_string()
                } else {
                    "NVIDIA GPU".to_string()
                };

                let mut ctx: CuContext = std::ptr::null_mut();
                if (api.cu_primary_ctx_retain)(&mut ctx, dev) != CUDA_SUCCESS || ctx.is_null() {
                    return None;
                }
                if (api.cu_ctx_set_current)(ctx) != CUDA_SUCCESS {
                    return None;
                }

                // Ensure NUL-terminated PTX image for cuModuleLoadData.
                let mut ptx_nul = Vec::with_capacity(KERNELS_PTX.len() + 1);
                ptx_nul.extend_from_slice(KERNELS_PTX);
                ptx_nul.push(0);

                let mut module: CuModule = std::ptr::null_mut();
                if (api.cu_module_load_data)(&mut module, ptx_nul.as_ptr() as *const c_void) != CUDA_SUCCESS {
                    return None;
                }

                let get_fn = |name: &str| -> Option<CuFunction> {
                    let cstr = CString::new(name).ok()?;
                    let mut f: CuFunction = std::ptr::null_mut();
                    if (api.cu_module_get_func)(&mut f, module, cstr.as_ptr()) != CUDA_SUCCESS || f.is_null() {
                        None
                    } else {
                        Some(f)
                    }
                };
                let fn_gemm_nt_bias = get_fn("gemm_nt_bias_kernel")?;
                let fn_layernorm = get_fn("layernorm_kernel")?;
                let fn_zero_sum = get_fn("zero_sum_project_kernel")?;
                let fn_flop_checkdown = get_fn("flop_checkdown_kernel")?;

                let mut stream: CuStream = std::ptr::null_mut();
                if (api.cu_stream_create)(&mut stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS {
                    return None;
                }

                Some(CudaRuntime {
                    api,
                    ctx,
                    stream,
                    device_name,
                    fn_gemm_nt_bias,
                    fn_layernorm,
                    fn_zero_sum,
                    fn_flop_checkdown,
                    lock: Mutex::new(()),
                })
            }
        })
        .as_ref()
}

pub fn cuda_available() -> bool {
    cuda_runtime().is_some()
}

pub fn cuda_device_name() -> Option<String> {
    cuda_runtime().map(|r| r.device_name.clone())
}

struct DeviceBuf {
    ptr: CuDevicePtr,
    bytes: usize,
}

impl DeviceBuf {
    fn empty() -> Self {
        Self { ptr: 0, bytes: 0 }
    }

    unsafe fn alloc(rt: &CudaRuntime, bytes: usize) -> Option<Self> {
        if bytes == 0 {
            return Some(Self::empty());
        }
        let mut ptr: CuDevicePtr = 0;
        if (rt.api.cu_mem_alloc)(&mut ptr, bytes) != CUDA_SUCCESS || ptr == 0 {
            return None;
        }
        Some(Self { ptr, bytes })
    }

    unsafe fn ensure(&mut self, rt: &CudaRuntime, bytes: usize) -> bool {
        if self.bytes >= bytes && (bytes == 0 || self.ptr != 0) {
            return true;
        }
        if self.ptr != 0 {
            let _ = (rt.api.cu_mem_free)(self.ptr);
            self.ptr = 0;
            self.bytes = 0;
        }
        let alloc_bytes = bytes.max(256);
        let mut ptr: CuDevicePtr = 0;
        if (rt.api.cu_mem_alloc)(&mut ptr, alloc_bytes) != CUDA_SUCCESS || ptr == 0 {
            return false;
        }
        self.ptr = ptr;
        self.bytes = alloc_bytes;
        true
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            if let Some(rt) = cuda_runtime() {
                if let Ok(_g) = rt.lock.lock() {
                    unsafe {
                        let _ = (rt.api.cu_ctx_set_current)(rt.ctx);
                        let _ = (rt.api.cu_mem_free)(self.ptr);
                    }
                }
            }
            self.ptr = 0;
            self.bytes = 0;
        }
    }
}

// ============================================================================
// 1. Resident GPU `TurnValueNet` Forward Inference
// ============================================================================

#[derive(Clone, Debug)]
pub struct GpuBlockOffsets {
    pub ln_g: usize,
    pub ln_b: usize,
    pub w1: usize,
    pub b1: usize,
    pub w2: usize,
    pub b2: usize,
}

#[derive(Clone, Debug)]
pub struct GpuNetOffsets {
    pub num_buckets: usize,
    pub hidden_dim: usize,
    pub feat_dim: usize,
    pub out_dim: usize,
    pub in_w: usize,
    pub in_b: usize,
    pub in_ln_g: usize,
    pub in_ln_b: usize,
    pub blocks: Vec<GpuBlockOffsets>,
    pub out_ln_g: usize,
    pub out_ln_b: usize,
    pub out_w: usize,
    pub out_b: usize,
}

struct GpuNetScratch {
    d_x: DeviceBuf,
    d_h: DeviceBuf,
    d_u: DeviceBuf,
    d_z: DeviceBuf,
    d_raw: DeviceBuf,
    d_out_dv: DeviceBuf,
    d_out_rake: DeviceBuf,
}

impl GpuNetScratch {
    fn new() -> Self {
        Self {
            d_x: DeviceBuf::empty(),
            d_h: DeviceBuf::empty(),
            d_u: DeviceBuf::empty(),
            d_z: DeviceBuf::empty(),
            d_raw: DeviceBuf::empty(),
            d_out_dv: DeviceBuf::empty(),
            d_out_rake: DeviceBuf::empty(),
        }
    }
}

pub struct GpuTurnNet {
    off: GpuNetOffsets,
    d_params: DeviceBuf,
    scratch: Mutex<GpuNetScratch>,
}

unsafe impl Send for GpuTurnNet {}
unsafe impl Sync for GpuTurnNet {}

impl GpuTurnNet {
    pub fn try_new(off: GpuNetOffsets, params: &[f32]) -> Option<Self> {
        let rt = cuda_runtime()?;
        let _guard = rt.lock.lock().ok()?;
        unsafe {
            if (rt.api.cu_ctx_set_current)(rt.ctx) != CUDA_SUCCESS {
                return None;
            }
            let bytes = params.len() * std::mem::size_of::<f32>();
            let d_params = DeviceBuf::alloc(rt, bytes)?;
            if (rt.api.cu_memcpy_htod_async)(
                d_params.ptr,
                params.as_ptr() as *const c_void,
                bytes,
                rt.stream,
            ) != CUDA_SUCCESS
            {
                return None;
            }
            if (rt.api.cu_stream_sync)(rt.stream) != CUDA_SUCCESS {
                return None;
            }
            Some(Self {
                off,
                d_params,
                scratch: Mutex::new(GpuNetScratch::new()),
            })
        }
    }

    #[inline]
    fn param_ptr(&self, elem_off: usize) -> CuDevicePtr {
        self.d_params.ptr + (elem_off * std::mem::size_of::<f32>()) as u64
    }

    /// Execute the full `TurnValueNet` forward pass + exact zero-sum/rake conservation projection
    /// on GPU. Returns `true` on success, `false` to fall back to CPU.
    pub fn forward_batch(
        &self,
        x: &[f32],
        batch: usize,
        out_dv: &mut [f32],
        out_rake: &mut [f32],
    ) -> bool {
        if batch == 0 {
            return true;
        }
        let Some(rt) = cuda_runtime() else {
            return false;
        };
        let Ok(_ctx_guard) = rt.lock.lock() else {
            return false;
        };
        let Ok(mut sc) = self.scratch.lock() else {
            return false;
        };

        let b = self.off.num_buckets;
        let d_in = self.off.feat_dim;
        let h_dim = self.off.hidden_dim;
        let o_dim = self.off.out_dim;

        let f32_sz = std::mem::size_of::<f32>();
        let x_bytes = batch * d_in * f32_sz;
        let h_bytes = batch * h_dim * f32_sz;
        let raw_bytes = batch * o_dim * f32_sz;
        let dv_bytes = batch * 2 * b * f32_sz;
        let rake_bytes = batch * f32_sz;

        unsafe {
            if (rt.api.cu_ctx_set_current)(rt.ctx) != CUDA_SUCCESS {
                return false;
            }
            if !sc.d_x.ensure(rt, x_bytes)
                || !sc.d_h.ensure(rt, h_bytes)
                || !sc.d_u.ensure(rt, h_bytes)
                || !sc.d_z.ensure(rt, h_bytes)
                || !sc.d_raw.ensure(rt, raw_bytes)
                || !sc.d_out_dv.ensure(rt, dv_bytes)
                || !sc.d_out_rake.ensure(rt, rake_bytes)
            {
                return false;
            }

            if (rt.api.cu_memcpy_htod_async)(
                sc.d_x.ptr,
                x.as_ptr() as *const c_void,
                x_bytes,
                rt.stream,
            ) != CUDA_SUCCESS
            {
                return false;
            }

            let launch_gemm = |mut a: CuDevicePtr,
                               mut b_ptr: CuDevicePtr,
                               mut bias: CuDevicePtr,
                               mut c: CuDevicePtr,
                               m: usize,
                               n: usize,
                               k: usize,
                               mode: i32|
             -> bool {
                let mut m_i = m as i32;
                let mut n_i = n as i32;
                let mut k_i = k as i32;
                let mut mode_i = mode;
                let mut args: [*mut c_void; 8] = [
                    &mut a as *mut _ as *mut c_void,
                    &mut b_ptr as *mut _ as *mut c_void,
                    &mut bias as *mut _ as *mut c_void,
                    &mut c as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut mode_i as *mut _ as *mut c_void,
                ];
                let gx = ((n + 63) / 64) as u32;
                let gy = ((m + 63) / 64) as u32;
                (rt.api.cu_launch_kernel)(
                    rt.fn_gemm_nt_bias,
                    gx, gy, 1,
                    16, 16, 1,
                    0,
                    rt.stream,
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                ) == CUDA_SUCCESS
            };

            let launch_ln = |mut x_ptr: CuDevicePtr,
                             mut g_ptr: CuDevicePtr,
                             mut b_ptr: CuDevicePtr,
                             mut y_ptr: CuDevicePtr,
                             m: usize,
                             d: usize,
                             apply_silu: i32|
             -> bool {
                let mut m_i = m as i32;
                let mut d_i = d as i32;
                let mut silu_i = apply_silu;
                let mut args: [*mut c_void; 7] = [
                    &mut x_ptr as *mut _ as *mut c_void,
                    &mut g_ptr as *mut _ as *mut c_void,
                    &mut b_ptr as *mut _ as *mut c_void,
                    &mut y_ptr as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut silu_i as *mut _ as *mut c_void,
                ];
                (rt.api.cu_launch_kernel)(
                    rt.fn_layernorm,
                    m as u32, 1, 1,
                    128, 1, 1,
                    0,
                    rt.stream,
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                ) == CUDA_SUCCESS
            };

            // 1. Input Linear + Bias -> LayerNorm + SiLU
            if !launch_gemm(
                sc.d_x.ptr,
                self.param_ptr(self.off.in_w),
                self.param_ptr(self.off.in_b),
                sc.d_u.ptr,
                batch,
                h_dim,
                d_in,
                0,
            ) {
                return false;
            }
            if !launch_ln(
                sc.d_u.ptr,
                self.param_ptr(self.off.in_ln_g),
                self.param_ptr(self.off.in_ln_b),
                sc.d_h.ptr,
                batch,
                h_dim,
                1,
            ) {
                return false;
            }

            // 2. Pre-Norm Residual Blocks
            for blk in &self.off.blocks {
                if !launch_ln(
                    sc.d_h.ptr,
                    self.param_ptr(blk.ln_g),
                    self.param_ptr(blk.ln_b),
                    sc.d_u.ptr,
                    batch,
                    h_dim,
                    0,
                ) {
                    return false;
                }
                if !launch_gemm(
                    sc.d_u.ptr,
                    self.param_ptr(blk.w1),
                    self.param_ptr(blk.b1),
                    sc.d_z.ptr,
                    batch,
                    h_dim,
                    h_dim,
                    1, // fused Bias + SiLU
                ) {
                    return false;
                }
                if !launch_gemm(
                    sc.d_z.ptr,
                    self.param_ptr(blk.w2),
                    self.param_ptr(blk.b2),
                    sc.d_h.ptr,
                    batch,
                    h_dim,
                    h_dim,
                    2, // fused Bias + Residual add directly into d_h
                ) {
                    return false;
                }
            }

            // 3. Output LayerNorm + Linear + Bias
            if !launch_ln(
                sc.d_h.ptr,
                self.param_ptr(self.off.out_ln_g),
                self.param_ptr(self.off.out_ln_b),
                sc.d_u.ptr,
                batch,
                h_dim,
                0,
            ) {
                return false;
            }
            if !launch_gemm(
                sc.d_u.ptr,
                self.param_ptr(self.off.out_w),
                self.param_ptr(self.off.out_b),
                sc.d_raw.ptr,
                batch,
                o_dim,
                h_dim,
                0,
            ) {
                return false;
            }

            // 4. Exact SPR scaling + Analytical Zero-Sum / Rake Conservation Projection
            {
                let mut x_ptr = sc.d_x.ptr;
                let mut raw_ptr = sc.d_raw.ptr;
                let mut dv_ptr = sc.d_out_dv.ptr;
                let mut rake_ptr = sc.d_out_rake.ptr;
                let mut m_i = batch as i32;
                let mut b_i = b as i32;
                let mut din_i = d_in as i32;
                let mut odim_i = o_dim as i32;
                let mut args: [*mut c_void; 8] = [
                    &mut x_ptr as *mut _ as *mut c_void,
                    &mut raw_ptr as *mut _ as *mut c_void,
                    &mut dv_ptr as *mut _ as *mut c_void,
                    &mut rake_ptr as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut din_i as *mut _ as *mut c_void,
                    &mut odim_i as *mut _ as *mut c_void,
                ];
                if (rt.api.cu_launch_kernel)(
                    rt.fn_zero_sum,
                    batch as u32, 1, 1,
                    128, 1, 1,
                    0,
                    rt.stream,
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return false;
                }
            }

            if (rt.api.cu_memcpy_dtoh_async)(
                out_dv.as_mut_ptr() as *mut c_void,
                sc.d_out_dv.ptr,
                dv_bytes,
                rt.stream,
            ) != CUDA_SUCCESS
            {
                return false;
            }
            if (rt.api.cu_memcpy_dtoh_async)(
                out_rake.as_mut_ptr() as *mut c_void,
                sc.d_out_rake.ptr,
                rake_bytes,
                rt.stream,
            ) != CUDA_SUCCESS
            {
                return false;
            }
            (rt.api.cu_stream_sync)(rt.stream) == CUDA_SUCCESS
        }
    }
}

// ============================================================================
// 2. Resident GPU Exact 48-River Flop Checkdown Sweeper
// ============================================================================

struct GpuCheckdownScratch {
    d_r0_pack: DeviceBuf,
    d_r1_pack: DeviceBuf,
    d_acc0: DeviceBuf,
    d_acc1: DeviceBuf,
    r0_host: Vec<f32>,
    r1_host: Vec<f32>,
}

impl GpuCheckdownScratch {
    fn new() -> Self {
        Self {
            d_r0_pack: DeviceBuf::empty(),
            d_r1_pack: DeviceBuf::empty(),
            d_acc0: DeviceBuf::empty(),
            d_acc1: DeviceBuf::empty(),
            r0_host: Vec::new(),
            r1_host: Vec::new(),
        }
    }
}

pub struct GpuFlopCheckdown {
    num_pairs: usize,
    ng: usize,
    n0: usize,
    n1: usize,
    d_entries0: DeviceBuf,
    d_entries1: DeviceBuf,
    d_off0: DeviceBuf,
    d_off1: DeviceBuf,
    d_pair_ga: DeviceBuf,
    d_pair_gb: DeviceBuf,
    scratch: Mutex<GpuCheckdownScratch>,
}

unsafe impl Send for GpuFlopCheckdown {}
unsafe impl Sync for GpuFlopCheckdown {}

impl GpuFlopCheckdown {
    /// Upload all active `(turn, river)` rank-sorted PairTables once per Flop tree.
    /// `entries0` / `entries1` are packed 3 `u32`s per entry: `(score, idx | (same << 16), c1 | (c2 << 8))`.
    pub fn try_new(
        entries0: &[u32],
        entries1: &[u32],
        off0: &[u32],
        off1: &[u32],
        pair_ga: &[i32],
        pair_gb: &[i32],
        ng: usize,
        n0: usize,
        n1: usize,
    ) -> Option<Self> {
        let rt = cuda_runtime()?;
        let num_pairs = pair_ga.len();
        if num_pairs == 0 || ng == 0 || n0 == 0 || n1 == 0 {
            return None;
        }
        let _guard = rt.lock.lock().ok()?;
        unsafe {
            if (rt.api.cu_ctx_set_current)(rt.ctx) != CUDA_SUCCESS {
                return None;
            }
            let upload_u32 = |data: &[u32]| -> Option<DeviceBuf> {
                let bytes = data.len() * std::mem::size_of::<u32>();
                let buf = DeviceBuf::alloc(rt, bytes)?;
                if bytes > 0
                    && (rt.api.cu_memcpy_htod_async)(
                        buf.ptr,
                        data.as_ptr() as *const c_void,
                        bytes,
                        rt.stream,
                    ) != CUDA_SUCCESS
                {
                    return None;
                }
                Some(buf)
            };
            let upload_i32 = |data: &[i32]| -> Option<DeviceBuf> {
                let bytes = data.len() * std::mem::size_of::<i32>();
                let buf = DeviceBuf::alloc(rt, bytes)?;
                if bytes > 0
                    && (rt.api.cu_memcpy_htod_async)(
                        buf.ptr,
                        data.as_ptr() as *const c_void,
                        bytes,
                        rt.stream,
                    ) != CUDA_SUCCESS
                {
                    return None;
                }
                Some(buf)
            };

            let d_entries0 = upload_u32(entries0)?;
            let d_entries1 = upload_u32(entries1)?;
            let d_off0 = upload_u32(off0)?;
            let d_off1 = upload_u32(off1)?;
            let d_pair_ga = upload_i32(pair_ga)?;
            let d_pair_gb = upload_i32(pair_gb)?;
            if (rt.api.cu_stream_sync)(rt.stream) != CUDA_SUCCESS {
                return None;
            }
            Some(Self {
                num_pairs,
                ng,
                n0,
                n1,
                d_entries0,
                d_entries1,
                d_off0,
                d_off1,
                d_pair_ga,
                d_pair_gb,
                scratch: Mutex::new(GpuCheckdownScratch::new()),
            })
        }
    }

    /// Compute exact 48-river checkdown sums for all `ng` canonical Turn groups and all `n_act`
    /// active leaves simultaneously.
    ///
    /// Inputs: `r0_slices[ai]` (len `n0`) and `r1_slices[ai]` (len `n1`) for `ai in 0..n_act`.
    /// Outputs: `acc0_out[(g * n0 + i) * n_act + ai]` and `acc1_out[(g * n1 + j) * n_act + ai]`
    /// in fixed-point `u64` scaled by `2^32` (order-independent hardware `atomicAdd`).
    pub fn eval_leaves(
        &self,
        r0_slices: &[&[f32]],
        r1_slices: &[&[f32]],
        acc0_out: &mut [u64],
        acc1_out: &mut [u64],
    ) -> bool {
        let n_act = r0_slices.len();
        if n_act == 0 {
            return true;
        }
        debug_assert_eq!(r1_slices.len(), n_act);
        let acc0_len = self.ng * self.n0 * n_act;
        let acc1_len = self.ng * self.n1 * n_act;
        debug_assert_eq!(acc0_out.len(), acc0_len);
        debug_assert_eq!(acc1_out.len(), acc1_len);

        let Some(rt) = cuda_runtime() else {
            return false;
        };
        let Ok(_ctx_guard) = rt.lock.lock() else {
            return false;
        };
        let Ok(mut sc) = self.scratch.lock() else {
            return false;
        };

        // Pack reaches into coalesced `[combo][leaf]` layout on host.
        let r0_len = self.n0 * n_act;
        let r1_len = self.n1 * n_act;
        if sc.r0_host.len() < r0_len {
            sc.r0_host.resize(r0_len, 0.0);
        }
        if sc.r1_host.len() < r1_len {
            sc.r1_host.resize(r1_len, 0.0);
        }
        for i in 0..self.n0 {
            let base = i * n_act;
            for ai in 0..n_act {
                sc.r0_host[base + ai] = r0_slices[ai][i];
            }
        }
        for j in 0..self.n1 {
            let base = j * n_act;
            for ai in 0..n_act {
                sc.r1_host[base + ai] = r1_slices[ai][j];
            }
        }

        let f32_sz = std::mem::size_of::<f32>();
        let f64_sz = std::mem::size_of::<f64>();
        let r0_bytes = r0_len * f32_sz;
        let r1_bytes = r1_len * f32_sz;
        let acc0_bytes = acc0_len * f64_sz;
        let acc1_bytes = acc1_len * f64_sz;

        unsafe {
            if (rt.api.cu_ctx_set_current)(rt.ctx) != CUDA_SUCCESS {
                return false;
            }
            if !sc.d_r0_pack.ensure(rt, r0_bytes)
                || !sc.d_r1_pack.ensure(rt, r1_bytes)
                || !sc.d_acc0.ensure(rt, acc0_bytes)
                || !sc.d_acc1.ensure(rt, acc1_bytes)
            {
                return false;
            }

            if (rt.api.cu_memcpy_htod_async)(
                sc.d_r0_pack.ptr,
                sc.r0_host.as_ptr() as *const c_void,
                r0_bytes,
                rt.stream,
            ) != CUDA_SUCCESS
                || (rt.api.cu_memcpy_htod_async)(
                    sc.d_r1_pack.ptr,
                    sc.r1_host.as_ptr() as *const c_void,
                    r1_bytes,
                    rt.stream,
                ) != CUDA_SUCCESS
                || (rt.api.cu_memset_d32_async)(sc.d_acc0.ptr, 0, acc0_len * 2, rt.stream) != CUDA_SUCCESS
                || (rt.api.cu_memset_d32_async)(sc.d_acc1.ptr, 0, acc1_len * 2, rt.stream) != CUDA_SUCCESS
            {
                return false;
            }

            let mut e0 = self.d_entries0.ptr;
            let mut e1 = self.d_entries1.ptr;
            let mut o0 = self.d_off0.ptr;
            let mut o1 = self.d_off1.ptr;
            let mut pga = self.d_pair_ga.ptr;
            let mut pgb = self.d_pair_gb.ptr;
            let mut r0p = sc.d_r0_pack.ptr;
            let mut r1p = sc.d_r1_pack.ptr;
            let mut a0 = sc.d_acc0.ptr;
            let mut a1 = sc.d_acc1.ptr;
            let mut np_i = self.num_pairs as i32;
            let mut n0_i = self.n0 as i32;
            let mut n1_i = self.n1 as i32;
            let mut nact_i = n_act as i32;

            let mut args: [*mut c_void; 14] = [
                &mut e0 as *mut _ as *mut c_void,
                &mut e1 as *mut _ as *mut c_void,
                &mut o0 as *mut _ as *mut c_void,
                &mut o1 as *mut _ as *mut c_void,
                &mut pga as *mut _ as *mut c_void,
                &mut pgb as *mut _ as *mut c_void,
                &mut r0p as *mut _ as *mut c_void,
                &mut r1p as *mut _ as *mut c_void,
                &mut a0 as *mut _ as *mut c_void,
                &mut a1 as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
                &mut n0_i as *mut _ as *mut c_void,
                &mut n1_i as *mut _ as *mut c_void,
                &mut nact_i as *mut _ as *mut c_void,
            ];

            let gy = ((n_act + 15) / 16) as u32;
            if (rt.api.cu_launch_kernel)(
                rt.fn_flop_checkdown,
                self.num_pairs as u32,
                gy,
                1,
                16,
                1,
                1,
                0,
                rt.stream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                return false;
            }

            if (rt.api.cu_memcpy_dtoh_async)(
                acc0_out.as_mut_ptr() as *mut c_void,
                sc.d_acc0.ptr,
                acc0_bytes,
                rt.stream,
            ) != CUDA_SUCCESS
                || (rt.api.cu_memcpy_dtoh_async)(
                    acc1_out.as_mut_ptr() as *mut c_void,
                    sc.d_acc1.ptr,
                    acc1_bytes,
                    rt.stream,
                ) != CUDA_SUCCESS
            {
                return false;
            }

            (rt.api.cu_stream_sync)(rt.stream) == CUDA_SUCCESS
        }
    }
}
