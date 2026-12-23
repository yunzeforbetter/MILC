//! Optional CUDA distance search, frozen prior and experimental batched rANS.
#[cfg(all(windows, target_arch = "x86_64"))]
mod prior_ptx;
use crate::job::BatchMatcher;
pub struct Cuda;

impl Cuda {
    /// One lazy, bounded workspace per job. The stateless matcher remains
    /// available to callers that only need a single matrix.
    pub fn batched() -> Box<dyn BatchMatcher> {
        #[cfg(all(windows, target_arch = "x86_64"))]
        return Box::new(win::Batched::default());
        #[cfg(not(all(windows, target_arch = "x86_64")))]
        Box::new(Self)
    }
}

impl BatchMatcher for Cuda {
    fn distances(&self, features: &[[u8; 432]]) -> Result<Vec<u32>, String> {
        #[cfg(all(windows, target_arch = "x86_64"))]
        return win::Batched::default().distances(features);
        #[cfg(not(all(windows, target_arch = "x86_64")))]
        {
            let _ = features;
            Err("CUDA matching requires Windows x64".into())
        }
    }

    fn color_table(&self, events: &[u32]) -> Result<Vec<u32>, String> {
        #[cfg(all(windows, target_arch = "x86_64"))]
        return win::Batched::default().color_table(events);
        #[cfg(not(all(windows, target_arch = "x86_64")))]
        {
            let _ = events;
            Err("CUDA 颜色概率表需要 Windows x64".into())
        }
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
mod win {
    use super::BatchMatcher;
    use libloading::os::windows::Library;
    use std::ffi::{c_void, CString};
    use std::ptr::null_mut;
    type Ptr = *mut c_void;

    // Only the upper triangle scans the descriptors. A warp writes both
    // symmetric distances. All lanes take the same branch before shuffling.
    const PTX: &str = r#"
.version 7.0
.target sm_70
.address_size 64
.visible .entry dist(.param .u64 input, .param .u64 output, .param .u32 width) {
 .reg .pred %p<4>;
 .reg .b32 %r<24>;
 .reg .b64 %rd<8>;
 ld.param.u64 %rd0,[input];
 ld.param.u64 %rd1,[output];
 ld.param.u32 %r0,[width];
 mov.u32 %r1,%ctaid.x;
 mov.u32 %r2,%tid.x;
 mad.lo.u32 %r3,%r1,128,%r2;
 shr.u32 %r4,%r3,5;
 and.b32 %r5,%r3,31;
 div.u32 %r6,%r4,%r0;
 setp.ge.u32 %p0,%r6,%r0;
 @%p0 ret;
 rem.u32 %r7,%r4,%r0;
 setp.gt.u32 %p3,%r6,%r7;
 @%p3 ret;
 mul.lo.u32 %r8,%r6,432;
 mul.lo.u32 %r9,%r7,432;
 mov.u32 %r10,%r5;
 mov.u32 %r11,0;
 loop:
 add.u32 %r12,%r8,%r10;
 add.u32 %r13,%r9,%r10;
 cvt.u64.u32 %rd2,%r12;
 cvt.u64.u32 %rd3,%r13;
 add.u64 %rd2,%rd2,%rd0;
 add.u64 %rd3,%rd3,%rd0;
 ld.global.u8 %r14,[%rd2];
 ld.global.u8 %r15,[%rd3];
 sad.u32 %r11,%r14,%r15,%r11;
 add.u32 %r10,%r10,32;
 setp.lt.u32 %p1,%r10,432;
 @%p1 bra loop;
 shfl.sync.down.b32 %r16,%r11,16,31,0xffffffff;
 add.u32 %r11,%r11,%r16;
 shfl.sync.down.b32 %r16,%r11,8,31,0xffffffff;
 add.u32 %r11,%r11,%r16;
 shfl.sync.down.b32 %r16,%r11,4,31,0xffffffff;
 add.u32 %r11,%r11,%r16;
 shfl.sync.down.b32 %r16,%r11,2,31,0xffffffff;
 add.u32 %r11,%r11,%r16;
 shfl.sync.down.b32 %r16,%r11,1,31,0xffffffff;
 add.u32 %r11,%r11,%r16;
 mul.wide.u32 %rd4,%r4,4;
 add.u64 %rd4,%rd4,%rd1;
 setp.eq.u32 %p2,%r5,0;
 @!%p2 ret;
 st.global.u32 [%rd4],%r11;
 setp.eq.u32 %p3,%r6,%r7;
 @%p3 ret;
 mad.lo.u32 %r17,%r7,%r0,%r6;
 mul.wide.u32 %rd5,%r17,4;
 add.u64 %rd5,%rd5,%rd1;
 st.global.u32 [%rd5],%r11;
 ret;
}
.visible .entry color_hist(.param .u64 input, .param .u64 output, .param .u32 n) {
 .reg .pred %p<2>;
 .reg .b32 %r<12>;
 .reg .b64 %rd<5>;
 ld.param.u64 %rd0,[input];
 ld.param.u64 %rd1,[output];
 ld.param.u32 %r0,[n];
 mov.u32 %r1,%ctaid.x;
 mov.u32 %r2,%tid.x;
 mad.lo.u32 %r3,%r1,128,%r2;
 setp.ge.u32 %p0,%r3,%r0;
 @%p0 ret;
 mul.wide.u32 %rd2,%r3,4;
 add.u64 %rd2,%rd0,%rd2;
 ld.global.u32 %r4,[%rd2];
 shr.u32 %r5,%r4,24;
 and.b32 %r5,%r5,3;
 shr.u32 %r6,%r4,16;
 and.b32 %r6,%r6,15;
 shr.u32 %r7,%r4,8;
 and.b32 %r7,%r7,15;
 and.b32 %r8,%r4,1;
 shl.b32 %r9,%r5,8;
 shl.b32 %r10,%r6,4;
 add.u32 %r9,%r9,%r10;
 add.u32 %r9,%r9,%r7;
 shl.b32 %r9,%r9,1;
 add.u32 %r9,%r9,%r8;
 mul.wide.u32 %rd3,%r9,4;
 add.u64 %rd3,%rd1,%rd3;
 atom.global.add.u32 %r11,[%rd3],1;
 ret;
}
"#;

    #[derive(Default)]
    pub(super) struct Batched(std::sync::Mutex<Option<Workspace>>);

    struct Workspace {
        lib: Library,
        ctx: Ptr,
        fun: Ptr,
        color: Ptr,
        prior: Ptr,
        entropy: Ptr,
        ans_input: u64,
        ans_output: u64,
        input: u64,
        output: u64,
        color_input: u64,
        color_output: u64,
        destroy: unsafe extern "system" fn(Ptr) -> i32,
    }

    // SAFETY: handles are used only under the job mutex. The private driver
    // context is detached before handing the workspace to another thread.
    unsafe impl Send for Workspace {}
    impl Drop for Workspace {
        fn drop(&mut self) {
            // The private context owns both allocations and the module.
            unsafe {
                (self.destroy)(self.ctx);
            }
        }
    }
    fn check(rc: i32) -> Result<(), String> {
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("CUDA error {rc}"))
        }
    }

    macro_rules! symbol {
        ($lib:expr, $name:ident, $($t:ty),*) => {
            *$lib.get::<unsafe extern "system" fn($($t),*)->i32>(
                concat!(stringify!($name),"\0").as_bytes()).map_err(|e|e.to_string())?
        }
    }

    enum Task<'a> {
        Distance(&'a [[u8; 432]], &'a mut [u32]),
        Prior(&'a [[i8; 16]], &'a mut [[i8; 2]]),
        Entropy(&'a [crate::rans::Event], &'a mut [u8]),
        ColorTable(&'a [u32], &'a mut [u32]),
    }

    impl Workspace {
        fn new() -> Result<Self, String> {
            let ptx = CString::new(PTX).unwrap();
            // SAFETY: restricted to System32. All pointers belong to this
            // library. A failing constructor drops the partially built owner.
            unsafe {
                let lib =
                    Library::load_with_flags("nvcuda.dll", 0x800).map_err(|e| e.to_string())?;
                let init = symbol!(lib, cuInit, u32);
                let device = symbol!(lib, cuDeviceGet, *mut i32, i32);
                let create = symbol!(lib, cuCtxCreate_v2, *mut Ptr, u32, i32);
                let destroy = symbol!(lib, cuCtxDestroy_v2, Ptr);
                let module = symbol!(lib, cuModuleLoadData, *mut Ptr, Ptr);
                let func = symbol!(lib, cuModuleGetFunction, *mut Ptr, Ptr, *const u8);
                let alloc = symbol!(lib, cuMemAlloc_v2, *mut u64, usize);

                let pop = symbol!(lib, cuCtxPopCurrent_v2, *mut Ptr);
                let mut dev = 0;
                let mut ctx = null_mut();
                check(init(0))?;
                check(device(&mut dev, 0))?;
                check(create(&mut ctx, 0, dev))?;
                let mut state = Self {
                    lib,
                    ctx,
                    fun: null_mut(),
                    color: null_mut(),
                    prior: null_mut(),
                    entropy: null_mut(),
                    ans_input: 0,
                    ans_output: 0,
                    input: 0,
                    output: 0,
                    color_input: 0,
                    color_output: 0,
                    destroy,
                };
                let mut m = null_mut();
                check(module(&mut m, ptx.as_ptr() as Ptr))?;
                check(func(&mut state.fun, m, b"dist\0".as_ptr()))?;
                check(func(&mut state.color, m, b"color_hist\0".as_ptr()))?;
                check(alloc(&mut state.input, 512 * 432))?;
                check(alloc(&mut state.output, 512 * 512 * 4))?;
                check(alloc(&mut state.color_input, 4 * 1024 * 1024))?;
                check(alloc(&mut state.color_output, 4 * 2048))?;
                check(pop(&mut ctx))?;
                Ok(state)
            }
        }

        fn run(&mut self, task: Task<'_>) -> Result<(), String> {
            // rANS uses separate lazily allocated buffers. The driver releases
            // every device allocation when the private context is destroyed.
            let entropy = matches!(task, Task::Entropy(..));
            // Check exact lengths and allocation limits before crossing FFI.
            let (src, bytes, dst, result_bytes, mut n, blocks, neural, color) = match task {
                Task::Distance(x, y) => {
                    let n = x.len() as u32;
                    assert!((1..=512).contains(&x.len()) && y.len() == x.len() * x.len());
                    (
                        x.as_ptr().cast::<u8>(),
                        std::mem::size_of_val(x),
                        y.as_mut_ptr().cast::<u8>(),
                        std::mem::size_of_val(y),
                        n,
                        (n * n).div_ceil(4),
                        false,
                        false,
                    )
                }
                Task::Prior(x, y) => {
                    let n = x.len() as u32;
                    assert!((1..=crate::prior::BATCH).contains(&x.len()) && y.len() == x.len());
                    (
                        x.as_ptr().cast::<u8>(),
                        std::mem::size_of_val(x),
                        y.as_mut_ptr().cast::<u8>(),
                        std::mem::size_of_val(y),
                        n,
                        n.div_ceil(128),
                        true,
                        false,
                    )
                }
                Task::Entropy(x, y) => {
                    let count = crate::rans::lanes(x.len())?;
                    assert_eq!(y.len(), count * crate::rans::STRIDE);
                    (
                        x.as_ptr().cast::<u8>(),
                        std::mem::size_of_val(x),
                        y.as_mut_ptr(),
                        y.len(),
                        x.len() as u32,
                        (count as u32).div_ceil(128),
                        false,
                        false,
                    )
                }
                Task::ColorTable(x, y) => {
                    assert!((1..=crate::rans::BATCH).contains(&x.len()) && y.len() == 2048);
                    (
                        x.as_ptr().cast::<u8>(),
                        std::mem::size_of_val(x),
                        y.as_mut_ptr().cast::<u8>(),
                        std::mem::size_of_val(y),
                        x.len() as u32,
                        (x.len() as u32).div_ceil(128),
                        false,
                        true,
                    )
                }
            };
            if entropy {
                assert!(bytes <= 4194304 && result_bytes <= 4096 * 520);
            } else if color {
                assert!(bytes <= 4 * 1024 * 1024 && result_bytes == 4 * 2048);
            } else {
                assert!(bytes <= 512 * 432 && result_bytes <= 512 * 512 * 4);
            }
            // SAFETY: typed input and output slices outlive the synchronous
            // copy. The job mutex keeps the context private until pop.
            unsafe {
                let lib = &self.lib;
                let push = symbol!(lib, cuCtxPushCurrent_v2, Ptr);
                let pop = symbol!(lib, cuCtxPopCurrent_v2, *mut Ptr);
                let upload = symbol!(lib, cuMemcpyHtoD_v2, u64, *const u8, usize);
                let launch = symbol!(
                    lib,
                    cuLaunchKernel,
                    Ptr,
                    u32,
                    u32,
                    u32,
                    u32,
                    u32,
                    u32,
                    u32,
                    Ptr,
                    *mut Ptr,
                    *mut Ptr
                );
                let download = symbol!(lib, cuMemcpyDtoH_v2, *mut u8, u64, usize);

                let (mut a, mut b) = (self.input, self.output);
                check(push(self.ctx))?;
                let result = (|| -> Result<(), String> {
                    if neural && self.prior.is_null() {
                        let module = symbol!(lib, cuModuleLoadData, *mut Ptr, Ptr);
                        let func = symbol!(lib, cuModuleGetFunction, *mut Ptr, Ptr, *const u8);
                        let code = CString::new(super::prior_ptx::kernel()).unwrap();
                        let mut m = null_mut();
                        check(module(&mut m, code.as_ptr() as Ptr))?;
                        check(func(&mut self.prior, m, b"prior\0".as_ptr()))?;
                    }
                    let fun = if entropy {
                        if self.entropy.is_null() {
                            let module = symbol!(lib, cuModuleLoadData, *mut Ptr, Ptr);
                            let func = symbol!(lib, cuModuleGetFunction, *mut Ptr, Ptr, *const u8);
                            let alloc = symbol!(lib, cuMemAlloc_v2, *mut u64, usize);
                            let code = CString::new(include_str!("cuda/rans.ptx")).unwrap();
                            let mut m = null_mut();
                            check(module(&mut m, code.as_ptr() as Ptr))?;
                            check(func(&mut self.entropy, m, b"rans\0".as_ptr()))?;
                            check(alloc(&mut self.ans_input, 4194304))?;
                            check(alloc(&mut self.ans_output, 4096 * 520))?;
                        }
                        a = self.ans_input;
                        b = self.ans_output;
                        // The fixed stride includes padding. Never expose stale device data.
                        let clear = symbol!(lib, cuMemsetD8_v2, u64, u8, usize);
                        check(clear(b, 0, result_bytes))?;
                        self.entropy
                    } else if color {
                        a = self.color_input;
                        b = self.color_output;
                        let clear = symbol!(lib, cuMemsetD8_v2, u64, u8, usize);
                        check(clear(b, 0, result_bytes))?;
                        self.color
                    } else if neural {
                        self.prior
                    } else {
                        self.fun
                    };
                    check(upload(a, src, bytes))?;
                    let mut args = [
                        (&mut a as *mut u64).cast(),
                        (&mut b as *mut u64).cast(),
                        (&mut n as *mut u32).cast(),
                    ];
                    check(launch(
                        fun,
                        blocks,
                        1,
                        1,
                        128,
                        1,
                        1,
                        0,
                        null_mut(),
                        args.as_mut_ptr(),
                        null_mut(),
                    ))?;
                    check(download(dst, b, result_bytes))
                })();

                let mut ctx = null_mut();
                check(pop(&mut ctx))?;
                result?;
            }
            Ok(())
        }
    }

    impl BatchMatcher for Batched {
        fn distances(&self, features: &[[u8; 432]]) -> Result<Vec<u32>, String> {
            if !(1..=512).contains(&features.len()) {
                return Err("CUDA batch size".into());
            }
            let mut dst = vec![0; features.len() * features.len()];
            self.execute(Task::Distance(features, &mut dst))?;
            Ok(dst)
        }

        fn rans(&self, events: &[crate::rans::Event]) -> Result<Vec<u8>, String> {
            let count = crate::rans::lanes(events.len())?;
            let mut dst = vec![0; count * crate::rans::STRIDE];
            self.execute(Task::Entropy(events, &mut dst))?;
            Ok(dst)
        }

        fn infer(&self, features: &[[i8; 16]]) -> Result<Vec<[i8; 2]>, String> {
            if !(1..=crate::prior::BATCH).contains(&features.len()) {
                return Err("CUDA prior batch size".into());
            }
            let mut dst = vec![[0; 2]; features.len()];
            self.execute(Task::Prior(features, &mut dst))?;
            Ok(dst)
        }

        fn color_table(&self, events: &[u32]) -> Result<Vec<u32>, String> {
            if !(1..=crate::rans::BATCH).contains(&events.len()) {
                return Err("CUDA 颜色概率表批量大小".into());
            }
            let mut dst = vec![0u32; 2048];
            self.execute(Task::ColorTable(events, &mut dst))?;
            Ok(dst)
        }
    }
    impl Batched {
        fn execute(&self, task: Task<'_>) -> Result<(), String> {
            let mut state = self.0.lock().map_err(|_| "CUDA workspace unavailable")?;
            if state.is_none() {
                *state = Some(Workspace::new()?);
            }
            let result = state.as_mut().unwrap().run(task);
            if result.is_err() {
                *state = None;
            }
            result
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires an NVIDIA driver and GPU"]
    fn cuda_matches_cpu() {
        let backend = Cuda::batched();
        assert!(backend.distances(&[]).is_err());
        assert!(backend.distances(&[[0; 432]; 513]).is_err());
        for n in [1, 277, 512, 63, 2] {
            std::thread::scope(|s| s.spawn(|| check_matrix(&*backend, n)).join().unwrap());
        }
    }

    #[test]
    #[ignore = "requires an NVIDIA driver and GPU"]
    fn cuda_prior_matches_cpu_and_reuses_workspace() {
        use crate::prior::{infer, BATCH};
        let backend = Cuda::batched();
        let mut state = 1234567u32;
        let mut f: Vec<[i8; 16]> = (0..=BATCH)
            .map(|_| {
                std::array::from_fn(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    (state >> 24) as i8
                })
            })
            .collect();
        f[0] = [-128; 16];
        f[1] = [127; 16];
        f[2] = [0; 16];
        assert!(backend.infer(&[]).is_err());
        assert!(backend.infer(&f).is_err());
        let x = &f[..BATCH];
        let expected: Vec<_> = x.iter().map(infer).collect();
        let start = std::time::Instant::now();
        let actual = backend.infer(x).unwrap();
        eprintln!("prior_first_us={}", start.elapsed().as_micros());
        assert_eq!(actual, expected);
        for n in [1, 2, 3, 127, 128, 129, BATCH - 1, BATCH] {
            check_matrix(&*backend, 25);
            std::thread::scope(|s| {
                s.spawn(|| {
                    assert_eq!(backend.infer(&x[..n]).unwrap(), expected[..n]);
                })
                .join()
                .unwrap()
            });
        }
        for i in 0..21 {
            let start = std::time::Instant::now();
            let cpu: Vec<_> = std::hint::black_box(x).iter().map(infer).collect();
            let cpu_ns = start.elapsed().as_nanos();
            let start = std::time::Instant::now();
            let gpu = backend.infer(x).unwrap();
            let gpu_ns = start.elapsed().as_nanos();
            assert_eq!(gpu, cpu);
            eprintln!("prior_batch={BATCH},i={i},cpu_ns={cpu_ns},gpu_ns={gpu_ns}");
        }
    }

    fn check_matrix(backend: &dyn BatchMatcher, n: usize) {
        let features: Vec<[u8; 432]> = (0..n)
            .map(|i| std::array::from_fn(|j| (i * 37 + j * 41 + i * j) as u8))
            .collect();
        let d = backend.distances(&features).unwrap();
        assert_eq!(d.len(), n * n);
        for (i, &v) in d.iter().enumerate() {
            let a = &features[i / features.len()];
            let b = &features[i % features.len()];
            assert_eq!(
                v,
                a.iter()
                    .zip(b)
                    .map(|(x, y)| x.abs_diff(*y) as u32)
                    .sum::<u32>()
            );
        }
    }
}
