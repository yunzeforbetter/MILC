//! 后台任务的进度、取消与日志，供界面线程轮询。

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

mod presets;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(u8)]
pub enum Speed {
    Fast,
    Balanced,
    High,
    #[default]
    Max,
}

impl Speed {
    pub const ALL: [Self; 4] = [Self::Fast, Self::Balanced, Self::High, Self::Max];
    pub fn label(self) -> &'static str {
        match self {
            Self::Fast => "极速",
            Self::Balanced => "均衡",
            Self::High => "高压缩",
            Self::Max => "极限",
        }
    }
    pub fn quick(self) -> bool {
        matches!(self, Self::Fast | Self::Balanced)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum LossyCodec { #[default] Webp, Auto, Avif, Jxl }

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum WebpMethod { #[default] Thorough, Fast, Auto }

/// Extra maximum-preset candidate. Discriminants also distinguish resumable jobs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum PacketMode {
    #[default]
    Off,
    Shared,
    Tree,
    Joint,
    Auto,
}

/// Cumulative texture-model candidates in the maximum lossless preset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum TextureMode {
    #[default]
    Off,
    Dictionary,
    Nonlocal,
    Deep,
    Auto,
    Pretrained,
    Distribution,
    Atlas,
    Conditional,
}

/// Optional device implementation. Distances are symmetric row-major L1 scores.
/// Only the order of the search may depend on them, never reconstructed bytes.
pub trait BatchMatcher: Send + Sync {
    fn distances(&self, features: &[[u8; 432]]) -> Result<Vec<u32>, String>;

    /// Optional frozen prior. Outputs MUST match the reference integer model
    /// exactly. Leave unsupported on distance-only backends.
    fn infer(&self, _features: &[[i8; 16]]) -> Result<Vec<[i8; 2]>, String> {
        Err("当前设备不支持离线推理".into())
    }
    /// Optional experimental interleaved rANS encoder. Unlike the
    /// compression path, explicit device benchmarks report failures.
    fn rans(&self, _events: &[crate::rans::Event]) -> Result<Vec<u8>, String> {
        Err("该设备不支持并行 rANS".into())
    }
    /// Build the shared causal colour-state histogram. Each packed event is
    /// `(plane << 24) | (green_q << 16) | (chroma_q << 8) | bit` and the
    /// returned table has 4*16*16*2 bins. Implementations must match the
    /// scalar reference exactly.
    fn color_table(&self, _events: &[u32]) -> Result<Vec<u32>, String> {
        Err("该设备不支持并行颜色概率表".into())
    }
}

#[derive(Default)]
pub struct Job {
    cancel: AtomicBool,
    /// A hard archive-size search may relax the visual guard so the binary
    /// quality search can still reach its requested byte budget.
    lossy_budget: AtomicBool,
    skip_patterns: bool,
    pub speed: Speed,
    /// Zero selects automatic sizing.
    pub memory_mib: usize,
    pub block_mib: usize,
    pub no_resume: bool,
    /// Optional byte-exact shared candidates for balanced and maximum effort.
    pub shared_bases: bool,
    /// Exact coordinate-gradient replay for eligible RGBA16 PNGs. Requires a matching reader.
    pub gradient_replay: bool,
    /// Allow the file maximum preset to choose one search strategy per block.
    pub adaptive: bool,
    /// Reproduce the original pixel maximum model when decode latency matters.
    pub classic_pixel: bool,
    pub jpeg_xl: bool,
    pub min_s2: Option<u8>,
    /// Optional hard byte cap, mutually exclusive with the percent budget.
    pub target_bytes: Option<u64>,
    /// Maximum absolute change to one alpha sample in lossy mode.
    pub alpha_error: u8,
    pub context_mix: bool,
    pub wavelet: bool,
    /// Extra causal subband probability stream for the maximum preset.
    pub local_bands: bool,
    pub packet_mode: PacketMode,
    pub texture_mode: TextureMode,
    /// Compare additional source DEFLATE profiles in the file maximum preset.
    pub deflate_replay: bool,
    pub lossy_codec: LossyCodec,
    /// Additional region-aware candidates in fixed-quality lossy mode.
    pub local_quality: bool,
    /// Use at most two internal WebP rate probes, skipping input shaping.
    pub local_fast: bool,
    /// Compare a block-wide colour and opacity dictionary with ordinary frames.
    pub shared_textures: bool,
    /// Recode selected textures with cross-image RGB patches and exact corrections.
    pub rgb_textures: bool,
    /// Also compare a complete original RGBA dictionary before lossy transforms.
    pub source_textures: bool,
    /// Try the detailed residual predictor for balanced pixel and byte archives.
    pub detail_pixels: bool,
    /// Pilot the two predictors and trial a per-image switch on mixed shards.
    pub detail_fast: bool,
    /// Search native codecs against the accepted WebP reconstruction.
    pub photo_rd: bool,
    /// Shorten only the AVIF sweeps, never the decoded-image checks.
    pub photo_fast: bool,
    /// Opt in to slower AVIF and JPEG XL comparisons against the full search.
    pub photo_max: bool,
    /// Allocate a bounded perceptual error budget across a lossy block.
    pub joint_rd: bool,
    pub webp_method: WebpMethod,
    pub matcher: Option<Box<dyn BatchMatcher>>,
    // Automatic jobs stop probing an unsupported device for the rest of the job.
    auto_device: bool,
    /// Cap the second, single-stream trial to tiny file-lossless PNG groups.
    pub(crate) small_png_trial: bool,
    device_failed: AtomicBool,
    block: Mutex<String>,
    done: AtomicU64,
    total: AtomicU64,
    stage: Mutex<String>,
    logs: Mutex<Vec<String>>,
}

impl Job {
    pub(crate) fn uses_bands(&self) -> bool {
        self.local_bands || self.packet_mode != PacketMode::Off || self.texture_mode != TextureMode::Off
    }

    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_patterns(&mut self, on: bool) {
        self.skip_patterns = !on;
    }

    pub(crate) fn patterns(&self) -> bool {
        !self.skip_patterns
    }

    pub(crate) fn block(&self, label: String) {
        *self.block.lock().unwrap() = label;
    }

    /// 进入新阶段，重置进度。
    pub fn begin(&self, stage: &str, total: u64) {
        *self.stage.lock().unwrap() = format!("{}{stage}", self.block.lock().unwrap());
        self.done.store(0, Ordering::SeqCst);
        self.total.store(total.max(1), Ordering::SeqCst);
    }

    pub fn advance(&self, n: u64) {
        self.done.fetch_add(n, Ordering::Relaxed);
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }

    pub(crate) fn set_lossy_budget(&self, enabled: bool) {
        self.lossy_budget.store(enabled, Ordering::SeqCst);
    }

    pub(crate) fn lossy_budget(&self) -> bool {
        self.lossy_budget.load(Ordering::Relaxed)
    }

    /// 已请求取消时返回错误，供处理循环提前退出。
    pub fn check(&self) -> Result<(), String> {
        if self.cancel.load(Ordering::Relaxed) {
            Err("已取消".into())
        } else {
            Ok(())
        }
    }

    pub fn log(&self, line: impl Into<String>) {
        let mut logs = self.logs.lock().unwrap();
        if logs.len() >= 2048 {
            logs.drain(..1024);
        }
        logs.push(line.into());
    }

    pub fn take_logs(&self) -> Vec<String> {
        std::mem::take(&mut *self.logs.lock().unwrap())
    }

    /// 返回 (阶段名, 0~1 进度)。
    pub fn progress(&self) -> (String, f32) {
        let done = self.done.load(Ordering::Relaxed) as f64;
        let total = self.total.load(Ordering::Relaxed) as f64;
        (
            self.stage.lock().unwrap().clone(),
            (done / total).min(1.0) as f32,
        )
    }
}
