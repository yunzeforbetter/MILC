//! 图形界面：选择目录/文件与压缩档位，后台线程执行压缩或解压并显示进度。
//!
//! 视觉参考 macOS / iOS 的设计语言：浅灰底、白色圆角卡片、克制的投影、单一强调色，
//! 一屏内即可看清"输入 → 方式 → 输出 → 开始"，日志收在折叠区域里不抢注意力。
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

use eframe::egui::{
    self, Align, Align2, Color32, CornerRadius, FontId, Frame, Id, Layout, Margin, Rect, RichText, Sense, Shadow, Stroke, StrokeKind, Vec2,
};
use milc::container::{compress_with_target, decompress, human, max_threads, peek_level, Extracted, Level, Summary};
use milc::job::{Job, Speed, LossyCodec, WebpMethod};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

// ---------------- 设计变量 ----------------
const BG: Color32 = Color32::from_rgb(0xF2, 0xF2, 0xF4);
const CARD: Color32 = Color32::from_rgb(0xFF, 0xFF, 0xFF);
const HAIRLINE: Color32 = Color32::from_rgb(0xDD, 0xDD, 0xE2);
const TEXT: Color32 = Color32::from_rgb(0x1D, 0x1D, 0x1F);
const TEXT_WEAK: Color32 = Color32::from_rgb(0x86, 0x86, 0x8B);
const ACCENT: Color32 = Color32::from_rgb(0x00, 0x7A, 0xFF);
const ACCENT_DIM: Color32 = Color32::from_rgb(0xE8, 0xF1, 0xFF);
const DANGER: Color32 = Color32::from_rgb(0xD7, 0x00, 0x15);
const SEG_BG: Color32 = Color32::from_rgb(0xE7, 0xE7, 0xEA);
const FIELD_BG: Color32 = Color32::from_rgb(0xF7, 0xF7, 0xF9);

fn card_shadow() -> Shadow {
    Shadow {
        offset: [0, 1],
        blur: 14,
        spread: 0,
        color: Color32::from_black_alpha(16),
    }
}

/// 带页面左右留白的卡片。所有卡片都经此处，保证左右边距一致、宽度不溢出。
fn card_row(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    Frame::new()
        .inner_margin(Margin {
            left: 24,
            right: 24,
            top: 0,
            bottom: 0,
        })
        .show(ui, |ui| {
            card().show(ui, |ui| {
                ui.set_width(ui.available_width());
                add(ui);
            });
        });
}

fn plain_row(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    Frame::new()
        .inner_margin(Margin {
            left: 24,
            right: 24,
            top: 0,
            bottom: 0,
        })
        .show(ui, |ui| add(ui));
}

fn card() -> Frame {
    Frame::new()
        .fill(CARD)
        .corner_radius(12)
        .inner_margin(Margin::symmetric(20, 16))
        .shadow(card_shadow())
}

#[derive(PartialEq, Clone, Copy)]
enum Tab {
    Compress,
    Decompress,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CompressionTab {
    Lossless,
    Lossy,
}

enum Outcome {
    Compressed(Summary),
    Extracted(Extracted, PathBuf),
}

struct Running {
    job: Arc<Job>,
    handle: JoinHandle<Result<Outcome, String>>,
}

struct App {
    tab: Tab,
    input: String,
    output: String,
    compression_tab: CompressionTab,
    lossless_level: Level,
    quality: u8,
    use_target: bool,
    target_percent: u8,
    threads: usize,
    verify: bool,
    patterns: bool,
    speed: Speed,
    resume: bool,
    gpu: bool,
    shared_bases: bool,
    adaptive: bool,
    classic_pixel: bool,
    jpeg_xl: bool,
    require_s2: bool,
    use_bytes: bool,
    target_bytes: u64,
    alpha_error: u8,
    min_s2: u8,
    context_mix: bool,
    wavelet: bool,
    local_bands: bool,
    packets: bool,
    deflate_replay: bool,
    textures: bool,
    pretrained: bool,
    atlas: bool,
    lossy_codec: LossyCodec,
    webp_method: WebpMethod,
    local_quality: bool,
    local_fast: bool,
    shared_textures: bool,
    rgb_textures: bool,
    source_textures: bool,
    detail_pixels: bool,
    detail_fast: bool,
    photo_rd: bool,
    photo_fast: bool,
    photo_max: bool,
    joint_rd: bool,
    budget: usize,
    block: usize,
    archive: String,
    out_dir: String,
    archive_level: Option<Level>,
    running: Option<Running>,
    result: Option<Result<Outcome, String>>,
    logs: Vec<String>,
    show_log: bool,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        install_fonts(&cc.egui_ctx);
        apply_style(&cc.egui_ctx);
        App {
            tab: Tab::Compress,
            input: String::new(),
            output: String::new(),
            compression_tab: CompressionTab::Lossless,
            lossless_level: Level::Bytes,
            quality: 80,
            use_target: false,
            target_percent: 30,
            threads: max_threads().min(4),
            verify: true,
            patterns: true,
            speed: Speed::Balanced,
            resume: true,
            gpu: false,
            shared_bases: false,
            adaptive: false,
            classic_pixel: false,
            jpeg_xl: false,
            require_s2: false,
            use_bytes: false,
            target_bytes: 1048576,
            alpha_error: 0,
            min_s2: 75,
            context_mix: false,
            wavelet: false,
            local_bands: false,
            packets: false,
            deflate_replay: false,
            textures: false,
            pretrained: false,
            atlas: false,
            lossy_codec: LossyCodec::Webp,
            webp_method: WebpMethod::Thorough,
            local_quality: false,
            local_fast: false,
            shared_textures: false,
            rgb_textures: false,
            source_textures: false,
            detail_pixels: false,
            detail_fast: false,
            photo_rd: false,
            photo_fast: false,
            photo_max: false,
            joint_rd: false,
            budget: 0,
            block: 128,
            archive: String::new(),
            out_dir: String::new(),
            archive_level: None,
            running: None,
            result: None,
            logs: Vec::new(),
            show_log: false,
        }
    }

    fn set_input(&mut self, p: PathBuf) {
        let out = p.with_extension("imgp");
        self.input = p.display().to_string();
        self.output = out.display().to_string();
    }

    fn set_archive(&mut self, p: PathBuf) {
        self.archive_level = peek_level(&p).ok();
        let stem = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "output".into());
        self.out_dir = p.with_file_name(format!("{stem}_解压")).display().to_string();
        self.archive = p.display().to_string();
    }

    fn compression(&self) -> (Level, Option<u8>) {
        match self.compression_tab {
            CompressionTab::Lossless => (self.lossless_level, None),
            CompressionTab::Lossy => (Level::Lossy(self.quality), (self.use_target && !self.use_bytes).then_some(self.target_percent)),
        }
    }

    fn start(&mut self) {
        let mut job = Job::new();
        let lossless = self.tab == Tab::Compress && self.compression_tab == CompressionTab::Lossless;
        job.set_patterns(lossless && self.patterns);
        job.speed = if lossless { self.speed } else { Speed::Balanced };
        job.no_resume = !self.resume;
        job.shared_bases = lossless && self.lossless_level == Level::Bytes
            && matches!(self.speed, Speed::Balanced | Speed::Max) && self.shared_bases;
        if !lossless {
            job.min_s2 = self.require_s2.then_some(self.min_s2);
            job.target_bytes=(self.use_target && self.use_bytes).then_some(self.target_bytes);
            job.alpha_error=self.alpha_error;
            job.lossy_codec = self.lossy_codec;
            job.webp_method = self.webp_method;
            job.local_quality = self.tab == Tab::Compress && !self.use_target && self.local_quality;
            job.local_fast = job.local_quality && self.local_fast;
            job.shared_textures = self.tab == Tab::Compress && !self.use_target && self.shared_textures;
            job.rgb_textures = job.shared_textures && self.rgb_textures;
            job.photo_rd = self.tab == Tab::Compress && !self.use_target && self.photo_rd
                && milc::NATIVE_CODECS && self.lossy_codec == LossyCodec::Webp;
            job.photo_fast = job.photo_rd && self.photo_fast;
            job.photo_max = job.photo_rd && !self.photo_fast && self.photo_max;
            job.joint_rd = self.tab == Tab::Compress && !self.use_target && self.joint_rd && milc::NATIVE_CODECS;
        }
        job.detail_pixels = self.tab == Tab::Compress && lossless && self.speed == Speed::Balanced
            && matches!(self.lossless_level, Level::Bytes | Level::Pixel) && self.detail_pixels;
        job.detail_fast = job.detail_pixels && self.detail_fast;
        job.source_textures = self.tab == Tab::Compress && self.source_textures
            && ((lossless && self.lossless_level == Level::Pixel) || (!lossless && !self.use_target));
        job.jpeg_xl = self.jpeg_xl && lossless && self.lossless_level == Level::Bytes && self.speed != Speed::Fast;
        job.deflate_replay = lossless && self.lossless_level == Level::Bytes
            && self.speed == Speed::Max && self.deflate_replay;
        job.adaptive = self.adaptive && job.shared_bases && self.speed == Speed::Max;
        if lossless && matches!(self.lossless_level,Level::Bytes|Level::Pixel) && !self.speed.quick() && !job.adaptive {
            job.context_mix = self.context_mix;
            job.wavelet = self.wavelet;
        }
        job.local_bands = (self.local_bands || self.packets || self.textures) && lossless && self.speed == Speed::Max
            && matches!(self.lossless_level, Level::Bytes | Level::Pixel)
            && !(self.lossless_level == Level::Pixel && self.classic_pixel);
        if job.local_bands && self.textures {
            job.texture_mode = if self.atlas {
                milc::job::TextureMode::Atlas
            } else if self.pretrained {
                milc::job::TextureMode::Pretrained
            } else {
                milc::job::TextureMode::Auto
            };
        } else if job.local_bands && self.packets {
            job.packet_mode = milc::job::PacketMode::Auto;
        }
        job.classic_pixel = lossless && self.lossless_level == Level::Pixel && self.speed == Speed::Max && self.classic_pixel;
        if lossless && self.gpu && self.speed != Speed::Fast {
            job.matcher = Some(milc::cuda::Cuda::batched());
        }
        job.memory_mib = self.budget;
        job.block_mib = self.block;
        let job = Arc::new(job);
        let worker_job = Arc::clone(&job);
        self.result = None;
        self.logs.clear();
        let handle = match self.tab {
            Tab::Compress => {
                let (level, target) = self.compression();
                let verify = self.verify;
                let threads = self.threads;
                let (input, output) = (PathBuf::from(&self.input), PathBuf::from(&self.output));
                std::thread::spawn(move || {
                    guarded(|| compress_with_target(&input, &output, level, verify, threads, target, &worker_job).map(Outcome::Compressed))
                })
            }
            Tab::Decompress => {
                let (input, out_dir) = (PathBuf::from(&self.archive), PathBuf::from(&self.out_dir));
                std::thread::spawn(move || guarded(|| decompress(&input, &out_dir, &worker_job).map(|x| Outcome::Extracted(x, out_dir.clone()))))
            }
        };
        self.running = Some(Running { job, handle });
    }

    /// 收集后台日志；任务结束时取回结果。
    fn poll(&mut self) {
        let Some(r) = &self.running else { return };
        self.logs.extend(r.job.take_logs());
        if self.logs.len() > 2048 {
            self.logs.drain(..1024);
        }
        if r.handle.is_finished() {
            let r = self.running.take().unwrap();
            self.logs.extend(r.job.take_logs());
            let result = r.handle.join().unwrap_or_else(|_| Err("后台线程异常退出".into()));
            if let Err(e) = &result {
                self.logs.push(format!("失败：{e}"));
            }
            self.result = Some(result);
        }
    }

    fn can_start(&self) -> bool {
        match self.tab {
            Tab::Compress => !self.input.trim().is_empty() && !self.output.trim().is_empty(),
            Tab::Decompress => !self.archive.trim().is_empty() && !self.out_dir.trim().is_empty(),
        }
    }
}

// ---------------- 组件 ----------------

/// 圆角分段控件，返回是否有切换。
fn segmented<T: Copy + PartialEq>(ui: &mut egui::Ui, id: &str, current: &mut T, choices: [(T, &str); 2], enabled: bool) -> bool {
    const W: f32 = 220.0;
    const H: f32 = 30.0;
    let (rect, _) = ui.allocate_exact_size(Vec2::new(W, H), Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, CornerRadius::same(9), SEG_BG);
    let half = W / 2.0;
    let mut changed = false;
    for (i, (tab, title)) in choices.into_iter().enumerate() {
        let seg = Rect::from_min_size(egui::pos2(rect.left() + half * i as f32, rect.top()), Vec2::new(half, H));
        let resp = ui.interact(seg, Id::new((id, i)), if enabled { Sense::click() } else { Sense::hover() });
        let sel = *current == tab;
        if sel {
            let pill = seg.shrink2(Vec2::new(2.0, 2.0));
            p.rect(
                pill,
                CornerRadius::same(7),
                Color32::from_black_alpha(18),
                Stroke::NONE,
                StrokeKind::Inside,
            );
            p.rect_filled(pill.shrink(1.0), CornerRadius::same(6), CARD);
        }
        let color = if !enabled {
            TEXT_WEAK
        } else if sel {
            TEXT
        } else {
            TEXT_WEAK
        };
        p.text(seg.center(), Align2::CENTER_CENTER, title, FontId::proportional(14.0), color);
        if resp.clicked() && *current != tab {
            *current = tab;
            changed = true;
        }
        if enabled {
            resp.on_hover_cursor(egui::CursorIcon::PointingHand);
        }
    }
    changed
}

/// 单行路径输入框（无边框外观，外包一层浅色圆角底）。
fn path_field(ui: &mut egui::Ui, value: &mut String, hint: &str, width: f32) -> bool {
    Frame::new()
        .fill(FIELD_BG)
        .stroke(Stroke::new(1.0f32, HAIRLINE))
        .corner_radius(8)
        .inner_margin(Margin::symmetric(10, 7))
        .show(ui, |ui| {
            ui.set_width(width - 22.0);
            ui.add(
                egui::TextEdit::singleline(value)
                    .frame(false)
                    .desired_width((width - 22.0).max(80.0))
                    .hint_text(RichText::new(hint).color(TEXT_WEAK))
                    .vertical_align(Align::Center),
            )
            .changed()
        })
        .inner
}

/// 次要按钮（浅灰底）。
fn secondary_button(ui: &mut egui::Ui, text: &str) -> bool {
    let btn = egui::Button::new(RichText::new(text).color(TEXT).size(13.0))
        .fill(Color32::from_rgb(0xEE, 0xEE, 0xF0))
        .corner_radius(8)
        .min_size(Vec2::new(0.0, 30.0));
    ui.add(btn).clicked()
}

/// 主按钮（强调色药丸形）。
fn primary_button(ui: &mut egui::Ui, text: &str, enabled: bool) -> bool {
    let fill = if enabled { ACCENT } else { Color32::from_rgb(0xC9, 0xC9, 0xCE) };
    let btn = egui::Button::new(RichText::new(text).color(Color32::WHITE).size(15.0).strong())
        .fill(fill)
        .corner_radius(10)
        .min_size(Vec2::new(140.0, 38.0));
    ui.add_enabled(enabled, btn).clicked()
}

/// 四张可选卡片横向排列，返回用户选择。
fn level_picker(ui: &mut egui::Ui, current: &mut Level, enabled: bool) {
    const GAP: f32 = 10.0;
    let width = ((ui.available_width() - GAP * 2.0) / 3.0).max(120.0);
    let height = 108.0f32;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = GAP;
        for l in [Level::Bytes, Level::Pixel, Level::Visual] {
            let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, height), if enabled { Sense::click() } else { Sense::hover() });
            let sel = *current == l;
            let hover = enabled && resp.hovered();
            let p = ui.painter_at(rect);
            let fill = if sel {
                ACCENT_DIM
            } else if hover {
                Color32::from_rgb(0xFB, 0xFB, 0xFD)
            } else {
                CARD
            };
            p.rect_filled(rect, CornerRadius::same(10), fill);
            p.rect_stroke(
                rect,
                CornerRadius::same(10),
                Stroke::new(if sel { 2.0f32 } else { 1.0f32 }, if sel { ACCENT } else { HAIRLINE }),
                StrokeKind::Inside,
            );

            let pad = 12.0f32;
            let mut y = rect.top() + pad;
            let title_color = if enabled { TEXT } else { TEXT_WEAK };
            let t = p.layout(l.name().to_string(), FontId::proportional(15.0), title_color, width - pad as f32 * 2.0);
            p.galley(egui::pos2(rect.left() + pad, y), t.clone(), title_color);
            y += t.size().y + 3.0;
            let sub = p.layout(
                l.tagline().to_string(),
                FontId::proportional(12.0),
                if sel { ACCENT } else { TEXT_WEAK },
                width - pad * 2.0,
            );
            p.galley(egui::pos2(rect.left() + pad, y), sub.clone(), TEXT_WEAK);
            y += sub.size().y + 5.0;
            let desc = p.layout(l.describe().to_string(), FontId::proportional(11.5), TEXT_WEAK, width - pad * 2.0);
            p.galley(egui::pos2(rect.left() + pad, y), desc.clone(), TEXT_WEAK);

            if resp.clicked() {
                *current = l;
            }
            if enabled {
                resp.on_hover_cursor(egui::CursorIcon::PointingHand);
            }
        }
    });
}

/// 结果指标块：大数字 + 说明。
fn tile(ui: &mut egui::Ui, value: &str, label: &str, color: Color32) {
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 2.0;
        ui.label(RichText::new(value).size(20.0).strong().color(color));
        ui.label(RichText::new(label).size(11.5).color(TEXT_WEAK));
    });
}

fn kv(ui: &mut egui::Ui, k: &str, v: &str) {
    ui.label(RichText::new(k).size(12.5).color(TEXT_WEAK));
    ui.label(RichText::new(v).size(12.5).color(TEXT));
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll();
        let busy = self.running.is_some();
        if busy {
            ctx.request_repaint_after(Duration::from_millis(100));
        }

        egui::CentralPanel::default().frame(Frame::new().fill(BG)).show(ctx, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                ui.add_space(22.0);
                // 标题行
                plain_row(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 1.0;
                            ui.label(RichText::new("MILC").size(26.0).strong().color(TEXT));
                            ui.label(RichText::new("多图压缩与归档").size(12.5).color(TEXT_WEAK));
                        });
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if segmented(ui, "task", &mut self.tab, [(Tab::Compress, "压缩"), (Tab::Decompress, "解压")], !busy) {
                                self.result = None;
                            }
                        });
                    });
                });
                ui.add_space(18.0);

                match self.tab {
                    Tab::Compress => self.compress_ui(ui),
                    Tab::Decompress => self.decompress_ui(ui),
                }

                // 操作区
                ui.add_space(14.0);
                plain_row(ui, |ui| {
                    ui.horizontal(|ui| {
                        if let Some(r) = &self.running {
                            let (stage, frac) = r.job.progress();
                            ui.vertical(|ui| {
                                ui.label(RichText::new(format!("{stage}  {:.0}%", frac * 100.0_f32)).size(12.5).color(TEXT));
                                ui.add(
                                    egui::ProgressBar::new(frac)
                                        .desired_width(360.0)
                                        .corner_radius(4)
                                        .fill(ACCENT)
                                        .animate(true),
                                );
                            });
                            ui.add_space(8.0);
                            if secondary_button(ui, "取消") {
                                r.job.cancel();
                            }
                        } else {
                            let label = if self.tab == Tab::Compress { "开始压缩" } else { "开始解压" };
                            if primary_button(ui, label, self.can_start()) {
                                self.start();
                            }
                            if !self.can_start() {
                                ui.label(RichText::new("请先选择输入和输出位置").size(12.0).color(TEXT_WEAK));
                            }
                        }
                    });
                });
                ui.add_space(16.0);

                if let Some(Err(e)) = &self.result {
                    plain_row(ui, |ui| {
                        Frame::new()
                            .fill(Color32::from_rgb(0xFD, 0xEC, 0xEE))
                            .corner_radius(10)
                            .inner_margin(Margin::symmetric(14, 10))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.label(RichText::new(format!("失败：{e}")).color(DANGER).size(13.0));
                            });
                    });
                    ui.add_space(12.0);
                }
                self.result_ui(ui);
                self.log_ui(ui);
                ui.add_space(20.0);
            });
        });
    }
}

impl App {
    fn compress_ui(&mut self, ui: &mut egui::Ui) {
        let enabled = self.running.is_none();
        ui.add_space(2.0);
        card_row(ui, |ui| {
            ui.add_enabled_ui(enabled, |ui| {
                ui.label(RichText::new("输入").size(13.0).strong().color(TEXT));
                ui.add_space(6.0);
                let field_w = (ui.available_width() - 240.0).max(160.0);
                ui.horizontal(|ui| {
                    path_field(ui, &mut self.input, "图片目录或单个文件", field_w);
                    if secondary_button(ui, "选择目录…") {
                        if let Some(p) = rfd::FileDialog::new().pick_folder() {
                            self.set_input(p);
                        }
                    }
                    if secondary_button(ui, "选择单个文件…") {
                        if let Some(p) = rfd::FileDialog::new().pick_file() {
                            self.set_input(p);
                        }
                    }
                });
                ui.add_space(14.0);
                ui.label(RichText::new("输出").size(13.0).strong().color(TEXT));
                ui.add_space(6.0);
                let field_w = (ui.available_width() - 130.0).max(160.0);
                ui.horizontal(|ui| {
                    path_field(ui, &mut self.output, "归档文件 .imgp", field_w);
                    if secondary_button(ui, "另存为…") {
                        let mut d = rfd::FileDialog::new().add_filter("MILC 归档", &["imgp"]);
                        if let Some(name) = Path::new(&self.output).file_name() {
                            d = d.set_file_name(name.to_string_lossy());
                        }
                        if let Some(p) = d.save_file() {
                            self.output = p.display().to_string();
                        }
                    }
                });
            });
        });
        ui.add_space(12.0);
        card_row(ui, |ui| {
            if segmented(ui, "compression", &mut self.compression_tab, [
                (CompressionTab::Lossless, "无损压缩"),
                (CompressionTab::Lossy, "有损压缩"),
            ], enabled) {
                self.result = None;
            }
            ui.add_space(10.0);
            ui.add_enabled_ui(enabled, |ui| {
                let lossy = self.compression_tab == CompressionTab::Lossy;
                if lossy {
                    ui.horizontal_wrapped(|ui| {
                        if milc::NATIVE_CODECS {
                            ui.label("照片");
                            for (v, label) in [(LossyCodec::Webp,"WebP"),(LossyCodec::Auto,"自动择优"),(LossyCodec::Avif,"AVIF"),(LossyCodec::Jxl,"JPEG XL")] {
                                ui.selectable_value(&mut self.lossy_codec,v,label).on_hover_text("非 WebP 帧需要 MILC 完整构建解压。透明图回退 WebP。");
                            }
                        }
                        if milc::NATIVE_CODECS {
                            ui.checkbox(&mut self.require_s2,"最低 S2").on_hover_text("逐图检查 SSIMULACRA2。透明图须在黑、深灰、浅灰和白底上全部达标。短边小于 64 像素、总面积超过 2,097,152 像素或设为 100 分时只接受像素完全相同的结果或原件。");
                            if self.require_s2 {ui.add(egui::DragValue::new(&mut self.min_s2).range(0..=100));}
                        }
                        ui.label("WebP 搜索");
                        for (v,label) in [(WebpMethod::Auto,"自动"),(WebpMethod::Fast,"快速"),(WebpMethod::Thorough,"精细")] {
                            ui.selectable_value(&mut self.webp_method,v,label).on_hover_text("自动对小图和透明图用 method 4，其余用 method 6。");
                        }
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.selectable_value(&mut self.use_target, false, "按质量");
                        ui.selectable_value(&mut self.use_target, true, "按目标体积");
                        ui.spacing_mut().slider_width = 220.0;
                        if self.use_target {
                            ui.checkbox(&mut self.use_bytes,"按字节");
                            if self.use_bytes {
                                ui.add(egui::DragValue::new(&mut self.target_bytes).range(1..=u64::MAX).suffix(" B"));
                            } else {
                                ui.add(egui::Slider::new(&mut self.target_percent, 1..=100).suffix("%"));
                            }
                        } else {
                            ui.add(egui::Slider::new(&mut self.quality, 0..=100));
                            ui.checkbox(&mut self.local_quality, "局部感知质量")
                                .on_hover_text("按 16×16 区域调节 WebP 码率。完整搜索同时比较局部预处理，优先保留已获得的画质。");
                            if self.local_quality {
                                ui.checkbox(&mut self.local_fast, "局部快速搜索")
                                    .on_hover_text("仅试最多两次编码器内优化，保留原始质量门槛，跳过额外预处理。适合批量照片。");
                            }
                        }
                    });
                    if !self.use_target {
                        ui.horizontal_wrapped(|ui| {
                            ui.checkbox(&mut self.shared_textures, "共享纹理字典")
                                .on_hover_text("跨图共用颜色帧和透明纹理。只在归档更小时使用，需要新版解压。");
                            ui.add_enabled(self.shared_textures, egui::Checkbox::new(&mut self.rgb_textures, "共享形状与局部 RGB"))
                                .on_hover_text("跨图复用透明轮廓、形状索引、换色表和小图块，合并重复帧头，保持已选画质。命中时需新版解压器。");
                            if milc::NATIVE_CODECS && self.lossy_codec == LossyCodec::Webp {
                                ui.checkbox(&mut self.photo_rd, "照片深度试压")
                                    .on_hover_text("以当前 WebP 输出为基准，对不透明图片试压两种 AVIF 采样。JPEG 原件另试可逆转码。耗时更长，需要完整构建解压。");
                                if self.photo_rd {
                                    if ui.checkbox(&mut self.photo_fast, "照片快速搜索")
                                        .on_hover_text("缩短 AVIF 搜索，最多试压五次，沿用同一组画质检查。可能错过更小的结果。").changed() && self.photo_fast {
                                        self.photo_max = false;
                                    }
                                    if ui.checkbox(&mut self.photo_max, "照片极限搜索")
                                        .on_hover_text("在完整搜索后试压慢速 AVIF 和 JPEG XL，检查局部误差、均方误差与 S2。耗时较长。").changed() && self.photo_max {
                                        self.photo_fast = false;
                                    }
                                }
                            }
                            ui.add_enabled(milc::NATIVE_CODECS, egui::Checkbox::new(&mut self.joint_rd, "图集联合率失真"))
                                .on_hover_text("多试编码候选，逐图检查局部误差和 S2，再按整块的质量预算分配字节。需要完整构建。");
                        });
                    }
                    ui.horizontal_wrapped(|ui|{
                        ui.label("透明度最大误差");
                        ui.add(egui::DragValue::new(&mut self.alpha_error).range(0..=127));
                        ui.label(if self.alpha_error==0 {"0 表示精确保留 Alpha"}else{"允许改变半透明像素，保留全透明与全不透明端点"});
                    });
                    let hint = if self.use_target && self.use_bytes {
                        format!("归档最多 {} 字节，含索引和原样文件。",self.target_bytes)
                    } else if self.use_target {
                        format!("归档最多占原文件总大小的 {}%，自动试压。未达标时会提示可达体积。", self.target_percent)
                    } else {
                        "数值越高，画质通常越好。质量 100 仍为有损压缩。".to_owned()
                    };
                    ui.label(RichText::new(hint).size(12.0).color(TEXT_WEAK));
                } else {
                    level_picker(ui, &mut self.lossless_level, enabled);
                    ui.add_space(10.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label("速度");
                        for s in Speed::ALL {
                            ui.selectable_value(&mut self.speed, s, s.label()).on_hover_text(match s {
                                Speed::Fast => "文件字节档直接压缩原文件。像素档快速预测。",
                                Speed::Balanced => "自适应颜色预测、共享图块和四路 rANS，按实际体积择优",
                                Speed::High => "深度像素模型，减少索引试编",
                                Speed::Max => "完整试编，耗时较长",
                            });
                        }
                    });
                }
                if !lossy && self.speed == Speed::Balanced && matches!(self.lossless_level, Level::Bytes | Level::Pixel) {
                    ui.checkbox(&mut self.detail_pixels, "细节像素预测")
                        .on_hover_text("默认完整比较细节与普通预测。采用新像素流时需要配套解压器。");
                    if self.detail_pixels {
                        ui.checkbox(&mut self.detail_fast, "细节快速选择")
                            .on_hover_text("抽样后可跳过普通整片试压，可能错过更小的包。混合图集额外试压逐图切换，需新版解压。开启共享基础图层时沿用完整比较。");
                    }
                }
                if (lossy && !self.use_target) || (!lossy && self.lossless_level == Level::Pixel) {
                    ui.checkbox(&mut self.source_textures,"原图形状试压")
                        .on_hover_text("小型静态 PNG 图集额外比较原图 RGBA 共享字典。仅在整包更小时采用。未命中仍使用当前档，命中需新版解压器。");
                }
                ui.horizontal_wrapped(|ui| {
                    ui.label("并行上限");
                    ui.add(egui::Slider::new(&mut self.threads, 1..=max_threads().min(64)));
                    ui.label("内存预算");
                    egui::ComboBox::from_id_salt("budget")
                        .width(82.0)
                        .selected_text(if self.budget == 0 {
                            "自动".to_string()
                        } else {
                            format!("{} MiB", self.budget)
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut self.budget, 0, "自动");
                            for b in [512, 1024, 2048, 4096, 8192, 16384] {
                                ui.selectable_value(&mut self.budget, b, format!("{b} MiB"));
                            }
                        });
                    ui.label("块上限");
                    egui::ComboBox::from_id_salt("block")
                        .width(76.0)
                        .selected_text(format!("{} MiB", self.block))
                        .show_ui(ui, |ui| {
                            for b in [1, 8, 16, 32, 64, 128, 256] {
                                ui.selectable_value(&mut self.block, b, format!("{b} MiB"));
                            }
                        });
                });
                let verify_label = match self.compression().0 {
                    Level::Bytes => "压缩后逐文件校验原始字节",
                    Level::Pixel => "压缩后校验全部 RGBA 像素",
                    Level::Visual => "压缩后校验可见像素和透明度",
                    Level::Lossy(_) => "压缩后校验码流、尺寸和透明度误差",
                };
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(&mut self.verify, RichText::new(verify_label).size(12.5).color(TEXT));
                    ui.checkbox(&mut self.resume, "自动续压")
                        .on_hover_text("重新运行时检查同路径 .partial 文件和源数据摘要");
                    if !lossy && self.lossless_level == Level::Bytes && matches!(self.speed, Speed::Balanced | Speed::Max) {
                        ui.checkbox(&mut self.shared_bases, "跨图共享")
                            .on_hover_text("试压跨图模板、局部颜色回归、PNG 匹配决策和 TGA 通道分离。极限档还会比较整块压缩结果，保留更小的一份。会增加耗时，请用配套 MILC 解压。");
                    }
                    if !lossy && milc::NATIVE_CODECS && self.lossless_level == Level::Bytes && self.speed != Speed::Fast {
                        ui.checkbox(&mut self.jpeg_xl, "JPEG 可逆转码").on_hover_text("转码后逐字节还原验证，成功且更小时才写入。请用 MILC 完整构建解包。");
                    }
                    if !lossy && self.speed == Speed::Max {
                        if self.lossless_level == Level::Bytes {
                            ui.checkbox(&mut self.deflate_replay, "PNG 原始压缩回放")
                                .on_hover_text("尝试复现 PNG 的远距离短匹配和压缩参数。计入还原信息后更小才采用，扩展参数需新版 MILC 解包。");
                        }
                        if self.lossless_level == Level::Bytes && self.shared_bases {
                            ui.checkbox(&mut self.adaptive, "自适应试压").on_hover_text("缩减小图和高密度照片的试压次数，可能略大于完整搜索。");
                        }
                        if matches!(self.lossless_level, Level::Bytes | Level::Pixel) &&
                            !(self.lossless_level == Level::Pixel && self.classic_pixel) {
                            ui.checkbox(&mut self.textures, "跨图纹理预测").on_hover_text("同时比较稀疏字典、非局部匹配、多尺度条件预测和区域择优，已含小波包。增加编解码开销，需配套新版解压。");
                            if self.textures {
                                ui.checkbox(&mut self.atlas, "图集整数流与像素分布")
                                    .on_hover_text("包含离线预训练，三路分别试编，选择最小结果。新格式需要配套解码器，解压无需显卡。");
                                if !self.atlas {
                                    ui.checkbox(&mut self.pretrained, "离线预训练预测")
                                        .on_hover_text("额外试编内置整数模型，择小写入。需要配套解压器，解压无需显卡。");
                                }
                            } else {
                                ui.checkbox(&mut self.packets, "跨图系数与小波包").on_hover_text("比较局部子带、跨图共享、小波包及联合预测，保留较小的像素流。增加编解码时间，需配套新版解压。");
                            }
                            if !self.textures && !self.packets {
                                ui.checkbox(&mut self.local_bands, "局部子带").on_hover_text("在深度预测分片中按局部纹理调整方向和尺度，像素流更小时采用。增加编解码时间，需配套新版解压。");
                            }
                        }
                        if self.lossless_level == Level::Pixel {
                            ui.checkbox(&mut self.classic_pixel, "经典像素模型").on_hover_text("默认使用多尺度预测。勾选后降低解码耗时，归档通常更大。");
                        }
                    }
                    if !lossy && self.speed != Speed::Fast && cfg!(all(windows, target_arch = "x86_64")) {
                        ui.checkbox(&mut self.gpu, "CUDA 匹配与推理")
                            .on_hover_text("批量计算特征距离，开启离线预训练预测后也会加速推理。小批量可能更慢，失败时回退 CPU。");
                    }
                    if !lossy && !self.speed.quick() {
                        if matches!(self.lossless_level,Level::Bytes|Level::Pixel)
                            && !(self.adaptive && self.shared_bases && self.speed==Speed::Max && self.lossless_level==Level::Bytes) {
                            ui.checkbox(&mut self.context_mix,"上下文混合").on_hover_text("试验功能，逐分片试压，仅在更小时写入。需配套新版解压。");
                            ui.checkbox(&mut self.wavelet,"可逆小波").on_hover_text("试验功能，三级整数变换与跨图神经概率预测。需配套新版解压。");
                        }
                        ui.checkbox(&mut self.patterns, RichText::new("规律图模式").size(12.5).color(TEXT))
                            .on_hover_text("自动检测坐标公式和周期纹理，保留全部例外像素，试编后择优。");
                    }
                });
            });
        });
    }

    fn decompress_ui(&mut self, ui: &mut egui::Ui) {
        let enabled = self.running.is_none();
        ui.add_space(2.0);
        card_row(ui, |ui| {
            ui.add_enabled_ui(enabled, |ui| {
                ui.label(RichText::new("归档文件").size(13.0).strong().color(TEXT));
                ui.add_space(6.0);
                let field_w = (ui.available_width() - 130.0).max(160.0);
                ui.horizontal(|ui| {
                    if path_field(ui, &mut self.archive, ".imgp 文件", field_w) {
                        self.archive_level = peek_level(Path::new(&self.archive)).ok();
                    }
                    if secondary_button(ui, "选择归档…") {
                        if let Some(p) = rfd::FileDialog::new().add_filter("MILC 归档", &["imgp"]).pick_file() {
                            self.set_archive(p);
                        }
                    }
                });
                ui.add_space(14.0);
                ui.label(RichText::new("输出目录").size(13.0).strong().color(TEXT));
                ui.add_space(6.0);
                let field_w = (ui.available_width() - 130.0).max(160.0);
                ui.horizontal(|ui| {
                    path_field(ui, &mut self.out_dir, "解压到的目录", field_w);
                    if secondary_button(ui, "选择目录…") {
                        if let Some(p) = rfd::FileDialog::new().pick_folder() {
                            self.out_dir = p.display().to_string();
                        }
                    }
                });
                ui.add_space(12.0);
                match self.archive_level {
                    Some(l) => {
                        Frame::new()
                            .fill(FIELD_BG)
                            .corner_radius(8)
                            .inner_margin(Margin::symmetric(12, 9))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(RichText::new(format!("档位：{}", l.label())).size(12.5).strong().color(TEXT));
                                    ui.label(RichText::new(l.describe()).size(12.0).color(TEXT_WEAK));
                                });
                            });
                    }
                    None if !self.archive.is_empty() => {
                        ui.label(RichText::new("无法读取归档信息").size(12.0).color(DANGER));
                    }
                    None => {}
                }
            });
        });
    }

    fn result_ui(&self, ui: &mut egui::Ui) {
        let Some(Ok(outcome)) = &self.result else { return };
        card_row(ui, |ui| match outcome {
            Outcome::Compressed(s) => {
                let percent = 100.0 * s.output_bytes as f64 / s.input_bytes.max(1) as f64;
                ui.horizontal_wrapped(|ui| {
                    tile(ui, &format!("{:.3}×", s.ratio()), "压缩比", ACCENT);
                    ui.add_space(28.0);
                    tile(ui, &human(s.input_bytes), "原始大小", TEXT);
                    ui.add_space(28.0);
                    tile(ui, &human(s.output_bytes), "压缩后", TEXT);
                    ui.add_space(28.0);
                    tile(ui, &format!("{:.1}s", s.elapsed.as_secs_f64()), "压缩用时", TEXT);
                    ui.add_space(28.0);
                    let (value, label) = if s.input_bytes == 0 {
                        ("—".to_owned(), "归档占比")
                    } else if s.level.quality().is_some() {
                        (format!("{percent:.2}%"), "归档占比")
                    } else if percent > 100.0 {
                        (format!("{:.1}%", percent - 100.0), "体积增加")
                    } else {
                        (format!("{:.1}%", 100.0 - percent), "节省空间")
                    };
                    tile(ui, &value, label, ACCENT);
                });
                ui.add_space(12.0);
                ui.separator();
                ui.add_space(8.0);
                egui::Grid::new("result_grid").num_columns(2).spacing([18.0, 5.0]).show(ui, |ui| {
                    kv(ui, "压缩方式", &s.level.label());
                    ui.end_row();
                    kv(ui, "文件数", &format!("{}（编码 {}，原样保存 {}）", s.files, s.coded, s.raw));
                    ui.end_row();
                    if s.level == Level::Bytes {
                        kv(
                            ui,
                            "PNG 压缩流",
                            &format!("zlib 参数重建 {}，token 建模 {}，原样 {}", s.png.zlib, s.png.modeled, s.png.raw_zlib),
                        );
                        ui.end_row();
                    }
                    if s.level != Level::Bytes && s.png.zlib > 0 {
                        kv(ui, "16 位 PNG", &format!("{} 张按原文件精确还原，质量设置不影响这些文件", s.png.zlib));
                        ui.end_row();
                    }
                    kv(
                        ui,
                        "校验",
                        &s.verify.map_or("未校验".to_string(), |d| format!("通过（{:.1}s）", d.as_secs_f64())),
                    );
                    ui.end_row();
                });
            }
            Outcome::Extracted(x, dir) => {
                ui.horizontal(|ui| {
                    tile(ui, &format!("{}", x.files), "文件数", ACCENT);
                    ui.add_space(28.0);
                    tile(ui, &human(x.bytes), "输出大小", TEXT);
                    ui.add_space(28.0);
                    tile(ui, &format!("{:.1}s", x.elapsed.as_secs_f64()), "用时", TEXT);
                });
                ui.add_space(12.0);
                ui.separator();
                ui.add_space(8.0);
                egui::Grid::new("result_grid").num_columns(2).spacing([18.0, 5.0]).show(ui, |ui| {
                    kv(ui, "压缩方式", &x.level.label());
                    ui.end_row();
                    kv(ui, "输出目录", &dir.display().to_string());
                    ui.end_row();
                });
            }
        });
    }

    fn log_ui(&mut self, ui: &mut egui::Ui) {
        if self.logs.is_empty() {
            return;
        }
        ui.add_space(12.0);
        plain_row(ui, |ui| {
            let label = if self.show_log { "收起日志 ▴" } else { "展开日志 ▾" };
            if ui.link(RichText::new(label).size(12.0).color(TEXT_WEAK)).clicked() {
                self.show_log = !self.show_log;
            }
        });
        if !self.show_log {
            return;
        }
        ui.add_space(6.0);
        card_row(ui, |ui| {
            egui::ScrollArea::vertical()
                .max_height(160.0)
                .stick_to_bottom(true)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    for l in &self.logs {
                        ui.label(RichText::new(l).monospace().size(11.5).color(TEXT_WEAK));
                    }
                });
        });
    }
}

/// 后台任务中的 panic（如归档数据损坏）转为错误信息。
fn guarded(f: impl FnOnce() -> Result<Outcome, String>) -> Result<Outcome, String> {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|_| Err("处理时发生内部错误（归档可能已损坏）".into()))
}

/// 加载系统中文字体作为后备，并把界面调成浅色、圆润的基调。
fn install_fonts(ctx: &egui::Context) {
    const CANDIDATES: [&str; 7] = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
    ];
    let Some(bytes) = CANDIDATES.iter().find_map(|p| std::fs::read(p).ok()) else {
        return;
    };
    let mut fonts = egui::FontDefinitions::default();
    fonts.font_data.insert("cjk".into(), Arc::new(egui::FontData::from_owned(bytes)));
    for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
        fonts.families.entry(family).or_default().push("cjk".into());
    }
    ctx.set_fonts(fonts);
}

fn apply_style(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    style.visuals = egui::Visuals::light();
    let v = &mut style.visuals;
    v.panel_fill = BG;
    v.window_fill = CARD;
    v.extreme_bg_color = FIELD_BG;
    v.override_text_color = Some(TEXT);
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0f32, HAIRLINE);
    for w in [
        &mut v.widgets.inactive,
        &mut v.widgets.hovered,
        &mut v.widgets.active,
        &mut v.widgets.open,
    ] {
        w.corner_radius = CornerRadius::same(8);
        w.bg_stroke = Stroke::NONE;
    }
    v.widgets.inactive.weak_bg_fill = Color32::from_rgb(0xEE, 0xEE, 0xF0);
    v.widgets.hovered.weak_bg_fill = Color32::from_rgb(0xE4, 0xE4, 0xE8);
    v.widgets.active.weak_bg_fill = Color32::from_rgb(0xDA, 0xDA, 0xDF);
    v.selection.bg_fill = ACCENT_DIM;
    v.selection.stroke = Stroke::new(1.5f32, ACCENT);
    v.hyperlink_color = ACCENT;
    style.spacing.item_spacing = Vec2::new(8.0, 8.0);
    style.spacing.button_padding = Vec2::new(10.0, 5.0);
    ctx.set_style(style);
}

/// 由 assets/icon.png（编译期嵌入）解出窗口图标。
fn window_icon() -> Option<egui::IconData> {
    let img = image::load_from_memory_with_format(include_bytes!("../../assets/icon.png"), image::ImageFormat::Png).ok()?;
    let rgba = img.to_rgba8();
    Some(egui::IconData {
        width: rgba.width(),
        height: rgba.height(),
        rgba: rgba.into_raw(),
    })
}

fn main() -> eframe::Result<()> {
    let mut viewport = egui::ViewportBuilder::default()
        .with_inner_size([880.0, 760.0])
        .with_min_inner_size([720.0, 620.0])
        .with_title("MILC 多图压缩");
    if let Some(icon) = window_icon() {
        viewport = viewport.with_icon(icon);
    }
    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };
    eframe::run_native("MILC", options, Box::new(|cc| Ok(Box::new(App::new(cc)))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, Modifiers, PointerButton, Pos2};

    #[test]
    fn lossy_controls_and_worker() {
        let ctx = egui::Context::default();
        let mut app = App::new(&eframe::CreationContext::_new_kittest(ctx.clone()));
        let mut frame = eframe::Frame::_new_kittest();
        let mut render = |app: &mut App, events: Vec<Event>| {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(720.0, 760.0))),
                events,
                ..Default::default()
            };
            ctx.run(input, |ctx| eframe::App::update(app, ctx, &mut frame))
        };
        let mut click_label = |app: &mut App, label: &str| {
            let output = render(app, Vec::new());
            let pos = output
                .shapes
                .iter()
                .find_map(|shape| {
                    if let egui::Shape::Text(text) = &shape.shape {
                        if text.galley.text() == label {
                            return Some(text.pos + text.galley.size() / 2.0);
                        }
                    }
                    None
                })
                .unwrap_or_else(|| panic!("未找到控件 {label}"));
            assert!(pos.x > 0.0 && pos.x < 720.0 && pos.y > 0.0 && pos.y < 760.0);
            for pressed in [true, false] {
                let button = Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::default(),
                };
                render(app, vec![Event::PointerMoved(pos), button]);
            }
        };
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("icon.png");
        std::fs::write(&file, include_bytes!("../../assets/icon.png")).unwrap();
        assert_eq!(app.compression(), (Level::Bytes, None));
        assert!(app.verify);
        app.set_input(file);
        click_label(&mut app, "像素无损");
        app.speed = Speed::Balanced;
        click_label(&mut app, "细节像素预测");
        assert!(app.detail_pixels);
        click_label(&mut app, "细节快速选择");
        assert!(app.detail_fast);
        assert_eq!(app.compression(), (Level::Pixel, None));
        click_label(&mut app, "有损压缩");
        assert_eq!(app.compression(), (Level::Lossy(80), None));
        click_label(&mut app, "局部感知质量");
        assert!(app.local_quality);
        click_label(&mut app, "局部快速搜索");
        assert!(app.local_fast);
        click_label(&mut app, "原图形状试压");
        click_label(&mut app, "共享纹理字典");
        click_label(&mut app, "共享形状与局部 RGB");
        if milc::NATIVE_CODECS {
            click_label(&mut app, "照片深度试压");
            click_label(&mut app, "照片快速搜索");
            click_label(&mut app, "照片极限搜索");
            assert!(app.photo_max && !app.photo_fast);
            click_label(&mut app, "照片快速搜索");
            assert!(!app.photo_max && app.photo_fast);
        }
        if milc::NATIVE_CODECS { click_label(&mut app, "图集联合率失真"); }
        click_label(&mut app, "按目标体积");
        app.target_percent = 45;
        assert_eq!(app.compression(), (Level::Lossy(80), Some(45)));
        click_label(&mut app, "无损压缩");
        assert_eq!(app.compression(), (Level::Pixel, None));
        click_label(&mut app, "文件字节无损");
        assert_eq!(app.compression(), (Level::Bytes, None));
        click_label(&mut app, "有损压缩");
        assert_eq!(app.compression(), (Level::Lossy(80), Some(45)));
        click_label(&mut app, "按质量");
        assert!(!app.use_target);
        app.quality = 73;
        click_label(&mut app, "开始压缩");
        let run = app.running.take().expect("启动 GUI 压缩任务");
        assert!(run.job.local_quality);
        assert!(run.job.local_fast);
        assert!(run.job.source_textures);
        assert!(!run.job.detail_pixels && !run.job.detail_fast);
        assert!(run.job.shared_textures);
        assert!(run.job.rgb_textures);
        assert_eq!(run.job.photo_rd, milc::NATIVE_CODECS);
        assert_eq!(run.job.photo_fast, milc::NATIVE_CODECS);
        assert_eq!(run.job.joint_rd, milc::NATIVE_CODECS);
        let result = run.handle.join().unwrap().unwrap();
        let Outcome::Compressed(summary) = result else {
            panic!("压缩结果类型不符")
        };
        assert_eq!(summary.level, Level::Lossy(73));
        assert_eq!(peek_level(Path::new(&app.output)).unwrap(), Level::Lossy(73));
    }
}
