//! MLC 5 候选的独立试编。与普通分支从同一算术区间出发，所有标记、参数和残差都参与比较。
use super::{bits, code_ref, colour, motion, residual, restore, scale, templates, Coder, Enc, Img, Job, VecDeque, REF_WINDOW};
use scale::Filter;

// 扩展模式占用普通参考编号之外的 5 位码值。
const OFFSETS: usize = REF_WINDOW + 1;
const LUT2: usize = 18;
const LUT4: usize = 19;
const MATRIX: usize = 20;
const MATRIX2: usize = 21;
const NEAREST: usize = 22;
const TRIANGLE: usize = 23;
const LANCZOS: usize = 24;
const INCREMENTAL: usize = 25;
const MED: usize = 26;
const MED2: usize = 27;

// 限制单次额外试编缓冲区，超大图继续按普通模式处理。
pub(super) fn supported(img: &Img) -> bool {
    img.w.min(img.h) >= 8 && img.w.max(img.h) <= 16384 && (256..=4_194_304).contains(&(img.w * img.h))
}

fn scaled(mode: usize) -> bool {
    (NEAREST..=INCREMENTAL).contains(&mode)
}

pub(super) fn search(start: &Enc, cur: &mut Img, window: &VecDeque<Img>, job: &Job) -> Result<Option<Enc>, String> {
    if window.is_empty() || !supported(cur) {
        return Ok(None);
    }
    let mut colours = Vec::new();
    let mut scales = Vec::new();
    for (index, src) in window.iter().enumerate() {
        job.check()?;
        if (src.w, src.h) == (cur.w, cur.h) {
            if src.v == cur.v {
                return Ok(None);
            }
            if let Some(score) = colour::score(src, cur) {
                colours.push((std::cmp::Reverse(score), index));
            }
        } else if scale::eligible(src, cur) {
            for (score, filter) in scale::candidates(src, cur, job)? {
                let mode = match filter {
                    Filter::Nearest => NEAREST,
                    Filter::Incremental => INCREMENTAL,
                    Filter::Triangle => TRIANGLE,
                    Filter::Lanczos => LANCZOS,
                };
                scales.push((score, index, mode));
            }
        }
    }
    colours.sort_unstable();
    scales.sort_unstable();
    let mut best: Option<Enc> = None;
    let mut trial = |cur: &mut Img, mode: usize, index: usize, offsets: &[[i16; 4]]| -> Result<(), String> {
        job.check()?;
        let mut coder = start.fork();
        if let Some(previous) = &best {
            coder.limit(previous.cost().0);
        }
        templates::signal(&mut coder, templates::Plan::default(), cur, window)?;
        motion::signal(&mut coder, None, window)?;
        code_ref(&mut coder, mode);
        bits(&mut coder, index as u32, 4);
        code(&mut coder, mode, &window[index], cur, Some(offsets), job)?;
        if best.as_ref().is_none_or(|old| coder.cost() < old.cost()) {
            best = Some(coder);
        }
        Ok(())
    };
    // 额外保留窗口中最早的可用模板，避免连续调色后原始色阶信息被剪切。
    if colours.len() > 2 {
        let oldest = *colours.iter().max_by_key(|&&(_, i)| i).unwrap();
        colours.truncate(2);
        if !colours.contains(&oldest) {
            colours.push(oldest);
        }
    }
    for &(_, index) in &colours {
        let offsets = colour::offsets(&window[index], cur, job)?;
        if !offsets.is_empty() {
            trial(cur, OFFSETS, index, &offsets)?;
        }
        for mode in [LUT2, LUT4, MATRIX, MATRIX2, MED, MED2] {
            trial(cur, mode, index, &[])?;
        }
    }
    for &(_, index, mode) in scales.iter().take(3) {
        trial(cur, mode, index, &[])?;
    }
    Ok(best)
}

pub(super) fn decode<C: Coder>(coder: &mut C, mode: usize, cur: &mut Img, window: &VecDeque<Img>, job: &Job) -> Result<(), String> {
    let index = bits(coder, 0, 4) as usize;
    let src = window.get(index).ok_or("扩展模板索引无效")?;
    if !supported(cur) || !(OFFSETS..=MED2).contains(&mode) {
        return Err("扩展模板模式或尺寸无效".into());
    }
    let valid = if scaled(mode) { scale::eligible(src, cur) } else { (src.w, src.h) == (cur.w, cur.h) };
    if !valid {
        return Err("扩展模板与目标尺寸不匹配".into());
    }
    code(coder, mode, src, cur, None, job)
}

// 每张模板从相同的先验开始。左、上两点预测当前区域，掩码的统计独立于旧模型。
#[derive(Clone, Copy)]
struct Counts([u32; 2]);

impl Counts {
    fn bit<C: Coder>(&mut self, coder: &mut C, value: bool) -> bool {
        let counts = &mut self.0;
        let p = counts[1] * 65536 / (counts[0] + counts[1]);
        let result = coder.code(value as u32, p) != 0;
        counts[usize::from(result)] += 1;
        if counts[0] + counts[1] >= 16384 {
            *counts = counts.map(|n| n.div_ceil(2));
        }
        result
    }
}

const PRIOR: Counts = Counts([1, 1]);

fn code<C: Coder>(coder: &mut C, mode: usize, src: &Img, cur: &mut Img, params: Option<&[[i16; 4]]>, job: &Job) -> Result<(), String> {
    let encode = params.is_some();
    let mut offsets = Vec::new();
    let prediction = match mode {
        OFFSETS => {
            let input = params.unwrap_or_default();
            let count = bits(coder, input.len().saturating_sub(1) as u32, 4) as usize + 1;
            for i in 0..count {
                let mut delta = input.get(i).copied().unwrap_or_default();
                for d in &mut delta {
                    *d = if coder.code((*d != 0) as u32, 32768) == 0 { 0 } else { bits(coder, (*d + 255) as u32, 9) as i16 - 255 };
                }
                offsets.push(delta);
            }
            Vec::new()
        }
        LUT2 | LUT4 => colour::lookup(coder, src, cur, if mode == LUT2 { 2 } else { 4 }, encode, job)?,
        MATRIX | MATRIX2 | MED | MED2 => colour::matrix(coder, src, cur, if matches!(mode, MATRIX | MED) { 1 } else { 2 }, encode, job)?,
        INCREMENTAL => scale::predict(src, cur, Filter::Incremental, job)?,
        NEAREST => scale::predict(src, cur, Filter::Nearest, job)?,
        TRIANGLE => scale::predict(src, cur, Filter::Triangle, job)?,
        LANCZOS => scale::predict(src, cur, Filter::Lanczos, job)?,
        _ => return Err("未知扩展模板".into()),
    };
    let scaled = scaled(mode);
    let exact = encode && scaled && prediction.iter().enumerate().all(|(p, &px)| px == cur.pixel(p));
    if scaled && coder.code(exact as u32, 32768) != 0 {
        if !encode {
            for (p, px) in prediction.iter().enumerate() {
                for (plane, &v) in cur.v.iter_mut().zip(px) {
                    plane[p] = v;
                }
            }
        }
        return Ok(());
    }
    let template = Template { mode, src, prediction, offsets };
    template.corrections(coder, cur, encode, job)
}

struct Template<'a> {
    mode: usize,
    src: &'a Img,
    prediction: Vec<[u8; 4]>,
    offsets: Vec<[i16; 4]>,
}

// 先试用左邻的换色编号。每个偏移使用独立的上下文，未命中时回到模板原色并编码修正值。
fn select_offset<C: Coder>(
    coder: &mut C,
    offsets: &[[i16; 4]],
    masks: &mut [[Counts; 4]; 17],
    neighbours: (usize, usize),
    previous: [u8; 4],
    value: [u8; 4],
) -> (usize, [u8; 4]) {
    let (left, top) = neighbours;
    let preferred = left.saturating_sub(1).min(offsets.len() - 1);
    for index in std::iter::once(preferred).chain((0..offsets.len()).filter(|&i| i != preferred)) {
        let candidate = std::array::from_fn(|k| (i16::from(previous[k]) + offsets[index][k]).clamp(0, 255) as u8);
        let context = usize::from(left == index + 1) + 2 * usize::from(top == index + 1);
        if masks[1 + index][context].bit(coder, value == candidate) {
            return (index + 1, candidate);
        }
    }
    (offsets.len() + 1, previous)
}

fn correct<C: Coder>(
    coder: &mut C,
    trees: &mut [[Counts; 256]],
    base: [u8; 4],
    value: [u8; 4],
    west: [u8; 4],
    north: [u8; 4],
) -> ([u8; 4], [u8; 4]) {
    let mut symbols = [0u8; 4];
    let mut result = base;
    for k in 0..4 {
        let input = residual(value[k], i32::from(base[k]));
        let cross = if k == 0 { 0 } else { symbols[k - 1] };
        let energy = u32::from(west[k]) + u32::from(north[k]) + u32::from(cross);
        let ctx = super::ilog2(energy).min(7) as usize;
        let tree = &mut trees[k * 8 + ctx];
        let mut node = 1;
        for bit in (0..8).rev() {
            node = node * 2 + usize::from(tree[node].bit(coder, input & (1 << bit) != 0));
        }
        symbols[k] = node as u8;
        result[k] = restore(u32::from(symbols[k]), i32::from(base[k]));
    }
    (result, symbols)
}

impl Template<'_> {
    fn corrections<C: Coder>(&self, coder: &mut C, cur: &mut Img, encode: bool, job: &Job) -> Result<(), String> {
        let mode = self.mode;
        let matrix = matches!(mode, MATRIX | MATRIX2 | MED | MED2);
        let spatial = matches!(mode, MED | MED2);
        let scaled = scaled(mode);
        // 原色命中时发送一个比特决定能否复用最近一次目标色，哈希碰撞须核对原色。
        let mut cache = if matrix { vec![None; 1 << 15] } else { Vec::new() };
        let mut cache_hits = [PRIOR; 2];
        let mut above = vec![0usize; cur.w];
        let mut masks = [[PRIOR; 4]; 17];
        let mut trees = vec![[PRIOR; 256]; 4 * 8];
        let mut errors = vec![[0u8; 4]; cur.w];
        let mut deltas = vec![[0i32; 4]; cur.w];
        for y in 0..cur.h {
            job.check()?;
            if coder.exceeded_budget() {
                return Ok(());
            }
            let mut nw = [0i32; 4];
            for x in 0..cur.w {
                let p = y * cur.w + x;
                let value = cur.pixel(p);
                let previous = if scaled { self.prediction[p] } else { self.src.pixel(p) };
                let top = above[x];
                let left = if x == 0 { top } else { above[x - 1] };
                let mut result = previous;
                let mut used = 0;
                let mut symbols = [0; 4];
                let same = usize::from(left == 0) + 2 * usize::from(top == 0);
                if !masks[0][same].bit(coder, value == previous) {
                    used = 1;
                    if mode == OFFSETS {
                        (used, result) = select_offset(coder, &self.offsets, &mut masks, (left, top), previous, value);
                    } else {
                        result = self.prediction[p];
                    }
                    let mut needs_residual = mode != OFFSETS || used > self.offsets.len();
                    let slot = (super::mix(u32::from_le_bytes(previous)) >> 17) as usize;
                    if matrix {
                        if let Some((key, mapped)) = cache[slot] {
                            if key == previous && cache_hits[usize::from(previous[0] != 0)].bit(coder, value == mapped) {
                                result = mapped;
                                needs_residual = false;
                            }
                        }
                    }
                    if needs_residual {
                        if spatial {
                            // 只使用已解码的误差，不依赖目标图的未来像素。
                            for k in 0..4 {
                                let l = if x == 0 { 0 } else { deltas[x - 1][k] };
                                let n = deltas[x][k];
                                if l.abs() + n.abs() > 3 {
                                    result[k] = super::clamp8(i32::from(result[k]) + super::med(l, n, nw[k])) as u8;
                                }
                            }
                        }
                        let west = if x == 0 { [0; 4] } else { errors[x - 1] };
                        (result, symbols) = correct(coder, &mut trees, result, value, west, errors[x]);
                    }
                    if matrix {
                        cache[slot] = Some((previous, result));
                    }
                }
                if spatial {
                    nw = deltas[x];
                    deltas[x] =
                        if used == 0 { [0; 4] } else { std::array::from_fn(|k| i32::from(result[k]) - i32::from(self.prediction[p][k])) };
                }
                above[x] = used;
                errors[x] = symbols;
                if encode {
                    debug_assert_eq!(result, value);
                } else {
                    for (plane, v) in cur.v.iter_mut().zip(result) {
                        plane[p] = v;
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ac::Dec;
    use crate::pixcodec::{mix, Decoder, Encoder, MAGIC, ADAPTIVE_TAG};
    use crate::RgbaImage;

    fn texture(w: u32, h: u32) -> RgbaImage {
        let px = (0..w * h)
            .flat_map(|i| {
                let [r, g, b, _] = mix(i % 317).to_le_bytes();
                [r, g, b, if i % 9 == 0 { 0 } else { 255 }]
            })
            .collect();
        RgbaImage { w, h, px }
    }

    #[test]
    fn all_templates_restore_hidden_rgb_and_edits_on_odd_dimensions() {
        let job = Job::new();
        let src = Img::from_rgba(&texture(47, 39));
        let window = VecDeque::from([src]);
        for mode in OFFSETS..=MED2 {
            let (w, h) = if scaled(mode) { (73, 61) } else { (47, 39) };
            let mut cur = Img::from_rgba(&texture(w, h));
            for i in 0..cur.w * cur.h {
                if i % 3 != 0 {
                    cur.v[1][i] = cur.v[1][i].saturating_add(21);
                    cur.v[2][i] = cur.v[2][i].saturating_sub(33);
                }
            }
            cur.v[0][13] = 117;
            cur.v[3][42] = 17;
            let mut enc = Enc::new();
            bits(&mut enc, 0, 4);
            code(&mut enc, mode, &window[0], &mut cur, Some(&[[0, 21, -33, 0], [0, 2, -1, 0]]), &job).unwrap();
            let bytes = enc.finish();
            let mut dec = Dec::new(&bytes);
            let mut restored = Img::new(cur.w, cur.h);
            decode(&mut dec, mode, &mut restored, &window, &job).unwrap();
            assert!(restored.v == cur.v, "mode {mode}");
            assert!(dec.complete());
        }
    }

    #[test]
    fn cost_selection_keeps_arithmetic_and_model_state_in_sync() {
        let job = Job::new();
        let src = texture(55, 49);
        let mut scaled = RgbaImage { w: 110, h: 98, px: Vec::new() };
        for y in 0..scaled.h {
            for x in 0..scaled.w {
                let p = 4 * ((y / 2) * src.w + x / 2) as usize;
                scaled.px.extend_from_slice(&src.px[p..p + 4]);
            }
        }
        let mut modified = scaled.clone();
        modified.px[123..141].fill(74);
        let mut normal = texture(55, 49);
        for (i, px) in normal.px.chunks_exact_mut(4).enumerate() {
            if i % 4 != 0 {
                px[1] = mix(i as u32 + 1001) as u8;
            }
        }
        let tail = texture(69, 38);
        let images = [src, scaled, modified, normal, tail];
        let mut encoder = Encoder::legacy_test(false);
        let mut plain = Encoder::legacy_test(false);
        encoder.model.experts = super::super::prediction::Experts::new(0);
        plain.model.experts = super::super::prediction::Experts::new(0);
        for img in &images {
            encoder.add(img, &job).unwrap();
            let mut cur = Img::from_rgba(img);
            super::super::code_image(&mut plain.model, &mut plain.enc, &mut cur, &plain.window, false, true, &job, None).unwrap();
            super::super::push_window(&mut plain.window, cur);
            plain.images += 1;
        }
        let old = plain.finish();
        let data = encoder.finish();
        assert_eq!(&old[..4], ADAPTIVE_TAG);
        assert_eq!(&data[..4], MAGIC);
        assert!(data.len() < old.len());
        for stream in [&old, &data] {
            let mut dec = Decoder::new(stream).unwrap();
            for img in &images {
                assert_eq!(dec.next(img.w, img.h, &job).unwrap().px, img.px);
            }
            dec.finish().unwrap();
        }
        let mut bad = data.clone();
        bad.push(0);
        let mut dec = Decoder::new(&bad).unwrap();
        for img in &images {
            dec.next(img.w, img.h, &job).unwrap();
        }
        assert!(dec.finish().is_err());
    }

    #[test]
    fn invalid_reference_mode_dimensions_and_cancellation() {
        let job = Job::new();
        let window = VecDeque::from([Img::new(47, 39)]);
        let mut cur = Img::new(47, 39);
        assert!(decode(&mut Enc::new(), NEAREST, &mut cur, &window, &job).is_err());
        assert!(decode(&mut Enc::new(), 31, &mut cur, &window, &job).is_err());
        assert!(decode(&mut Enc::new(), LUT4, &mut cur, &VecDeque::new(), &job).is_err());
        let mut wrong = Img::new(43, 48);
        assert!(decode(&mut Enc::new(), MED, &mut wrong, &window, &job).is_err());
        job.cancel();
        assert!(search(&Enc::new(), &mut cur, &window, &job).is_err());
    }
}
