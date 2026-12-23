//! 用已恢复的像素预测 PNG 行滤波器。两种规则共用计算，精确记录原文件的例外行。
use super::{paeth, passes};

const ALL: u8 = 0x80;
const NO_AVERAGE: u8 = 0x81;

fn predict(rgba: &[u8], w: usize, h: usize, bpp: usize, interlace: u8) -> [Vec<u8>; 2] {
    let mut predictions = [Vec::new(), Vec::new()];
    for (x0, y0, dx, dy, pw, ph) in passes(w, h, interlace) {
        for row in 0..ph {
            let y = y0 + row * dy;
            let mut sums = [0u64; 5];
            for col in 0..pw {
                let pos = (y * w + x0 + col * dx) * 4;
                for channel in 0..bpp {
                    let i = pos + channel;
                    let left = if col > 0 { rgba[i - dx * 4] as i32 } else { 0 };
                    let up = if row > 0 { rgba[i - dy * w * 4] as i32 } else { 0 };
                    let corner = if row > 0 && col > 0 { rgba[i - (dy * w + dx) * 4] as i32 } else { 0 };
                    let candidates = [0, left, up, (left + up) >> 1, paeth(left, up, corner)];
                    for (sum, value) in sums.iter_mut().zip(candidates) {
                        let residual = rgba[i].wrapping_sub(value as u8) as i8;
                        *sum += residual.unsigned_abs() as u64;
                    }
                }
            }
            let mut best = 0;
            for index in [2, 1, 4] {
                if sums[index] < sums[best] {
                    best = index;
                }
            }
            predictions[1].push(best as u8);
            predictions[0].push(if sums[3] < sums[best] { 3 } else { best as u8 });
        }
    }
    predictions
}

pub(super) fn encode(rgba: &[u8], original: &[u8], w: usize, h: usize, bpp: usize, interlace: u8) -> Vec<u8> {
    // 极短或固定滤波的序列留给外层 xz。
    if original.len() < 8 || original.iter().all(|&v| v == original[0]) {
        return original.to_vec();
    }
    let choices = predict(rgba, w, h, bpp, interlace);
    let mut best = original.to_vec();
    for (tag, predicted) in [ALL, NO_AVERAGE].into_iter().zip(choices) {
        let mut data = vec![tag];
        for (index, (&value, guess)) in original.iter().zip(predicted).enumerate() {
            if value != guess {
                data.extend_from_slice(&(index as u32).to_le_bytes());
                data.push(value);
                if data.len() >= best.len() {
                    break;
                }
            }
        }
        if data.len() < best.len() {
            best = data;
        }
    }
    best
}

pub(super) fn decode(rgba: &[u8], data: Vec<u8>, w: usize, h: usize, bpp: usize, interlace: u8) -> Vec<u8> {
    let rule = match data.first() {
        Some(&ALL) => 0,
        Some(&NO_AVERAGE) => 1,
        _ => return data, // 原始滤波器编号均在 0 到 4 之间。
    };
    let mut restored = std::mem::take(&mut predict(rgba, w, h, bpp, interlace)[rule]);
    let patches = data[1..].chunks_exact(5);
    assert!(patches.remainder().is_empty(), "PNG 滤波器补丁截断");
    for entry in patches {
        let index = u32::from_le_bytes(entry[..4].try_into().unwrap()) as usize;
        assert!(entry[4] <= 4, "PNG 行滤波器无效");
        restored[index] = entry[4];
    }
    restored
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_prediction_and_exceptions_in_each_pass() {
        for (w, h) in [(1, 18), (17, 51), (37, 4)] {
            let rgba: Vec<u8> = (0..w * h * 4).map(|i| (i * 87 + i / 13) as u8).collect();
            for bpp in [3, 4] {
                for interlace in [0, 1] {
                    for mut original in predict(&rgba, w, h, bpp, interlace) {
                        for i in [0, original.len() - 1] {
                            original[i] = (original[i] + 1) % 5;
                            let data = encode(&rgba, &original, w, h, bpp, interlace);
                            assert_eq!(decode(&rgba, data, w, h, bpp, interlace), original);
                            assert_eq!(decode(&rgba, original.clone(), w, h, bpp, interlace), original);
                        }
                    }
                }
            }
        }
    }
}
