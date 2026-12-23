//! Experimental batched 12-bit rANS backend for full-byte distributions.
//! Events are interleaved across independent lanes, then written lane-major.
//! A caller supplies the event count and the same model on decode. The
//! container's adaptive range streams and their tag space are unchanged.
use crate::job::BatchMatcher;

pub const BATCH: usize = 1 << 20;
pub const TOTAL: u32 = 4096;
const L: u32 = 1 << 23;
const STEPS: usize = 256;
pub(crate) const STRIDE: usize = 8 + 2 * STEPS;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct Event(u32);
impl Event {
    pub fn new(start: u32, freq: u32) -> Option<Self> {
        (start < TOTAL && freq != 0 && freq <= TOTAL - start).then(|| Self(start | (freq << 16)))
    }
    #[inline]
    fn split(self) -> (u32, u32) {
        (self.0 & 4095, self.0 >> 16)
    }
}

pub(crate) fn lanes(n: usize) -> Result<usize, String> {
    if !(1..=BATCH).contains(&n) {
        return Err("rANS batch size".into());
    }
    Ok(n.div_ceil(STEPS))
}

fn scalar(events: &[Event], count: usize) -> Vec<u8> {
    let mut result = Vec::with_capacity(events.len() + count * 6);
    for lane in 0..count {
        let start = result.len();
        result.extend_from_slice(&[0; 6]);
        let mut x = L;
        let mut i = lane + ((events.len() - 1 - lane) / count) * count;
        loop {
            let (lo, f) = events[i].split();
            // L >> 12 << 8. The maximum threshold is exactly 2^31.
            while x >= f << 19 {
                result.push(x as u8);
                x >>= 8;
            }
            x = ((x / f) << 12) + (x % f) + lo;
            if i < count {
                break;
            }
            i -= count;
        }
        let len = (result.len() - start - 6) as u16;
        result[start..start + 4].copy_from_slice(&x.to_le_bytes());
        result[start + 4..start + 6].copy_from_slice(&len.to_le_bytes());
    }
    result
}

pub fn encode(events: &[Event], gpu: Option<&dyn BatchMatcher>) -> Result<Vec<u8>, String> {
    let count = lanes(events.len())?;
    let Some(device) = gpu else {
        return Ok(scalar(events, count));
    };
    let buf = device.rans(events)?;
    if buf.len() != count * STRIDE {
        return Err("rANS device length".into());
    }
    let mut result = Vec::with_capacity(events.len() + count * 6);
    for chunk in buf.chunks_exact(STRIDE) {
        let x = u32::from_le_bytes(chunk[..4].try_into().unwrap());
        let len = u32::from_le_bytes(chunk[4..8].try_into().unwrap()) as usize;
        if len > 2 * STEPS || !(L..L << 8).contains(&x) {
            return Err("rANS device state".into());
        }
        result.extend_from_slice(&chunk[..6]);
        result.extend_from_slice(&chunk[8..8 + len]);
    }
    Ok(result)
}

struct Lane<'a> {
    x: u32,
    bytes: &'a [u8],
}
pub struct Decoder<'a> {
    states: Vec<Lane<'a>>,
    pos: usize,
    left: usize,
}
impl<'a> Decoder<'a> {
    pub fn new(mut input: &'a [u8], n: usize) -> Result<Self, String> {
        let count = lanes(n)?;
        let mut states = Vec::with_capacity(count);
        for lane in 0..count {
            let head = input.get(..6).ok_or("rANS truncated header")?;
            let x = u32::from_le_bytes(head[..4].try_into().unwrap());
            let size = u16::from_le_bytes(head[4..].try_into().unwrap()) as usize;
            if !(L..L << 8).contains(&x) || size > 2 * ((n - lane).div_ceil(count)) {
                return Err("rANS lane bounds".into());
            }
            let bytes = input.get(6..6 + size).ok_or("rANS truncated payload")?;
            states.push(Lane { x, bytes });
            input = &input[6 + size..];
        }
        if !input.is_empty() {
            return Err("rANS trailing data".into());
        }
        Ok(Self {
            states,
            pos: 0,
            left: n,
        })
    }
    pub fn slot(&self) -> Option<u32> {
        (self.left != 0).then(|| self.states[self.pos].x & 4095)
    }
    pub fn take(&mut self, event: Event) -> Result<(), String> {
        let slot = self.slot().ok_or("rANS extra event")?;
        let (lo, f) = event.split();
        if slot < lo || slot >= lo + f {
            return Err("rANS interval".into());
        }
        let lane = &mut self.states[self.pos];
        let mut x = f * (lane.x >> 12) + (slot - lo);
        let mut bytes = lane.bytes;
        while x < L {
            let (&b, tail) = bytes.split_last().ok_or("rANS missing byte")?;
            x = x << 8 | u32::from(b);
            bytes = tail;
        }
        lane.x = x;
        lane.bytes = bytes;
        self.left -= 1;
        self.pos += 1;
        if self.pos == self.states.len() {
            self.pos = 0;
        }
        Ok(())
    }
    pub fn finish(self) -> Result<(), String> {
        if self.left != 0 || self.states.iter().any(|s| s.x != L || !s.bytes.is_empty()) {
            return Err("rANS final state".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sequence(n: usize) -> Vec<Event> {
        let mut state = 42u32;
        (0..n)
            .map(|i| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let f = match i % 5 {
                    0 => 1,
                    1 => 4096,
                    2 => 4095,
                    _ => 1 + (state % 4096),
                };
                Event::new((state >> 12) % (4097 - f), f).unwrap()
            })
            .collect()
    }
    fn check(b: &[u8], ev: &[Event]) -> Result<(), String> {
        let mut dec = Decoder::new(b, ev.len())?;
        for &e in ev {
            dec.take(e)?;
        }
        dec.finish()
    }
    #[test]
    fn interval_boundaries_and_partial_batches() {
        for (lo, f) in [(0, 0), (0, 4097), (4095, 2), (u32::MAX, 2), (3, u32::MAX)] {
            assert!(Event::new(lo, f).is_none());
        }
        assert!(lanes(0).is_err());
        assert!(lanes(BATCH + 1).is_err());
        for n in [1, 17, 255, 256, 257, 511, 512, 513, 65537, BATCH] {
            let ev = sequence(n);
            let mut b = encode(&ev, None).unwrap();
            check(&b, &ev).unwrap();
            assert!(check(&b[..b.len() - 1], &ev).is_err());
            b.push(1);
            assert!(check(&b, &ev).is_err());
            b.pop();
            b[0] ^= 1;
            assert!(check(&b, &ev).is_err());
            b[..6].fill(255);
            assert!(Decoder::new(&b, n).is_err());
        }
    }
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn cuda_rans_full_tail_and_context_switch() {
        let device = crate::cuda::Cuda::batched();
        for n in [1, 255, 256, 257, 65537, BATCH - 1, BATCH, 13] {
            let ev = sequence(n);
            let b = encode(&ev, Some(&*device)).unwrap();
            assert_eq!(b, encode(&ev, None).unwrap());
            check(&b, &ev).unwrap();
            assert_eq!(
                device.distances(&[[0; 432], [1; 432]]).unwrap(),
                [0, 432, 432, 0]
            );
            assert_eq!(
                device.infer(&[[0; 16]]).unwrap(),
                [crate::prior::infer(&[0; 16])]
            );
        }
    }
}
