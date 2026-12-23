//! Fixed-point operations shared by the online binary models.
//! All probabilities, including the posterior update, are part of the file format.
use super::Tables;

#[inline]
pub(super) fn prob(t: &Tables, score: i32) -> u32 {
    t.prob[(512 + score.clamp(-511, 511)) as usize] as u32
}

pub(super) struct Mixture {
    weight: u64,
    p: u64,
    mass: u64,
}
impl Mixture {
    #[inline]
    pub(super) fn new(weight: u32, p: u32, prior: u32) -> Self {
        let (weight, p) = (weight as u64, p as u64);
        Self {
            weight,
            p,
            mass: weight * p + (65536 - weight) * prior as u64,
        }
    }
    #[inline]
    pub(super) fn prediction(&self) -> u32 {
        ((self.mass + 32768) >> 16) as u32
    }
    #[inline]
    pub(super) fn posterior(self, bit: u32) -> u32 {
        let (hit, total) = if bit != 0 {
            (self.p, self.mass)
        } else {
            (65536 - self.p, (1u64 << 32) - self.mass)
        };
        ((self.weight * hit * 65536 + total / 2) / total).clamp(8, 65528) as u32
    }
}

// Features are clipped logits, differences of two logits, or bounded votes.
// Only the weights are stored at reduced width. Products and sums are exact.
#[inline]
pub(super) fn dot<const N: usize>(w: &[i16; N], x: &[i32; N]) -> i32 {
    debug_assert!(x.iter().all(|v| (-1024..=1024).contains(v)));
    (kernel::sum(w, x) + 2048) >> 12
}

#[inline]
pub(super) fn hidden(w: &[i16; 8], x: &[i32; 8]) -> i32 {
    dot(w, x).clamp(-511, 511)
}

#[inline]
pub(super) fn train<const N: usize>(w: &mut [i16; N], x: &[i32; N], err: i32) {
    kernel::update::<4, 4096, N>(w, x, err)
}
pub(super) use kernel::update;

#[cfg(not(target_arch = "x86_64"))]
use scalar as kernel;

#[cfg(any(test, not(target_arch = "x86_64")))]
mod scalar {
    #[inline]
    pub(crate) fn sum<const N: usize>(w: &[i16; N], x: &[i32; N]) -> i32 {
        w.iter().zip(x).map(|(&a, &b)| a as i32 * b).sum()
    }
    #[inline]
    pub(crate) fn update<const SHIFT: i32, const MAX: i16, const N: usize>(
        w: &mut [i16; N],
        x: &[i32; N],
        err: i32,
    ) {
        for (a, &b) in w.iter_mut().zip(x) {
            let step = (b * err + (1 << (15 + SHIFT))) >> (16 + SHIFT);
            *a = (*a as i32 + step).clamp(-4096, MAX as i32) as i16;
        }
    }
}

// SSE2 is part of the x86-64 baseline. No machine-specific build flags.
// Fixed arrays ensure that each unaligned access spans exactly 16 valid bytes.
#[cfg(target_arch = "x86_64")]
mod kernel {
    use std::arch::x86_64::*;

    #[inline]
    fn features(x: &[i32; 8]) -> __m128i {
        // SAFETY: both halves of the eight-element array are readable.
        unsafe {
            _mm_packs_epi32(
                _mm_loadu_si128(x.as_ptr().cast()),
                _mm_loadu_si128(x.as_ptr().add(4).cast()),
            )
        }
    }

    #[inline]
    pub(crate) fn sum<const N: usize>(w: &[i16; N], x: &[i32; N]) -> i32 {
        const {
            assert!(N % 8 == 0);
        }
        // SAFETY: every chunk holds eight i16 weights. Only SSE2 is required.
        unsafe {
            let mut acc = _mm_setzero_si128();
            for (a, b) in w.as_chunks::<8>().0.iter().zip(x.as_chunks::<8>().0) {
                let weights = _mm_loadu_si128(a.as_ptr().cast());
                acc = _mm_add_epi32(acc, _mm_madd_epi16(weights, features(b)));
            }
            acc = _mm_add_epi32(acc, _mm_srli_si128::<8>(acc));
            _mm_cvtsi128_si32(_mm_add_epi32(acc, _mm_srli_si128::<4>(acc)))
        }
    }

    #[inline]
    pub(crate) fn update<const SHIFT: i32, const MAX: i16, const N: usize>(
        w: &mut [i16; N],
        x: &[i32; N],
        err: i32,
    ) {
        const {
            assert!(N % 8 == 0 && SHIFT >= 1 && SHIFT <= 6 && MAX <= 12288);
        }
        debug_assert!((-65535..=65535).contains(&err));
        debug_assert!(x.iter().all(|v| (-1024..=1024).contains(v)));
        // err is signed 17-bit. Split it into signed low word + carry * 65536.
        // The low 16 product bits disappear before rounding at bit 16+SHIFT.
        // SAFETY: each load/store uses a complete, uniquely borrowed weight row.
        unsafe {
            let low = err as i16;
            let carry = _mm_set1_epi16(((err - low as i32) >> 16) as i16);
            let bias = _mm_set1_epi16(1 << (SHIFT - 1));
            for (a, b) in w
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .zip(x.as_chunks::<8>().0)
            {
                let v = features(b);
                let hi = _mm_add_epi16(
                    _mm_mulhi_epi16(v, _mm_set1_epi16(low)),
                    _mm_mullo_epi16(v, carry),
                );
                let delta = _mm_srai_epi16::<SHIFT>(_mm_add_epi16(hi, bias));
                let next = _mm_add_epi16(_mm_loadu_si128(a.as_ptr().cast()), delta);
                let bounded = _mm_min_epi16(
                    _mm_max_epi16(next, _mm_set1_epi16(-4096)),
                    _mm_set1_epi16(MAX),
                );
                _mm_storeu_si128(a.as_mut_ptr().cast(), bounded);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check<const S: i32, const MAX: i16, const N: usize>() {
        let mut seed = 123u32;
        let mut w = std::array::from_fn::<_, N, _>(|i| if i % 2 == 0 { -4096 } else { MAX });
        let mut reference = w;
        for err in [
            -65535, -32769, -32768, -32767, -1, 0, 1, 32767, 32768, 32769, 65535,
        ]
        .into_iter()
        .chain((-65535..=65535).step_by(13))
        {
            let x = std::array::from_fn(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                match i {
                    0 => -1024,
                    1 => 1024,
                    _ => (seed % 2049) as i32 - 1024,
                }
            });
            assert_eq!(kernel::sum(&w, &x), scalar::sum(&reference, &x));
            update::<S, MAX, N>(&mut w, &x, err);
            scalar::update::<S, MAX, N>(&mut reference, &x, err);
            assert_eq!(w, reference, "error {err}");
        }
    }

    #[test]
    fn packed_matches_integer_reference() {
        check::<2, 8192, 8>();
        check::<5, 4096, 16>();
        check::<3, 8192, 8>();
        check::<4, 8192, 8>();
        check::<5, 8192, 8>();
        check::<6, 8192, 8>();
        check::<4, 4096, 8>();
        check::<4, 4096, 16>();
    }
}
