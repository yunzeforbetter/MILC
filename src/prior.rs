//! Inference for the frozen conditional residual prior. This blob is a codec
//! constant, not user input. Row-major signed bytes followed by little-endian
//! i32 biases per layer. See tools/train_prior.py for the training recipe.
const MODEL: &[u8; 1864] = include_bytes!("prior.bin");
pub(crate) const BATCH: usize = 12288;

pub(crate) struct Layer<const I: usize, const O: usize> {
    pub weights: [[i8; I]; O],
    pub bias: [i32; O],
}
impl<const I: usize, const O: usize> Layer<I, O> {
    const fn read(start: usize) -> Self {
        let mut weights = [[0; I]; O];
        let mut bias = [0; O];
        let mut row = 0;
        while row < O {
            let mut col = 0;
            while col < I {
                weights[row][col] = MODEL[start + row * I + col] as i8;
                col += 1;
            }
            let p = start + I * O + 4 * row;
            bias[row] = i32::from_le_bytes([MODEL[p], MODEL[p + 1], MODEL[p + 2], MODEL[p + 3]]);
            row += 1;
        }
        Self { weights, bias }
    }

    #[inline]
    fn apply<const MIN: i32>(&self, input: &[i8; I]) -> [i8; O] {
        std::array::from_fn(|i| {
            let mut sum = self.bias[i] + 32;
            for (&x, &w) in input.iter().zip(&self.weights[i]) {
                sum += i32::from(x) * i32::from(w);
            }
            (sum >> 6).clamp(MIN, 127) as i8
        })
    }
}

pub(crate) static FIRST: Layer<16, 32> = Layer::read(0);
pub(crate) static HIDDEN: Layer<32, 32> = Layer::read(32 * (16 + 4));
pub(crate) static OUT: Layer<32, 2> = Layer::read(32 * (16 + 4) + 32 * (32 + 4));

#[inline]
pub(crate) fn infer(input: &[i8; 16]) -> [i8; 2] {
    OUT.apply::<-128>(&HIDDEN.apply::<0>(&FIRST.apply::<0>(input)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};
    #[test]
    fn frozen_model_identity_and_numpy_vectors() {
        assert_eq!(
            format!("{:x}", Sha256::digest(MODEL)),
            "4d9793d3f42d8d4bb94ab30bfbb5d6464400517df7a4478bc65947a506c200c5"
        );
        for (features, expected) in [
            ([-128; 16], [-72, -6]),
            ([127; 16], [115, -36]),
            ([0; 16], [0, -56]),
            (
                [
                    -127, 0, 127, -25, 32, 5, -127, 30, 90, -70, 12, -3, 27, 16, -36, 32,
                ],
                [-72, 36],
            ),
            (
                [
                    0, -7, 14, -21, 28, -35, 42, -49, 56, -63, 70, -77, 84, -91, 98, -105,
                ],
                [-7, -6],
            ),
        ] {
            assert_eq!(infer(&features), expected);
        }
    }
}
