//! Encode the source parser's choices, not a re-optimised token stream.
//! All match candidates are computed on the already reconstructed scanlines.
use super::{cint, lbucket, matches_at, Coder, Enc, Tok, TokenSearch, CHAIN};
use crate::container::TokenMixer;

pub(crate) const PREFIX: u32 = u32::MAX - 2;
const BUDGET: usize = 2 << 20;

#[derive(Clone)]
pub(super) struct Model {
    mix: TokenMixer,
    raw: Vec<u16>,
}

impl Model {
    pub(super) fn new() -> Self {
        Self {
            mix: TokenMixer::new(),
            raw: vec![32768; 1 << 15],
        }
    }

    // Binarise a non-negative value with a unary exponent and a suffix.
    fn number(
        &mut self,
        c: &mut impl Coder,
        kind: usize,
        class: usize,
        hint: u32,
        value: u32,
    ) -> u32 {
        let v = value + 1;
        let mut n = 0;
        let base = kind as u32 * 65536 + 32768;
        while n < 8 {
            let q = base + 256 * n;
            let k = class as u32;
            let bit = self.mix.event(
                c,
                128 + kind * 32 + n as usize,
                [
                    q,
                    q + k,
                    q + (k >> 1),
                    q + (hint & 255),
                    q + (hint >> 4),
                    q + (hint >> 2),
                    q + (k >> 2),
                    q + (hint & 7) + 8 * k,
                ],
                u32::from((v >> (n + 1)) != 0),
            );
            if bit == 0 {
                break;
            }
            n += 1;
        }
        let mut r = 1;
        for b in (0..n).rev() {
            let q = base + 4096 + n * 1024;
            let k = class as u32;
            let bit = self.mix.event(
                c,
                144 + kind * 32 + b as usize,
                [
                    q + b,
                    q + r,
                    q + k * 16 + b,
                    q + (k >> 1) * 16 + b,
                    q + (hint & 63) * 16 + b,
                    q + (hint >> 4) * 16 + b,
                    q + r + k * 256,
                    q + (k >> 2) * 16 + b,
                ],
                (v >> b) & 1,
            );
            r = 2 * r + bit;
        }
        r - 1
    }

    pub(super) fn code(
        &mut self,
        c: &mut impl Coder,
        d: &[u8],
        prev: &[u16],
        i: usize,
        pm: usize,
        token: Option<Tok>,
        search: TokenSearch,
    ) -> Tok {
        let distance = prev[i] as usize;
        if distance == 0 {
            return Tok::Lit;
        }
        let [ml, next] = search.lengths;
        let (len, dist) = match token {
            Some(Tok::Match(l, d)) => (l, d),
            _ => (0, 0),
        };
        let a = lbucket(ml);
        let b = lbucket(next);
        let dc = distance.ilog2();
        let gap = if next > ml + 1 {
            4
        } else if next > ml {
            3
        } else if next == ml {
            2
        } else if next + 1 == ml {
            1
        } else {
            0
        };
        let pos = (ml.min(18) * 19 + next.min(18)) as u32;
        let run = u32::from(d[i] == d[i + 1])
            + 2 * u32::from(d[i + 1] == d[i + 2])
            + 4 * u32::from(d[i] == 0);
        let shape = (a * 8 + b) as u32;
        let k = (ml.min(18) * 5 + gap) as u32;
        let last = pm as u32;
        let bucket = (a * 5 + gap) as u32;
        let matched = self.mix.event(
            c,
            a * 5 + gap,
            [
                bucket,
                k * 2 + last,
                pos * 2 + last,
                (k * 16 + dc) * 2 + last,
                (bucket * 8 + run) * 2 + last,
                pos * 8 + dc / 2,
                shape * 256 + d[i] as u32,
                (k * 8 + run) * 16 + dc,
            ],
            u32::from(len != 0),
        );
        if matched == 0 {
            return Tok::Lit;
        }
        let at_end = ml + i == d.len();
        let after = if at_end { 0 } else { prev[ml + i] as u32 };
        let before = if ml == 0 { 0 } else { prev[ml + i - 1] as u32 };
        let edge = u32::from(after == 0) + 2 * u32::from(before == 0) + 4 * u32::from(at_end);
        let q = 1 << 20;
        let exact = self.mix.event(
            c,
            48 + a * 2 + pm,
            [
                q + a as u32,
                q + ml as u32,
                q + pos,
                q + k * 16 + dc,
                q + k * 8 + run,
                q + bucket * 8 + edge,
                q + shape * 2 + last,
                q + ml as u32 * 8 + edge,
            ],
            u32::from(len as usize == ml),
        );
        let len = if exact == 1 {
            ml as u32
        } else {
            // Map shorter lengths to distance from the longest match.
            // Longer matches outside the search chain remain representable.
            let off = (ml as u32).wrapping_sub(len).wrapping_sub(1) & 255;
            let diff = self.number(c, 0, a, ml as u32, off);
            assert!(diff < 256, "PNG 匹配长度差越界");
            3 + ((ml as u32).wrapping_sub(4 + diff) & 255)
        };
        assert!(
            (3..=258).contains(&len) && len as usize <= d.len() - i,
            "PNG 匹配长度无效"
        );
        let class = lbucket(len as usize);
        let q = 2 << 20;
        let first = self.mix.event(
            c,
            64 + class * 2 + exact as usize,
            [
                q + class as u32,
                q + len,
                q + len * 2 + exact,
                q + k * 16 + dc,
                q + bucket * 8 + run,
                q + dc * 8 + run,
                q + shape * 2 + last,
                q + len * 8 + run,
            ],
            u32::from(search.rank == 0),
        );
        let rank = if first != 0 {
            0
        } else {
            let n = self.number(
                c,
                1,
                class,
                len,
                if search.rank == u32::MAX {
                    0
                } else {
                    search.rank
                },
            );
            assert!(n < CHAIN as u32, "PNG 匹配排名越界");
            if n == 0 {
                u32::MAX
            } else {
                n
            }
        };
        let dist = if rank == u32::MAX {
            cint(c, &mut self.raw, 0, 15, dist.wrapping_sub(1) & 32767) + 1
        } else if token.is_some() {
            dist
        } else {
            let j = matches_at(d, prev, i, len as usize)
                .nth(rank as usize)
                .expect("PNG 匹配排名无效");
            (i - j) as u32
        };
        Tok::Match(len, dist)
    }
}

// The two legacy candidates can differ in whether a patched zlib stream
// is represented by tokens. Fork only where that decision first diverges.
#[derive(Clone)]
pub(super) struct Trial {
    main: (Enc, Model),
    patched: Option<(Enc, Model)>,
    prefix: Option<Enc>,
}
impl Trial {
    pub(super) fn new() -> Self {
        Self {
            main: (Enc::new(), Model::new()),
            patched: None,
            prefix: None,
        }
    }
    pub(super) fn record(
        &mut self,
        patch: bool,
        d: &[u8],
        prev: &[u16],
        i: usize,
        pm: usize,
        t: Tok,
        s: TokenSearch,
    ) {
        if patch && self.patched.is_none() {
            let start = self.main.0.fork();
            self.patched = Some((self.main.0.fork(), self.main.1.clone()));
            self.prefix = Some(std::mem::replace(&mut self.main.0, start));
        }
        let used = self.prefix.as_ref().map_or(0, |p| p.cost().0);
        let record = |(enc, m): &mut (Enc, Model)| {
            if used + enc.cost().0 < BUDGET {
                m.code(enc, d, prev, i, pm, Some(t), s);
            }
        };
        if !patch {
            record(&mut self.main);
        }
        if let Some(candidate) = &mut self.patched {
            record(candidate);
        }
    }
    pub(super) fn finish(self, alt: bool) -> Option<Vec<u8>> {
        let (tail, _) = if alt {
            self.patched.unwrap_or(self.main)
        } else {
            self.main
        };
        let stream = if let Some(mut start) = self.prefix {
            start.commit(tail);
            start
        } else {
            tail
        };
        (stream.cost().0 < BUDGET).then(|| stream.finish())
    }
}

#[cfg(test)]
mod tests {
    use super::super::MatchModel;
    use super::*;
    use crate::ac::Dec;

    #[test]
    fn all_exceptions_and_distances_roundtrip() {
        let (mut writer, mut enc) = (Model::new(), Enc::new());
        let data = vec![55; 32768 + 258];
        let prev = MatchModel::new().build_prev(&data, false);
        let i = 32768;
        // A full 32 KiB reference is outside the bounded candidate list.
        // Check all 256 lengths, including overlapping and non-first matches.
        let refs = [1, 2, 128, 129, 32768];
        let cases = (3u32..=258)
            .map(|l| (l, refs[l as usize % 5]))
            .chain([(3, 32768), (258, 1)]);
        for (l, d) in cases.clone() {
            let t = Some(Tok::Match(l, d));
            let s = TokenSearch::new(&data, &prev, i, t, 3);
            writer.code(&mut enc, &data, &prev, i, 0, t, s);
        }
        let buf = enc.finish();
        let (mut reader, mut dec) = (Model::new(), Dec::new(&buf));
        let s = TokenSearch::new(&data, &prev, i, None, 3);
        for (l, d) in cases {
            assert!(
                matches!(reader.code(&mut dec,&data,&prev,i,0,None,s), Tok::Match(a,b) if (a,b)==(l,d))
            );
        }
        assert!(dec.complete());
    }

    #[test]
    fn patch_branch_uses_the_correct_prefix_and_state() {
        let data: Vec<_> = (0..700).map(|i| (i % 5) as u8).collect();
        let prev = MatchModel::new().build_prev(&data, true);
        for choose in [false, true] {
            let (mut trial, mut model, mut enc) = (Trial::new(), Model::new(), Enc::new());
            for i in 0..data.len() {
                let patch = (123..277).contains(&i) || i == 601;
                let t = if i >= 5 && i + 4 <= data.len() && i % 3 == 1 {
                    Tok::Match(4, 5)
                } else {
                    Tok::Lit
                };
                let s = TokenSearch::new(&data, &prev, i, Some(t), 4);
                trial.record(patch, &data, &prev, i, 0, t, s);
                if !patch || choose {
                    model.code(&mut enc, &data, &prev, i, 0, Some(t), s);
                }
            }
            assert_eq!(trial.finish(choose).unwrap(), enc.finish());
        }
    }

    #[test]
    fn all_length_deltas_including_longer_than_local_best() {
        let (mut w, mut enc) = (Model::new(), Enc::new());
        for n in 0..=255 {
            w.number(&mut enc, 0, 5, 22, n);
        }
        let buf = enc.finish();
        let (mut r, mut dec) = (Model::new(), Dec::new(&buf));
        for n in 0..=255 {
            assert_eq!(r.number(&mut dec, 0, 5, 22, 0), n);
        }
        assert!(dec.complete());
    }
}
