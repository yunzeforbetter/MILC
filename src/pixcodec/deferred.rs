//! The image mode search ranks only the primary stream. Buffer its exact
//! decisions on bounded frames, then train the secondary models just once.
use super::{detail, Coder, Dec, Enc, Img, Job};

// At most four 22-byte symbols and three interleaved copy flags per pixel.
// Large frames use the original streaming path. No image-sized log is kept
// across frames. A header before the first symbol goes to all streams live.
pub(super) const MAX_PIXELS: usize = 65_536;

pub(super) trait ImageCoder: Coder {
    fn sample(&mut self, _pos: usize, _channel: usize, _base: i32, _reference: i32) {}
}
impl ImageCoder for Enc {}
impl ImageCoder for Dec<'_> {}

struct Symbol {
    p: [u16; 8],
    pos: u16,
    channel: u8,
    base: u8,
    reference: u8,
    wire: u8,
}

#[derive(Default)]
pub(super) struct Log {
    symbols: Vec<Symbol>,
    // Number of preceding symbols, bit and probability. Copy flags can
    // occur between two symbols and after the last one.
    flags: Vec<(u32, u32, u32)>,
}

pub(super) struct Recorder<'a> {
    stream: &'a mut Enc,
    log: &'a mut Log,
    remaining: usize,
}

impl ImageCoder for Recorder<'_> {
    #[inline]
    fn sample(&mut self, pos: usize, channel: usize, base: i32, reference: i32) {
        debug_assert_eq!(self.remaining, 0);
        debug_assert!(pos < MAX_PIXELS && channel < 4);
        debug_assert!((0..=255).contains(&base) && (0..=255).contains(&reference));
        self.log.symbols.push(Symbol {
            p: [0; 8],
            pos: pos as u16,
            channel: channel as u8,
            base: base as u8,
            reference: reference as u8,
            wire: 0,
        });
        self.remaining = 8;
    }
}

impl Coder for Recorder<'_> {
    #[inline]
    fn code(&mut self, bit: u32, p: u32) -> u32 {
        if self.remaining != 0 {
            let s = self.log.symbols.last_mut().unwrap();
            debug_assert!((1..65536).contains(&p));
            s.p[8 - self.remaining] = p as u16;
            s.wire = (s.wire << 1) | bit as u8;
            self.remaining -= 1;
        } else if self.log.symbols.is_empty() {
            return self.stream.code(bit, p);
        } else {
            self.log.flags.push((self.log.symbols.len() as u32, bit, p));
        }
        self.stream.code_primary(bit, p)
    }

    fn exceeded_budget(&self) -> bool {
        self.stream.exceeded_budget()
    }
}

impl Log {
    pub(super) fn record<'a>(&'a mut self, stream: &'a mut Enc) -> Recorder<'a> {
        Recorder {
            stream,
            log: self,
            remaining: 0,
        }
    }

    pub(super) fn replay(
        self,
        stream: &mut Enc,
        mixer: &mut detail::Mixer,
        img: &Img,
        st: &[f32; 4096],
        job: &Job,
    ) -> Result<(), String> {
        if let Some(deep) = &mut mixer.multiscale {
            deep.begin_image();
        }
        let mut c = stream.secondary();
        let mut flags = self.flags.into_iter().peekable();
        for (i, s) in self.symbols.into_iter().enumerate() {
            if i % 1024 == 0 {
                job.check()?;
            }
            while flags.peek().is_some_and(|v| v.0 as usize == i) {
                let (_, bit, p) = flags.next().unwrap();
                c.code(bit, p);
            }
            let pos = s.pos as usize;
            let k = s.channel as usize;
            mixer.prepare(
                img,
                s.reference as i32,
                pos % img.w,
                pos / img.w,
                k,
                s.base as i32,
            );
            // The shared palette can flip each wire bit independently.
            // Recover its polarity from the committed logical residual.
            let logical = img.r[k][pos];
            let mut cur = 1;
            for (b, wire_p) in s.p.into_iter().enumerate() {
                let bit = u32::from((logical >> (7 - b)) & 1);
                let flip = u32::from(((logical ^ s.wire) >> (7 - b)) & 1);
                let p = if flip == 0 {
                    wire_p as u32
                } else {
                    65536 - wire_p as u32
                };
                refine(mixer, &mut c, bit, flip, p, k, b, cur, st);
                cur = cur * 2 + bit as usize;
            }
            mixer.observe(img.v[k][pos]);
        }
        for (_, bit, p) in flags {
            c.code(bit, p);
        }
        Ok(())
    }
}

// Shared by direct encoding, decoding and replay. A stream may skip a
// confident bit without skipping the channel's final observe step.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn refine<C: Coder>(
    detail: &mut detail::Mixer,
    c: &mut C,
    logical: u32,
    flip: u32,
    p: u32,
    k: usize,
    bitpos: usize,
    cur: usize,
    st: &[f32; 4096],
) -> u32 {
    let probability = |q| if flip == 0 { q } else { 65536 - q };
    if (16..=65520).contains(&p) {
        let calibrated = detail.predict(p, k, bitpos, cur, st);
        let bit = if let Some(net) = &mut detail.network {
            let gated = net.predict(p, calibrated, bitpos, cur, st, detail.evidence);
            let v = if let Some(deep) = &mut detail.multiscale {
                let q = deep.predict(gated, calibrated, bitpos, cur, st);
                let v = if let Some(banks) = &mut detail.bands {
                    let local = banks.predict([p, calibrated, gated, q], bitpos, cur, st);
                    let v = if let Some(packets) = &mut detail.packets {
                        let [tree, shared, selected] = packets.predict([p, calibrated, gated, q, local], bitpos, cur, st);
                        let probs = [p, calibrated, gated, q, local, tree, shared, selected].map(probability);
                        let v = if let Some(m) = &mut packets.texture {
                            let t = m.predict(tree, selected, bitpos, cur, st).map(probability);
                            let v = c.code_texture(logical ^ flip, probs, t) ^ flip;
                            m.update(v);
                            v
                        } else {
                            c.code_packet(logical ^ flip, probs) ^ flip
                        };
                        packets.update(v);
                        v
                    } else {
                        let probs = [p, calibrated, gated, q, local].map(probability);
                        c.code_bands(logical ^ flip, probs) ^ flip
                    };
                    banks.update(v);
                    v
                } else {
                    c.code_multiscale(
                        logical ^ flip,
                        probability(p),
                        probability(calibrated),
                        probability(gated),
                        probability(q),
                    ) ^ flip
                };
                deep.update(v);
                v
            } else {
                c.code_gated(
                    logical ^ flip,
                    probability(p),
                    probability(calibrated),
                    probability(gated),
                ) ^ flip
            };
            net.update(v);
            v
        } else {
            c.code_pair(logical ^ flip, probability(p), probability(calibrated)) ^ flip
        };
        detail.update(bit);
        bit
    } else {
        c.code(logical ^ flip, probability(p)) ^ flip
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixcodec::{mix, Encoder, Model, ModelKind, CONTEXTS};

    // Check every stream, including losers. Exercise flags before, between
    // and after symbols, individual palette flips, skips and the last u16 position.
    #[test]
    fn replay_matches_live_streams_across_frames() {
        let job = Job::new();
        let st = Model::<CONTEXTS>::new(ModelKind::Adaptive).st;
        let mut img = Img::new(256, 256);
        for k in 0..4 {
            for p in 0..MAX_PIXELS {
                img.v[k][p] = mix((p * 4 + k) as u32) as u8;
                img.r[k][p] = mix((p * 4 + k + 7) as u32) as u8;
            }
        }
        for (shared, bands, packets) in [
            (false, false, false), (true, false, false), (true, true, false), (true, true, true),
        ] {
            let mut direct = Enc::new();
            let mut delayed = Enc::new();
            let mut live = if packets {
                direct.enable_texture(8);
                delayed.enable_texture(8);
                detail::Mixer::with_texture(8, true)
            } else if bands {
                direct.enable_bands();
                delayed.enable_bands();
                detail::Mixer::with_bands()
            } else {
                direct.enable_multiscale();
                delayed.enable_multiscale();
                detail::Mixer::with_multiscale(shared)
            };
            let mut replay = live.clone();
            for frame in 0..3 {
                let mut log = Log::default();
                let mut expected = direct.fork();
                let mut actual = delayed.fork();
                live.multiscale.as_mut().unwrap().begin_image();
                {
                    let mut recorder = log.record(&mut actual);
                    let flags = |a: &mut Enc, b: &mut Recorder<'_>| {
                        for (bit, p) in [(1, 8192), (0, 32456), (1, 1100)] {
                            a.code(bit, p);
                            b.code(bit, p);
                        }
                    };
                    flags(&mut expected, &mut recorder);
                    if frame != 1 {
                        for pos in (0..99).chain([256, 257, MAX_PIXELS - 1]) {
                            for k in 0..4 {
                                let base = ((pos + k + frame) & 255) as i32;
                                live.prepare(&img, 73, pos % 256, pos / 256, k, base);
                                recorder.sample(pos, k, base, 73);
                                let mut cur = 1;
                                for (b, p) in [2, 16, 65520, 65534, 700, 15, 65521, 50000]
                                    .into_iter()
                                    .enumerate()
                                {
                                    let bit = u32::from((img.r[k][pos] >> (7 - b)) & 1);
                                    let flip = mix((pos * 32 + k * 8 + b) as u32) & 1;
                                    refine(&mut live, &mut expected, bit, flip, p, k, b, cur, st);
                                    recorder
                                        .code(bit ^ flip, if flip == 0 { p } else { 65536 - p });
                                    cur = 2 * cur + bit as usize;
                                }
                                live.observe(img.v[k][pos]);
                            }
                            flags(&mut expected, &mut recorder);
                        }
                    }
                }
                assert_eq!(expected.cost(), actual.cost());
                log.replay(&mut actual, &mut replay, &img, st, &job)
                    .unwrap();
                assert_eq!(expected.cost(), actual.cost());
                direct.commit(expected);
                delayed.commit(actual);
                for model in [&mut live, &mut replay] {
                    if let Some(packets) = &mut model.packets {
                        packets.remember(&img, &job).unwrap();
                    }
                }
            }
            assert_eq!(direct.finish_all(), delayed.finish_all());
        }
    }

    #[test]
    fn bounded_log_and_cancelled_trial_preserve_the_live_model() {
        let mut encoder = Encoder::new(false);
        encoder.enable_multiscale(true);
        let stopped = Job::new();
        stopped.cancel();
        let mut stream = encoder.enc.fork();
        let mut img = Img::new(1, 1);
        assert!(encoder
            .trial_image(&mut stream, &mut img, &stopped, None)
            .is_err());
        assert!(encoder.model.detail.is_some());
        let mut stream = encoder.enc.fork();
        let (_, log) = encoder
            .trial_image(&mut stream, &mut img, &Job::new(), None)
            .unwrap();
        let log = log.unwrap();
        assert!(log
            .replay(
                &mut stream,
                encoder.model.detail.as_mut().unwrap(),
                &img,
                encoder.model.st,
                &stopped
            )
            .is_err());
        let mut large = Img::new(257, 256);
        let mut limited = encoder.enc.fork();
        limited.limit(0);
        let (model, log) = encoder
            .trial_image(&mut limited, &mut large, &Job::new(), None)
            .unwrap();
        assert!(log.is_none() && model.detail.is_some() && limited.exceeded_budget());
    }
}
