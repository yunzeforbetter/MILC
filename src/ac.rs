//! 32 位二进制算术编码器（概率为 16 位精度的“比特为 1”的概率）。

use crate::job::PacketMode;

pub trait Coder {
    /// 编码端写入 bit 并原样返回；解码端忽略 bit，返回解出的比特。
    fn code(&mut self, bit: u32, p: u32) -> u32;

    // Decoders follow only the last (selected) probability. The encoder
    // evaluates candidates without changing the logical bit or trial cost.
    #[inline]
    fn code_pair(&mut self, bit: u32, _baseline: u32, detail: u32) -> u32 {
        self.code(bit, detail)
    }

    #[inline]
    fn code_gated(&mut self, bit: u32, _base: u32, _detail: u32, gated: u32) -> u32 {
        self.code(bit, gated)
    }

    #[inline]
    fn code_multiscale(&mut self, bit: u32, _base: u32, _detail: u32, _gated: u32, deep: u32) -> u32 {
        self.code(bit, deep)
    }

    #[inline]
    fn code_bands(&mut self, bit: u32, probabilities: [u32; 5]) -> u32 {
        self.code(bit, probabilities[4])
    }

    #[inline]
    fn code_packet(&mut self, bit: u32, probabilities: [u32; 8]) -> u32 {
        self.code(bit, probabilities[7])
    }

    #[inline]
    fn code_texture(&mut self, bit: u32, _packet: [u32; 8], textures: [u32; 8]) -> u32 {
        self.code(bit, textures[6])
    }

    fn exceeded_budget(&self) -> bool {
        false
    }
}

#[derive(Clone)]
struct Range {
    x1: u32,
    x2: u32,
    out: Vec<u8>,
}

impl Range {
    fn fork(&self) -> Self {
        Self { x1: self.x1, x2: self.x2, out: Vec::new() }
    }

    fn commit(&mut self, branch: Self) {
        self.x1 = branch.x1;
        self.x2 = branch.x2;
        self.out.extend_from_slice(&branch.out);
    }

    fn finish(mut self) -> Vec<u8> {
        for _ in 0..4 {
            self.out.push((self.x1 >> 24) as u8);
            self.x1 <<= 8;
        }
        self.out
    }
    #[inline]
    fn code(&mut self, bit: u32, p: u32) {
        let xmid = self.x1 + (((self.x2 - self.x1) as u64 * p as u64) >> 16) as u32;
        if bit == 1 {
            self.x2 = xmid
        } else {
            self.x1 = xmid + 1
        }
        while (self.x1 ^ self.x2) & 0xff00_0000 == 0 {
            self.out.push((self.x2 >> 24) as u8);
            self.x1 <<= 8;
            self.x2 = (self.x2 << 8) | 255;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stream {
    Primary,
    Detail,
    Gated,
    Multiscale,
    Bands,
    Packet(PacketMode),
    Texture(usize),
}

#[derive(Clone)]
pub struct Enc {
    primary: Range,
    detail: Option<Range>,
    gated: Option<Range>,
    multiscale: Option<Range>,
    bands: Option<Range>,
    packets: [Option<Range>; 3],
    textures: Option<Box<[Option<Range>; 8]>>,
    budget: usize,
}

impl Enc {
    pub fn new() -> Self {
        Self { primary: Range { x1: 0, x2: u32::MAX, out: Vec::new() }, detail: None, gated: None, multiscale: None, bands: None, packets: [None, None, None], textures: None, budget: usize::MAX }
    }

    pub(crate) fn enable_detail(&mut self) {
        debug_assert!(self.primary.out.is_empty() && self.primary.x2 == u32::MAX && self.primary.x1 == 0);
        self.detail = Some(self.primary.fork());
    }

    pub(crate) fn enable_gated(&mut self) {
        self.enable_detail();
        self.gated = Some(self.primary.fork());
    }

    pub(crate) fn enable_multiscale(&mut self) {
        self.enable_gated();
        self.multiscale = Some(self.primary.fork());
    }

    pub(crate) fn enable_bands(&mut self) {
        self.enable_multiscale();
        self.bands = Some(self.primary.fork());
    }

    pub(crate) fn bands_len(&self) -> Option<usize> {
        self.bands.as_ref().map(|r| r.out.len())
    }

    const PACKETS: [PacketMode; 3] = [PacketMode::Tree, PacketMode::Shared, PacketMode::Joint];

    pub(crate) fn enable_packet(&mut self, mode: PacketMode) {
        self.enable_bands();
        self.packets = Self::PACKETS.map(|m| {
            (m == mode || mode == PacketMode::Auto).then(|| self.primary.fork())
        });
    }

    pub(crate) fn enable_texture(&mut self, count: usize) {
        self.enable_packet(PacketMode::Auto);
        self.textures = Some(Box::new(std::array::from_fn(|i| (i < count).then(|| self.primary.fork()))));
    }

    pub(crate) fn texture_sizes(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.textures.iter().flat_map(|t| t.iter().enumerate())
            .filter_map(|(i, r)| r.as_ref().map(|r| (i, r.out.len())))
    }

    pub(crate) fn packet_sizes(&self) -> impl Iterator<Item = (PacketMode, usize)> + '_ {
        Self::PACKETS.into_iter().zip(&self.packets)
            .filter_map(|(m, r)| r.as_ref().map(|s| (m, s.out.len())))
    }

    // Follow the original template search and budget for every stream.
    pub(crate) fn fork(&self) -> Self {
        Self { primary: self.primary.fork(), detail: self.detail.as_ref().map(Range::fork), gated: self.gated.as_ref().map(Range::fork), multiscale: self.multiscale.as_ref().map(Range::fork), bands: self.bands.as_ref().map(Range::fork), textures: self.textures.as_ref().map(|t| Box::new(t.each_ref().map(|r| r.as_ref().map(Range::fork)))),
            packets: self.packets.each_ref().map(|r| r.as_ref().map(Range::fork)), budget: usize::MAX }
    }

    pub(crate) fn limit(&mut self, bytes: usize) {
        self.budget = bytes;
    }

    pub(crate) fn cost(&self) -> (usize, std::cmp::Reverse<u32>) {
        (self.primary.out.len(), std::cmp::Reverse(self.primary.x2 - self.primary.x1))
    }

    pub(crate) fn commit(&mut self, branch: Self) {
        self.primary.commit(branch.primary);
        debug_assert_eq!(self.detail.is_some(), branch.detail.is_some());
        if let (Some(dest), Some(src)) = (&mut self.detail, branch.detail) {
            dest.commit(src);
        }
        debug_assert_eq!(self.textures.is_some(), branch.textures.is_some());
        if let (Some(dest), Some(src)) = (&mut self.textures, branch.textures) {
            for (a, b) in dest.iter_mut().zip(*src) {
                if let (Some(a), Some(b)) = (a, b) {
                    a.commit(b);
                }
            }
        }
        for (dest, src) in self.packets.iter_mut().zip(branch.packets) {
            debug_assert_eq!(dest.is_some(), src.is_some());
            if let (Some(dest), Some(src)) = (dest, src) {
                dest.commit(src);
            }
        }
        debug_assert_eq!(self.bands.is_some(), branch.bands.is_some());
        if let (Some(dest), Some(src)) = (&mut self.bands, branch.bands) {
            dest.commit(src);
        }
        debug_assert_eq!(self.multiscale.is_some(), branch.multiscale.is_some());
        if let (Some(dest), Some(src)) = (&mut self.multiscale, branch.multiscale) {
            dest.commit(src);
        }
        debug_assert_eq!(self.gated.is_some(), branch.gated.is_some());
        if let (Some(dest), Some(src)) = (&mut self.gated, branch.gated) {
            dest.commit(src);
        }
    }

    #[cfg(test)]
    pub(crate) fn finish_all(self) -> [Option<Vec<u8>>; 16] {
        let [tree, shared, joint] = self.packets;
        let [dict, remote, deep, regions, learned, direct, atlas, conditional] = *self.textures.unwrap_or_default();
        [Some(self.primary), self.detail, self.gated, self.multiscale, self.bands, tree, shared, joint,
            dict, remote, deep, regions, learned, direct, atlas, conditional].map(|r| r.map(Range::finish))
    }

    #[cfg(test)]
    pub(crate) fn finish_multiscale(self) -> Vec<u8> {
        self.multiscale.unwrap().finish()
    }

    pub(crate) fn multiscale_len(&self) -> Option<usize> {
        self.multiscale.as_ref().map(|d| d.out.len())
    }

    pub(crate) fn gated_len(&self) -> Option<usize> {
        self.gated.as_ref().map(|d| d.out.len())
    }

    pub(crate) fn detail_len(&self) -> Option<usize> {
        self.detail.as_ref().map(|d| d.out.len())
    }

    pub(crate) fn select_shortest(&mut self) -> Stream {
        // All headers and finalizers cost the same. Visit in format order,
        // keeping the older stream on ties. Budgets always use the primary.
        let mut selected = Stream::Primary;
        for (kind, stream) in [
            (Stream::Detail, self.detail.take()),
            (Stream::Gated, self.gated.take()),
            (Stream::Multiscale, self.multiscale.take()),
            (Stream::Bands, self.bands.take()),
        ].into_iter().chain(Self::PACKETS.map(Stream::Packet).into_iter().zip(
            self.packets.iter_mut().map(Option::take)
        )).chain(self.textures.take().into_iter().flat_map(|t| (*t).into_iter().enumerate())
            .map(|(i, r)| (Stream::Texture(i), r))) {
            if let Some(candidate) = stream {
                if candidate.out.len() < self.primary.out.len() {
                    self.primary = candidate;
                    selected = kind;
                }
            }
        }
        selected
    }

    pub fn finish(self) -> Vec<u8> {
        self.primary.finish()
    }
}

impl Default for Enc {
    fn default() -> Self {
        Self::new()
    }
}

impl Coder for Enc {
    fn exceeded_budget(&self) -> bool {
        self.primary.out.len() > self.budget
    }

    #[inline]
    fn code(&mut self, bit: u32, p: u32) -> u32 {
        self.code_pair(bit, p, p)
    }

    #[inline]
    fn code_pair(&mut self, bit: u32, p: u32, detail: u32) -> u32 {
        self.code_gated(bit, p, detail, detail)
    }

    #[inline]
    fn code_gated(&mut self, bit: u32, p: u32, detail: u32, gated: u32) -> u32 {
        self.code_multiscale(bit, p, detail, gated, gated)
    }

    #[inline]
    fn code_multiscale(&mut self, bit: u32, p: u32, detail: u32, gated: u32, deep: u32) -> u32 {
        self.code_primary(bit, p);
        self.secondary().code_multiscale(bit, p, detail, gated, deep)
    }

    #[inline]
    fn code_bands(&mut self, bit: u32, probabilities: [u32; 5]) -> u32 {
        self.code_primary(bit, probabilities[0]);
        self.secondary().code_bands(bit, probabilities)
    }

    #[inline]
    fn code_packet(&mut self, bit: u32, probabilities: [u32; 8]) -> u32 {
        self.code_primary(bit, probabilities[0]);
        self.secondary().code_packet(bit, probabilities)
    }

    #[inline]
    fn code_texture(&mut self, bit: u32, packet: [u32; 8], textures: [u32; 8]) -> u32 {
        self.code_primary(bit, packet[0]);
        self.secondary().code_texture(bit, packet, textures)
    }
}

// During a deferred image trial the primary stream determines the winner.
// Replay must advance only the other streams, leaving that exact cost intact.
impl Enc {
    #[inline]
    pub(crate) fn code_primary(&mut self, bit: u32, p: u32) -> u32 {
        self.primary.code(bit, p);
        bit
    }

    pub(crate) fn secondary(&mut self) -> impl Coder + '_ {
        Secondary(self)
    }
}

struct Secondary<'a>(&'a mut Enc);

impl Coder for Secondary<'_> {
    #[inline]
    fn code(&mut self, bit: u32, p: u32) -> u32 {
        self.code_multiscale(bit, p, p, p, p)
    }

    #[inline]
    fn code_gated(&mut self, bit: u32, p: u32, detail: u32, gated: u32) -> u32 {
        self.code_multiscale(bit, p, detail, gated, gated)
    }

    #[inline]
    fn code_multiscale(&mut self, bit: u32, _p: u32, detail: u32, gated: u32, deep: u32) -> u32 {
        self.code_bands(bit, [_p, detail, gated, deep, deep])
    }

    #[inline]
    fn code_bands(&mut self, bit: u32, [_, detail, gated, deep, local]: [u32; 5]) -> u32 {
        self.code_packet(bit, [0, detail, gated, deep, local, local, local, local])
    }

    #[inline]
    fn code_packet(&mut self, bit: u32, packet: [u32; 8]) -> u32 {
        self.code_texture(bit, packet, [packet[7]; 8])
    }

    #[inline]
    fn code_texture(&mut self, bit: u32, packet: [u32; 8], textures: [u32; 8]) -> u32 {
        if let Some(ranges) = &mut self.0.textures {
            for (range, prob) in ranges.iter_mut().zip(textures) {
                if let Some(r) = range {
                    r.code(bit, prob);
                }
            }
        }
        let [_, detail, gated, deep, local, tree, shared, joint] = packet;
        for (range, prob) in self.0.packets.iter_mut().zip([tree, shared, joint]) {
            if let Some(r) = range {
                r.code(bit, prob);
            }
        }
        if let Some(d) = &mut self.0.bands {
            d.code(bit, local);
        }
        if let Some(d) = &mut self.0.multiscale {
            d.code(bit, deep);
        }
        if let Some(g) = &mut self.0.gated {
            g.code(bit, gated);
        }
        if let Some(d) = &mut self.0.detail {
            d.code(bit, detail);
        }
        bit
    }
}

pub struct Dec<'a> {
    x1: u32,
    x2: u32,
    x: u32,
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Dec<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        let mut d = Dec { x1: 0, x2: 0xffff_ffff, x: 0, buf, pos: 0 };
        for _ in 0..4 {
            d.x = (d.x << 8) | d.next() as u32;
        }
        d
    }

    pub(crate) fn complete(&self) -> bool {
        self.pos == self.buf.len() && self.x == self.x1
    }

    pub(crate) fn overread(&self) -> bool {
        self.pos > self.buf.len()
    }

    #[inline]
    fn next(&mut self) -> u8 {
        let b = self.buf.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        b
    }
}

impl<'a> Coder for Dec<'a> {
    #[inline]
    fn code(&mut self, _bit: u32, p: u32) -> u32 {
        let xmid = self.x1 + (((self.x2 - self.x1) as u64 * p as u64) >> 16) as u32;
        let bit = if self.x <= xmid { 1 } else { 0 };
        if bit == 1 {
            self.x2 = xmid
        } else {
            self.x1 = xmid + 1
        }
        while (self.x1 ^ self.x2) & 0xff00_0000 == 0 {
            self.x1 <<= 8;
            self.x2 = (self.x2 << 8) | 255;
            self.x = (self.x << 8) | self.next() as u32;
        }
        bit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_stream_uses_original_budget_and_commits_only_the_winning_fork() {
        let mut twin = Enc::new();
        twin.enable_detail();
        let mut control = Enc::new();
        let mut reference = Enc::new();
        for i in 0..5 {
            let mut a = twin.fork();
            let mut b = control.fork();
            let mut discarded = twin.fork();
            a.limit(4);
            b.limit(4);
            for j in 0..257 {
                let bit = (i + j) % 2;
                let calibrated = if bit == 1 { 64000 } else { 1536 };
                a.code_pair(bit, 32768, calibrated);
                b.code(bit, 32768);
                discarded.code_pair(1-bit, 16384, 32768);
                reference.code(bit, calibrated);
                assert_eq!(a.exceeded_budget(), b.exceeded_budget());
                assert_eq!(a.cost(), b.cost());
            }
            twin.commit(a);
            control.commit(b);
            assert_eq!(twin.primary.out, control.primary.out);
        }
        assert_eq!(twin.select_shortest(), Stream::Detail);
        assert_eq!(twin.finish(), reference.finish());
    }

    #[test]
    fn gated_forks_follow_control_bits_and_break_ties_toward_old_streams() {
        for (p, wins) in [(64, true), (8192, false), (62000, false)] {
            let mut original = Enc::new();
            original.enable_gated();
            let mut expected = Enc::new();
            for i in 0..3 {
                let mut branch = original.fork();
                let mut rejected = original.fork();
                for j in 0..256 {
                    let bit = (i + j) % 2;
                    let odds = |x| if bit == 0 { x } else { 65536 - x };
                    branch.code_gated(bit, 32768, odds(8192), odds(p));
                    rejected.code_gated(1 - bit, 32768, odds(8192), odds(p));
                    expected.code(bit, odds(p.min(8192)));
                    if j % 3 == 0 {
                        branch.code(bit, 40001);
                        expected.code(bit, 40001);
                    }
                }
                original.commit(branch);
            }
            assert_eq!(original.select_shortest(), if wins { Stream::Gated } else { Stream::Detail });
            assert_eq!(original.finish(), expected.finish());
        }
    }

    #[test]
    fn multiscale_requires_strict_win_and_follows_every_committed_bit() {
        for (deep, selected) in [(16, true), (4096, false), (61000, false)] {
            let mut all = Enc::new();
            all.enable_multiscale();
            let mut reference = Enc::new();
            for i in 0..4 {
                let mut trial = all.fork();
                let mut dropped = all.fork();
                for j in 0..200 {
                    let bit = (i + j) & 1;
                    let prob = |p| if bit != 0 { 65536 - p } else { p };
                    trial.code_multiscale(bit, 32768, prob(8100), prob(4096), prob(deep));
                    reference.code(bit, prob(deep.min(4096)));
                    dropped.code_multiscale(bit ^ 1, 32768, 32768, 32768, 32768);
                    if j % 5 == 0 {
                        trial.code(bit, 45000);
                        reference.code(bit, 45000);
                    }
                }
                all.commit(trial);
            }
            assert_eq!(all.select_shortest(), if selected { Stream::Multiscale } else { Stream::Gated });
            assert_eq!(all.finish(), reference.finish());
        }
    }

    #[test]
    fn bands_follow_committed_controls_and_keep_older_model_on_ties() {
        for (local, expected) in [(32, Stream::Bands), (8192, Stream::Multiscale), (60000, Stream::Multiscale)] {
            let mut enc = Enc::new();
            enc.enable_bands();
            let mut reference = Enc::new();
            for index in 0..3 {
                let mut keep = enc.fork();
                let mut drop = enc.fork();
                for j in 0..257 {
                    let bit = (index + j) % 2;
                    let odds = |v| if bit == 0 { v } else { 65536 - v };
                    keep.code_bands(bit, [32768, 32768, 32768, odds(8192), odds(local)]);
                    drop.code_bands(bit ^ 1, [2056; 5]);
                    reference.code(bit, odds(8192.min(local)));
                    if j % 7 == 0 {
                        keep.code(bit, 1986);
                        reference.code(bit, 1986);
                    }
                }
                enc.commit(keep);
            }
            assert_eq!(enc.select_shortest(), expected);
            assert_eq!(enc.finish(), reference.finish());
        }
    }

    #[test]
    fn texture_ties_keep_prior_and_every_prefix_can_win() {
        for winner in 0..=8 {
            let mut enc = Enc::new();
            enc.enable_texture(8);
            let mut branch = enc.fork();
            for _ in 0..4096 {
                let mut probs = [32768; 8];
                if winner < 8 {
                    probs[winner] = 128;
                }
                branch.code_texture(0, [32768; 8], probs);
                branch.code(1, 50000);
            }
            enc.commit(branch);
            assert_eq!(enc.select_shortest(), if winner < 8 { Stream::Texture(winner) } else { Stream::Primary });
        }
    }

    #[test]
    fn packet_fork_tie_and_mixed_controls() {
        for (error, expected) in [(16, Stream::Packet(PacketMode::Joint)), (4096, Stream::Bands), (62000, Stream::Bands)] {
            let mut enc = Enc::new();
            enc.enable_packet(PacketMode::Auto);
            let mut reference = Enc::new();
            for n in 0..4 {
                let mut branch = enc.fork();
                let mut rejected = enc.fork();
                for i in 0..128 {
                    let bit = (n + i) & 1;
                    let odds = |v| if bit == 0 { v } else { 65536 - v };
                    branch.code_packet(bit, [32768, 32768, 32768, 32768, odds(4096), odds(4096), odds(8192), odds(error)]);
                    reference.code(bit, odds(error.min(4096)));
                    rejected.code_packet(bit ^ 1, [8192; 8]);
                    if i % 5 == 0 {
                        branch.code_bands(bit, [14276; 5]);
                        reference.code(bit, 14276);
                    }
                }
                enc.commit(branch);
            }
            assert_eq!(enc.select_shortest(), expected);
            assert_eq!(enc.finish(), reference.finish());
        }
    }

    #[test]
    fn calibration_tie_and_expansion_keep_original_stream() {
        for p in [512, 32768] {
            let mut twin = Enc::new();
            let mut control = Enc::new();
            twin.enable_detail();
            for _ in 0..96 {
                twin.code_pair(0, 512, p);
                control.code(0, 512);
            }
            assert_eq!(twin.select_shortest(), Stream::Primary);
            assert_eq!(twin.finish(), control.finish());
        }
    }
}
