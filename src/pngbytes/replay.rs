//! Additional, bounded PNG source-encoder profiles. The input is the
//! original filtered scanline stream, never a fresh PNG rendering.
use super::{zlib_diffs, Block, Inflated, Splitter, Tok};

// Private strategy byte in the existing parameter record. Never pass the
// value to zlib. Old decoders reject the unrecognised strategy at init.
pub(super) const FAR: u8 = 0x80;
pub(super) type Recipe = ([u8; 4], Vec<(u32, u8)>, bool);

fn has_far_triple(blocks: &[Block]) -> bool {
    blocks.iter().any(|block| {
        block
            .toks
            .iter()
            .any(|t| matches!(t, Tok::Match(3, d) if *d > 4096))
    })
}

// With the classic token buffer, full compressed blocks hold
// 2^(memLevel+6)-1 symbols. A flush can violate this hint, so it is never
// used as proof. If unknown, try the two common buffer sizes first.
fn memory_hint(blocks: &[Block]) -> u8 {
    blocks
        .iter()
        .filter(|b| b.btype != 0 && b.bfinal == 0)
        .map(|b| b.toks.len() + 1)
        .find(|&n| (128..=32768).contains(&n) && n.is_power_of_two())
        .map_or(8, |n| (n.ilog2() - 6) as u8)
}

fn search(x: &Inflated, z: &[u8], flushes: &[(u32, u8)]) -> Option<Recipe> {
    let w = (z[0] >> 4) + 8;
    if !(8..=15).contains(&w) {
        return None;
    }
    let far = x.data.len() > 4099 && has_far_triple(&x.blocks);
    let hint = memory_hint(&x.blocks);
    let mut candidates = Vec::with_capacity(12);
    let mut offer = |prm| {
        if !candidates.contains(&prm) && candidates.len() < 12 {
            candidates.push(prm);
        }
    };
    if far {
        // Levels 1..3 already allow distant matches in the fast parser.
        let levels = if z[1] >> 6 == 1 {
            [5, 4, 6, 9, 8, 7]
        } else {
            [9, 8, 7, 6, 5, 4]
        };
        for mem in [hint, 8, 9] {
            for level in levels {
                offer([level, mem, FAR, w]);
            }
        }
    } else {
        // Optimisers sometimes rewrite the advertised window/level. Try
        // the full window, and filtered blocks with inferred memLevel.
        // Keep the work small when regular zlib already covered the profile.
        if w == 15 && hint >= 8 {
            return None;
        }
        for level in [9, 6, 8] {
            if hint < 8 {
                offer([level, hint, 1, w]);
            }
            if w < 15 {
                for strategy in [0, 1] {
                    offer([level, hint, strategy, 15]);
                }
            }
        }
    }
    let mut patched = None;
    for prm in candidates {
        if let Some((diffs, n)) = zlib_diffs(&x.data, prm, flushes, z, 2) {
            if n != z.len() {
                continue;
            }
            if diffs.is_empty() {
                return Some((prm, diffs, true));
            }
            if diffs.iter().all(|&(pos, _)| pos < 2) && patched.is_none() {
                patched = Some((prm, diffs, false));
            }
        }
    }
    patched
}

// Fork the coding state only at the first proven hit. No input pixels are
// retained. Stop the optional branch if a shard accumulates large side data.
const SIDE_LIMIT: usize = 4 << 20;
fn within_budget(s: &Splitter) -> bool {
    s.st.0.len()
        + s.enc.cost().0
        + s.trials.tree_bytes
        + s.trials
            .alternative
            .as_ref()
            .map_or(0, |(enc, _)| enc.cost().0)
        <= SIDE_LIMIT
}

#[derive(Default)]
pub(crate) struct Trial {
    pub(super) alternate: Option<Splitter>,
    pub(crate) hits: usize,
    stopped: bool,
}

impl Trial {
    pub(super) fn prepare(
        &mut self,
        original: &Splitter,
        x: &Inflated,
        z: &[u8],
        flushes: &[(u32, u8)],
        normal: Option<&Recipe>,
    ) -> Option<Recipe> {
        if self.stopped {
            return None;
        }
        if !within_budget(self.alternate.as_ref().unwrap_or(original)) {
            self.alternate = None;
            self.stopped = true;
            return None;
        }
        if normal.is_some_and(|(_, diffs, exact)| *exact || diffs.len() <= 2) {
            return None;
        }
        let recipe = search(x, z, flushes)?;
        self.alternate.get_or_insert_with(|| original.clone());
        self.hits += 1;
        Some(recipe)
    }

    pub(crate) fn finish(self) -> Option<Splitter> {
        self.alternate.filter(within_budget)
    }
}
