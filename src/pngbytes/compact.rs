//! Optional, independently decodable STRU and TOKN alternatives. Keep the
//! original pair in competition, including the XZ cost of all side data.
use super::{Enc, MatchModel, R, W};
use std::collections::HashMap;
use std::ops::Range;

pub(crate) struct Packed {
    pub structure: Vec<u8>,
    pub tokens: Vec<u8>,
    pub parser: bool,
    pub saved: usize,
    pub joint: Vec<Vec<u8>>,
    // Only a small winning structure is eligible for the second entropy pass.
    pub model_input: Option<Vec<u8>>,
}

#[derive(Clone)]
enum Field {
    Palette,
    Param([u8; 4]),
    Mode,
    Patch(Vec<u8>, Vec<(Range<usize>, Vec<u8>)>),
    Tree(Vec<u8>),
}

#[derive(Clone, Default)]
pub(super) struct Trials {
    fields: Vec<(Range<usize>, Field)>,
    pub(super) alternative: Option<(Enc, MatchModel)>,
    palette: bool,
    pub(super) predict: bool,
    pub(super) joint: bool,
    pub(super) parser: Option<super::token_model::Trial>,
    pub(super) tree_bytes: usize,
}

pub(crate) fn enabled(feature: &str) -> bool {
    match std::env::var("MILC_PNG_COMPACT").as_deref() {
        Ok(value @ ("off" | "palette" | "adj" | "deflate" | "shift")) => value == feature,
        _ => true,
    }
}

impl Trials {
    pub(super) fn new() -> Self {
        Self {
            palette: enabled("palette"),
            predict: enabled("deflate"),
            ..Self::default()
        }
    }

    pub(super) fn palette(&mut self, start: usize, len: usize) {
        if self.palette && valid(len) {
            self.fields.push((start..start + len, Field::Palette));
        }
    }

    pub(super) fn param(&mut self, start: usize, prm: [u8; 4]) {
        if self.predict {
            // zmode 2, four parameters, zero flushes, length, zero patches.
            self.fields.push((start..start + 17, Field::Param(prm)));
        }
    }

    pub(super) fn modeled(&mut self, pos: usize) {
        if self.predict {
            self.fields.push((pos..pos + 1, Field::Mode));
            self.alternative
                .get_or_insert_with(|| (Enc::new(), MatchModel::new()));
        }
    }

    pub(super) fn patch(
        &mut self,
        range: Range<usize>,
        bytes: Vec<u8>,
        trees: Vec<(Range<usize>, Vec<u8>)>,
    ) {
        self.fields.push((range, Field::Patch(bytes, trees)));
    }

    pub(super) fn tree(&mut self, range: Range<usize>, bytes: Vec<u8>) {
        self.fields.push((range, Field::Tree(bytes)));
    }

    pub(super) fn best(
        mut self,
        raw: Vec<u8>,
        tokens: Vec<u8>,
        compress: impl Fn(&[u8]) -> Result<Vec<u8>, String>,
        mut trace: impl FnMut(String),
        stats: &mut super::SplitStats,
    ) -> Result<Packed, String> {
        let alt = self.alternative.take().map(|(e, _)| e.finish());
        let mut structure = compress(&raw)?;
        let mut use_alt = false;
        let mut model_input = None;
        let count = self
            .fields
            .iter()
            .filter(|(_, f)| matches!(f, Field::Palette))
            .count();
        let has_params = self
            .fields
            .iter()
            .any(|(_, f)| matches!(f, Field::Param(_)));
        let mut best = structure.len() + tokens.len();
        let baseline = best;
        let mut selected = (false, false);
        let render = |side: Option<&[u8]>, params: bool, predict: bool, joint: u8| {
            let mut st = W(Vec::with_capacity(raw.len().min(super::STRUCTURE_LIMIT)));
            if joint != 0 {
                st.u32(super::decisions::PREFIX);
                st.u8(joint);
            }
            if let Some(header) = side {
                st.0.extend_from_slice(header);
            }
            let mut last = 0;
            let mut previous = None;
            for (range, field) in &self.fields {
                st.0.extend_from_slice(&raw[last..range.start]);
                match field {
                    Field::Palette if side.is_some() => {}
                    Field::Palette if joint & 2 != 0 => {
                        let start = st.0.len();
                        st.0.extend_from_slice(&raw[range.clone()]);
                        super::decisions::color(&mut st.0[start..], false);
                    }
                    Field::Tree(bytes) if joint & 1 != 0 => st.0.extend_from_slice(bytes),
                    Field::Mode if predict => st.u8(raw[range.start] + 2),
                    Field::Patch(bytes, trees) if predict => {
                        let mut off = 0;
                        if joint & 1 != 0 {
                            for (r, v) in trees {
                                st.0.extend_from_slice(&bytes[off..r.start]);
                                st.0.extend_from_slice(v);
                                off = r.end;
                            }
                        }
                        st.0.extend_from_slice(&bytes[off..]);
                    }
                    Field::Param(prm) if params => {
                        if previous == Some(*prm) {
                            st.u8(7);
                        } else {
                            st.u8(8);
                            st.0.extend_from_slice(prm);
                            previous = Some(*prm);
                        }
                    }
                    _ => st.0.extend_from_slice(&raw[range.clone()]),
                }
                last = range.end;
            }
            st.0.extend_from_slice(&raw[last..]);
            st.0
        };
        let palette_header = (count >= 2).then(|| {
            shared(
                self.fields
                    .iter()
                    .filter(|(_, f)| matches!(f, Field::Palette))
                    .map(|(range, _)| &raw[range.clone()]),
            )
        });
        for palette in [false, true] {
            if palette && count < 2 {
                continue;
            }
            let side = if palette {
                palette_header.as_deref()
            } else {
                None
            };
            for params in [false, true] {
                if params && !has_params {
                    continue;
                }
                for predict in [false, true] {
                    if (predict && alt.is_none()) || !(palette || params || predict) {
                        continue;
                    }
                    let bytes = if predict {
                        alt.as_ref().unwrap().len()
                    } else {
                        tokens.len()
                    };
                    if bytes >= best {
                        continue;
                    }
                    let candidate = render(side, params, predict, 0);
                    let packed = compress(&candidate)?;
                    let size = packed.len() + bytes;
                    trace(format!(
                        "PNG STRU+TOKN palette={palette} params={params} predict={predict} {size}/{baseline} B (tokens {bytes}/{})",
                        tokens.len()
                    ));
                    if size < best {
                        structure = packed;
                        model_input =
                            (candidate.len() <= super::STRUCTURE_LIMIT).then_some(candidate);
                        best = size;
                        use_alt = predict;
                        selected = (palette, params);
                    }
                }
            }
        }
        if use_alt {
            let replaced = self
                .fields
                .iter()
                .filter(|(_, f)| matches!(f, Field::Patch(..)))
                .count();
            stats.zlib -= replaced;
            stats.modeled += replaced;
        }
        let mut joint = Vec::new();
        if self.joint && raw.len() <= 16 << 20 {
            let (palette, params) = selected;
            let trees = self
                .fields
                .iter()
                .map(|(_, f)| match f {
                    Field::Tree(_) => 1,
                    Field::Patch(_, edits) if use_alt => edits.len(),
                    _ => 0,
                })
                .sum::<usize>();
            if trees != 0 {
                let side = if palette {
                    palette_header.as_deref()
                } else {
                    None
                };
                joint.push(render(side, params, use_alt, 1));
            }
            if count >= 2 {
                joint.push(render(None, params, use_alt, 2 + u8::from(trees != 0)));
            }
            trace(format!("PNG 联合建模 可回放动态头 {trees}，调色板 {count}"));
        }
        if best == baseline && raw.len() <= super::STRUCTURE_LIMIT {
            model_input = Some(raw);
        }
        let mut tokens = if use_alt { alt.unwrap() } else { tokens };
        let mut parser = false;
        if let Some(stream) = self.parser.and_then(|trial| trial.finish(use_alt)) {
            let cost = stream.len() + 4;
            trace(format!(
                "PNG 联合匹配决策，含标记 {cost} B，已有 {} B",
                tokens.len()
            ));
            if cost < tokens.len() {
                best -= tokens.len() - cost;
                tokens = stream;
                parser = true;
            }
        }
        Ok(Packed {
            structure,
            tokens,
            parser,
            saved: baseline - best,
            joint,
            model_input,
        })
    }
}

fn valid(n: usize) -> bool {
    (3..=768).contains(&n) && n % 3 == 0
}

// Rank colours by number of *distinct palettes* containing each RGB triple.
// Ties are lexicographic. Duplicate and unused entries retain their slots.
fn shared<'a>(palettes: impl Iterator<Item = &'a [u8]> + Clone) -> Vec<u8> {
    let mut counts = HashMap::<[u8; 3], (usize, usize)>::new();
    for (seq, data) in palettes.clone().enumerate() {
        for c in data.chunks_exact(3) {
            let key: [u8; 3] = c.try_into().unwrap();
            if counts.len() >= 65536 && !counts.contains_key(&key) {
                continue;
            }
            let (n, last) = counts.entry(key).or_default();
            if *last != seq + 1 {
                *n += 1;
                *last = seq + 1;
            }
        }
    }
    let mut ranked: Vec<_> = counts
        .into_iter()
        .filter(|(_, (n, _))| *n >= 3)
        .map(|(c, (n, _))| (std::cmp::Reverse(n), c))
        .collect();
    ranked.sort_unstable();
    ranked.truncate(255);
    let mut header = W(Vec::new());
    header.u32(u32::MAX);
    header.u8(ranked.len() as u8);
    let mut dictionary = HashMap::new();
    for (i, (_, color)) in ranked.iter().enumerate() {
        dictionary.insert(*color, i as u8);
        header.0.extend_from_slice(color);
    }
    let mut indices = Vec::new();
    let mut literals = Vec::new();
    for data in palettes {
        for c in data.chunks_exact(3) {
            if let Some(&ix) = dictionary.get(c) {
                indices.push(ix);
            } else {
                indices.push(255);
                literals.extend_from_slice(c);
            }
        }
    }
    header.bytes(&indices);
    header.bytes(&literals);
    header.0
}

pub(super) struct Shared<'a> {
    colors: &'a [u8],
    indices: R<'a>,
    literals: R<'a>,
}
impl<'a> Shared<'a> {
    pub(super) fn read(r: &mut R<'a>) -> Option<Self> {
        if !r.d.starts_with(&u32::MAX.to_le_bytes()) {
            return None;
        }
        r.u32();
        let n = r.u8() as usize;
        let colors = r.take(3 * n);
        Some(Self {
            colors,
            indices: R { d: r.bytes(), p: 0 },
            literals: R { d: r.bytes(), p: 0 },
        })
    }
    pub(super) fn complete(&self) -> bool {
        self.indices.p == self.indices.d.len() && self.literals.p == self.literals.d.len()
    }
    pub(super) fn expand(&mut self, r: &mut R, n: usize) -> Vec<u8> {
        if !valid(n) {
            return r.take(n).to_vec();
        }
        let mut result = Vec::with_capacity(n);
        for _ in 0..n / 3 {
            let i = self.indices.u8() as usize;
            result.extend_from_slice(if i == 255 {
                self.literals.take(3)
            } else {
                &self.colors[3 * i..3 * i + 3]
            });
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preserves_duplicate_slots_and_escapes() {
        let data = [
            [7, 1, 7, 7, 1, 7, 0, 1, 2],
            [1, 0, 0, 7, 1, 7, 0, 1, 2],
            [0, 1, 2, 7, 1, 7, 8, 0, 3],
        ];
        let header = shared(data.iter().map(|a| a.as_slice()));
        let mut r = R { d: &header, p: 0 };
        let mut state = Shared::read(&mut r).unwrap();
        assert_eq!(state.colors.len(), 6);
        for a in data {
            assert_eq!(state.expand(&mut r, a.len()), a);
        }
    }
}
