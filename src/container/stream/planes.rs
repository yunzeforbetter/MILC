// SPDX-License-Identifier: Apache-2.0
//! Keep P16Z compatible with single-file readers. Only candidate encoding
//! and replay run in parallel. The parent owns the dictionary and file cursor.
use super::*;
use crate::pngbytes::planes::HighCache;

type Frame = (Vec<u8>, Hash);
type Ready = (Input, Option<Frame>);

fn parallel<T: Send, U: Send>(
    items: Vec<T>,
    work: impl Fn(T) -> Result<U, String> + Sync,
) -> Result<Vec<U>, String> {
    if items.len() <= 1 {
        return items.into_iter().map(work).collect();
    }
    std::thread::scope(|scope| {
        let workers: Vec<_> = items
            .into_iter()
            .map(|item| {
                let work = &work;
                std::thread::Builder::new()
                    .spawn_scoped(scope, move || work(item))
                    .map_err(|e| format!("无法启动 16 位 PNG 压缩线程：{e}"))
            })
            .collect::<Result<_, _>>()?;
        workers
            .into_iter()
            .map(|task| task.join().map_err(|_| "16 位 PNG 压缩线程异常退出")?)
            .collect()
    })
}

impl Session<'_> {
    pub(super) fn plane_window(
        &self,
        start: usize,
        dict: &mut Templates,
        cache: &HighCache,
        verify_time: &mut Option<Duration>,
    ) -> Result<VecDeque<Ready>, String> {
        let mut room = self.layout.budget * MIB;
        let mut inputs = Vec::new();
        for plan in self.layout.plans[start..].iter().take(self.layout.threads) {
            if plan.plane_memory == 0 || plan.plane_memory > room {
                break;
            }
            room -= plan.plane_memory;
            inputs.push((plan, self.source(plan, Level::Bytes, dict)?));
        }
        let job = self.job;
        job.begin("16 位 PNG 高低字节分离与回放", 2 * inputs.len() as u64);
        let encoded = parallel(inputs, |(plan, input)| {
            job.check()?;
            let frame = self.plane_trial(plan, &input, cache)?;
            job.advance(1);
            Ok((plan, input, frame))
        })?;

        // A candidate is only valid if the real decoder reproduces the PNG
        // including all DEFLATE choices, chunk boundaries, CRCs and padding.
        // This mandatory replay also serves as the normal verification pass.
        let t = Instant::now();
        let checked = parallel(encoded, |(plan, input, mut frame)| {
            job.check()?;
            if let Some((data, _)) = &frame {
                let Body::Batch(_, _, inner) = body(data)? else {
                    return Err("16 位 PNG 块格式错误".into());
                };
                match parse_archive(inner) {
                    Ok(s) if s.plane_png && s.table[0].name == input.names[0] => {
                        let original = slice(self.root, &input.names[0], plan)?;
                        if s.raw != original {
                            return Err(format!("校验失败：{} 与原文件不一致", input.names[0]));
                        }
                    }
                    // A matching header does not guarantee the exact zlib profile.
                    // The ordinary file encoder will preserve the original instead.
                    _ => frame = None,
                }
            }
            job.advance(1);
            Ok((input, frame))
        })?;
        if let Some(d) = verify_time {
            *d += t.elapsed();
        }
        Ok(checked.into())
    }

    fn plane_trial(
        &self,
        plan: &Plan,
        input: &Input,
        cache: &HighCache,
    ) -> Result<Option<Frame>, String> {
        let Some(name) = input.names.first() else {
            return Ok(None); // An existing cross-frame reference.
        };
        let file = slice(self.root, name, plan)?;
        let Some(packed) = crate::pngbytes::planes::trial(&file, cache) else {
            return Ok(None);
        };
        drop(file);
        self.job.check()?;
        let entry = Entry {
            name: name.clone(),
            size: plan.bytes,
            coded: false,
            w: 0,
            h: 0,
            shard: 0,
        };
        let mut inner = archive_header(Level::Bytes, 0, &[entry])?;
        push_section(&mut inner, b"P16Z", &packed);
        drop(packed);
        let stats = SplitStats {
            zlib: 1,
            ..SplitStats::default()
        };
        let data = payload(input, plan, &inner, &stats);
        let hash = record_hash(&input.key, &data);
        Ok(Some((data, hash)))
    }
}
