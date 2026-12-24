// SPDX-License-Identifier: Apache-2.0
//! Independent PNG work. The parent owns file order, names and references.
use super::*;
use crate::pngbytes::planes::HighCache;

type Frame = (Vec<u8>, Hash);
type Ready = (Input, Option<Frame>, bool);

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
                    .map_err(|e| format!("无法启动 16 位 PNG 工作线程：{e}"))
            })
            .collect::<Result<_, _>>()?;
        workers
            .into_iter()
            .map(|task| task.join().map_err(|_| "16 位 PNG 工作线程异常退出")?)
            .collect()
    })
}

impl Session<'_> {
    pub(super) fn row_layout(&self) -> bool {
        self.job.gradient_replay && matches!(self.job.speed, Speed::High | Speed::Max)
    }

    pub(super) fn plane_window(
        &self,
        start: usize,
        level: Level,
        dict: &mut Templates,
        mut first: Option<Input>,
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
            inputs.push(plan);
        }
        let job = self.job;
        job.begin("16 位 PNG 高低字节分离与回放", 3 * inputs.len() as u64);
        // Reuse the same read and digest for the manifest and the candidate.
        // Only the parent mutates the cross-frame dictionary, in input order.
        let loaded = parallel(inputs, |plan| {
            job.check()?;
            let file = slice(self.root, &self.names[plan.files.start], plan)?;
            let hash: Hash = Sha256::digest(&file).into();
            job.advance(1);
            Ok((plan, file, hash))
        })?;
        let mut inputs = Vec::with_capacity(loaded.len());
        for (plan, file, hash) in loaded {
            let input = match first.take() {
                Some(input) => input,
                None => self.source(plan, level, dict, Some(hash))?,
            };
            inputs.push((plan, file, hash, input));
        }
        let encoded = parallel(inputs, |(plan, file, hash, input)| {
            job.check()?;
            let (frame, rows) = self.plane_trial(file, hash, &input, level, cache, self.row_layout())?;
            job.advance(1);
            Ok((plan, input, frame, rows, hash))
        })?;

        // A candidate is only valid if the real decoder reproduces the PNG
        // including all DEFLATE choices, chunk boundaries, CRCs and padding.
        // This mandatory replay also serves as the normal verification pass.
        let t = Instant::now();
        let checked = parallel(encoded, |(plan, input, mut frame, mut rows, hash)| {
            job.check()?;
            let mut gradient = false;
            while let Some((data, _)) = &frame {
                let Body::Batch(_, _, inner) = body(data)? else {
                    return Err("16 位 PNG 块格式错误".into());
                };
                match parse_archive(inner) {
                    Ok(s)
                        if s.plane.is_some()
                            && s.level == level
                            && s.table[0].name == input.names[0] =>
                    {
                        gradient = s.plane.is_some_and(crate::pngbytes::planes::is_gradient);
                        let original = slice(self.root, &input.names[0], plan)?;
                        if s.raw != original {
                            return Err(format!("校验失败：{} 与原文件不一致", input.names[0]));
                        }
                        break;
                    }
                    // Matching chunk counts do not imply matching boundaries.
                    // Drop the speculative frame before retrying with its table.
                    _ if rows => {
                        drop(frame.take());
                        job.check()?;
                        let file = slice(self.root, &input.names[0], plan)?;
                        if Sha256::digest(&file)[..] != hash {
                            return Err(format!("校验失败：{} 已变更", input.names[0]));
                        }
                        (frame, rows) = self.plane_trial(file, hash, &input, level, cache, false)?;
                    }
                    // A matching header does not guarantee the exact zlib profile.
                    // The ordinary file encoder will preserve the original instead.
                    _ => frame = None,
                }
            }
            job.advance(1);
            Ok((input, frame, gradient))
        })?;
        if let Some(d) = verify_time {
            *d += t.elapsed();
        }
        Ok(checked.into())
    }

    fn plane_trial(
        &self,
        file: Vec<u8>,
        hash: Hash,
        input: &Input,
        level: Level,
        cache: &HighCache,
        allow_rows: bool,
    ) -> Result<(Option<Frame>, bool), String> {
        let Some(name) = input.names.first() else {
            return Ok((None, false)); // An existing cross-frame reference.
        };
        let size = file.len() as u64;
        let Some(mut packed) = crate::pngbytes::planes::trial(&file, hash, cache, self.job.gradient_replay) else {
            return Ok((None, false));
        };
        let rows = allow_rows && crate::pngbytes::planes::try_row_layout(&mut packed, &file);
        drop(file);
        self.job.check()?;
        let entry = Entry {
            name: name.clone(),
            size,
            coded: false,
            w: 0,
            h: 0,
            shard: 0,
        };
        let mut inner = archive_header(level, 0, &[entry])?;
        push_section(&mut inner, b"P16Z", &packed);
        drop(packed);
        let stats = SplitStats {
            zlib: 1,
            ..SplitStats::default()
        };
        let data = batch_payload(input, &inner, &stats);
        let hash = record_hash(&input.key, &data);
        Ok((Some((data, hash)), rows))
    }
}

// Original filenames are reserved in archive order. Workers only receive
// authenticated frames and write to temporary files. Publish in order, before
// any reference, split file or ordinary block can consume these originals.
struct Pending {
    data: Vec<u8>,
    offset: usize,
    size: u64,
    path: PathBuf,
}

pub(super) struct ReplayQueue {
    tasks: Vec<Pending>,
    budget: u64,
    live: u64,
    width: usize,
    peak: usize,
}

impl ReplayQueue {
    pub(super) fn new(job: &Job) -> Self {
        Self {
            tasks: Vec::new(),
            budget: memory_budget(job) * MIB,
            live: 0,
            width: max_threads().clamp(1, 16),
            peak: 0,
        }
    }

    pub(super) fn make_room(&mut self, next: u64, job: &Job) -> Result<(), String> {
        if self.live.saturating_add(next) > self.budget {
            self.flush(job)?;
        }
        Ok(())
    }

    pub(super) fn push(
        &mut self,
        data: Vec<u8>,
        offset: usize,
        size: u64,
        path: PathBuf,
        job: &Job,
    ) -> Result<(), String> {
        let cost = data.len() as u64
            + crate::pngbytes::planes::replay_memory(&data[offset..], size)
                .ok_or("P16Z 展开尺寸错误")?;
        self.make_room(cost, job)?;
        self.live += cost;
        self.tasks.push(Pending {
            data,
            offset,
            size,
            path,
        });
        self.peak = self.peak.max(self.tasks.len());
        if self.tasks.len() >= self.width {
            self.flush(job)?;
        }
        Ok(())
    }

    pub(super) fn flush(&mut self, job: &Job) -> Result<(), String> {
        if self.tasks.is_empty() {
            return Ok(());
        }
        job.begin("并行还原 16 位 PNG", self.tasks.len() as u64);
        let completed = parallel(std::mem::take(&mut self.tasks), |task| {
            job.check()?;
            let original = crate::pngbytes::planes::unpack(&task.data[task.offset..], task.size)
                .ok_or("P16Z 恢复校验失败")?;
            drop(task.data);
            job.check()?;
            let mut tmp = NamedTempFile::new_in(parent(&task.path)).map_err(err)?;
            tmp.write_all(&original).map_err(err)?;
            job.advance(1);
            Ok((tmp, task.path))
        })?;
        for (tmp, path) in completed {
            job.check()?;
            tmp.persist(path).map_err(|e| e.to_string())?;
        }
        self.live = 0;
        Ok(())
    }

    pub(super) fn finish(mut self, job: &Job) -> Result<(), String> {
        self.flush(job)?;
        if self.peak > 0 {
            job.log(format!("16 位 PNG 并行解压峰值 {} 个文件", self.peak));
        }
        Ok(())
    }
}
