//! Conservative block routing. Full search stays available and keeps its old order.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Route {
    Full,
    Shared,
    Predict,
}

fn route(root: &Path, names: &[String], job: &Job) -> Result<Route, String> {
    if !job.adaptive || names.len() < 2 {
        return Ok(Route::Full);
    }
    let mut small = 0usize;
    let mut dense = 0usize;
    let mut total = 0u64;
    for name in names {
        job.check()?;
        if pixel_format(name) != Some(image::ImageFormat::Png) {
            return Ok(Route::Full);
        }
        let mut head = [0u8; 29];
        let Ok(mut file) = fs::File::open(root.join(name)) else {
            return Ok(Route::Full);
        };
        if file.read_exact(&mut head).is_err()
            || &head[..8] != b"\x89PNG\r\n\x1a\n"
            || &head[12..16] != b"IHDR"
            || head[28] != 0
            || head[24] > 8
        {
            return Ok(Route::Full);
        }
        let w = u32::from_be_bytes(head[16..20].try_into().unwrap());
        let h = u32::from_be_bytes(head[20..24].try_into().unwrap());
        let n = w as u64 * h as u64;
        if n == 0 {
            return Ok(Route::Full);
        }
        total = total.saturating_add(n);
        small += usize::from(n <= 8192);
        dense += usize::from(
            n >= 16384 && matches!(head[25], 2 | 6) && file.metadata().is_ok_and(|m| m.len() >= n),
        );
    }
    Ok(
        if names.len() >= 64 && small * 10 >= names.len() * 9 && total <= 3 * 1024 * 1024 {
            Route::Shared
        } else if dense == names.len() {
            Route::Predict
        } else {
            Route::Full
        },
    )
}

pub(super) fn block(
    root: &Path,
    names: &mut [String],
    level: Level,
    threads: usize,
    job: &Job,
) -> Result<Candidate, String> {
    let policy = route(root, names, job)?;
    match policy {
        Route::Shared => {
            job.log("自适应试压 · 小图集采用共享编码");
            if job.uses_bands() {
                job.log("本块跳过深度预测及其子带候选");
            }
            return shared_trial(root, names, level, threads, job);
        }
        Route::Predict => job.log("自适应试压 · 高密度 PNG 保留深度预测和原流联合建模"),
        Route::Full if job.adaptive => job.log("自适应试压 · 混合或未知素材保留完整搜索"),
        _ => {}
    }
    if level.quality().is_none()
        && names.len() > REF_WINDOW
        && job.speed != Speed::Fast
        && !families::enabled(level, job)
    {
        group_templates(root, names, level, job)?
    }
    let source = if job.source_textures {
        textures::source::trial(root, names, level, job)?
    } else {
        None
    };
    let mut best = build_archive(root, names, level, threads, job)?;
    if job.speed == Speed::Max
        && level.quality().is_none()
        && (2..=REF_WINDOW).contains(&names.len())
        && best.1.input_bytes <= 16 * 1024 * 1024
    {
        compare_batch(root, names, level, threads, &mut best, job)?;
    }
    if policy == Route::Full {
        compare_shared(root, names, level, threads, &mut best, job)?
    }
    if job.rgb_textures && level.quality().is_some() && best.1.coded >= 2 {
        textures::refine(&mut best, job)?;
        textures::compact::refine(&mut best, job)?;
    }
    if let Some(trial) = source {
        if trial.1.input_bytes != best.1.input_bytes {
            return Err("原图形状试压期间输入大小变化".into());
        }
        if trial.0.len() < best.0.len() && best.1.raw == 0 {
            job.log(format!(
                "采用原图形状，整包 {} → {} B，保留 RGBA",
                best.0.len(),
                trial.0.len()
            ));
            best = trial;
        }
    }
    Ok(best)
}

// Compare the complete archive, including raw passthrough, table and CRCs.
pub(super) fn graphics(
    root: &Path,
    names: &[String],
    level: Level,
    best: Candidate,
    job: &Job,
) -> Result<Candidate, String> {
    if names.len() < 2 {
        return Ok(best);
    }
    let mut total = 0u64;
    let mut large = 0;
    let max_pixels = if job.lossy_codec == crate::job::LossyCodec::Webp {
        (names.len() as u64 * 4096).min(3 * 1024 * 1024)
    } else {
        3 * 1024 * 1024
    };
    for name in names {
        job.check()?;
        let Some((w, h)) = pixel_format(name).and_then(|f| peek_dim(&root.join(name), f)) else {
            return Ok(best);
        };
        let n = w as u64 * h as u64;
        large += usize::from(n > 65536);
        if n > 1024 * 1024 || large * 10 > names.len() || total + n > max_pixels {
            return Ok(best);
        }
        total += n;
    }
    let alt = build_payload(
        root,
        names,
        (Level::Pixel, level),
        1,
        job,
        Order::Raw,
        Speed::Balanced,
    )?;
    if alt.0.len() >= best.0.len() {
        return Ok(best);
    }
    job.log(format!(
        "整组无损候选节省 {} B，保留 RGBA",
        best.0.len() - alt.0.len()
    ));
    Ok(alt)
}

// A deep model can spend more on headers and initial probabilities than
// it saves on a few sprites. Compare complete candidates, never just pixels.
// Stay within one reference window so grouping is identical to balanced.
pub(super) fn small_png(
    root: &Path,
    names: &[String],
    order: Order,
    best: Candidate,
    job: &Job,
) -> Result<Candidate, String> {
    let n = names.len();
    if !(2..=REF_WINDOW).contains(&n) || best.1.coded != n || best.1.input_bytes > 1024 * 1024 {
        return Ok(best);
    }
    let mut remaining = 256 * 1024u64;
    for name in names {
        job.check()?;
        let Some((w, h)) = peek_dim(&root.join(name), image::ImageFormat::Png) else {
            return Ok(best);
        };
        let area = u64::from(w) * u64::from(h);
        if area == 0 || area > remaining {
            return Ok(best);
        }
        remaining -= area;
    }
    let alt = build_ordered(root, names, Level::Bytes, 1, job, order, Speed::Balanced)?;
    if alt.1.input_bytes != best.1.input_bytes {
        return Err("小图试压期间输入大小变化".into());
    }
    job.log(format!(
        "小图整块比较 · 高压缩 {} B，均衡单流 {} B",
        best.0.len(),
        alt.0.len()
    ));
    Ok(if alt.0.len() < best.0.len() { alt } else { best })
}
