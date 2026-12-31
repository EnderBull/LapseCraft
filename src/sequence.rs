//! A small, fixed-version render job. Originals are opened only for reading.
use crate::{
    color::{Grade, Recipe, srgb16},
    decode, digest,
};
use anyhow::{Context, Result, bail, ensure};
use image::{DynamicImage, ImageFormat, Rgb32FImage};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
};

fn plain_metadata(path: &Path) -> Result<fs::Metadata> {
    let metadata = fs::symlink_metadata(path)?;
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        use windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT;
        ensure!(
            metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT == 0,
            "link or junction not allowed"
        );
    }
    Ok(metadata)
}

fn regular(path: &Path) -> Result<()> {
    ensure!(
        plain_metadata(path)?.is_file(),
        "expected a regular file, not a link"
    );
    Ok(())
}

fn order(path: &Path) -> (String, usize, String, String) {
    let stem = path
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .to_lowercase();
    let head = stem.trim_end_matches(|v: char| v.is_ascii_digit());
    let n = stem[head.len()..].trim_start_matches('0');
    (
        head.to_string(),
        n.len(),
        n.to_string(),
        path.to_string_lossy().into_owned(),
    )
}

fn list(root: &Path) -> Result<Vec<PathBuf>> {
    ensure!(
        plain_metadata(root)?.is_dir(),
        "expected a source directory, not a link"
    );
    let mut paths = vec![];
    for entry in fs::read_dir(root)? {
        let p = entry?.path();
        let extension = p
            .extension()
            .unwrap_or_default()
            .to_string_lossy()
            .to_lowercase();
        if matches!(extension.as_str(), "dng" | "jpg" | "jpeg") {
            regular(&p)?;
            ensure!(
                p.file_name().and_then(|s| s.to_str()).is_some(),
                "non-UTF8 name"
            );
            paths.push(p);
        }
    }
    ensure!(!paths.is_empty(), "no input frames");
    paths.sort_by_cached_key(|p| order(p));
    Ok(paths)
}

fn source_bytes(path: &Path) -> Result<Vec<u8>> {
    regular(path)?;
    ensure!(
        path.metadata()?.len() <= 512 * 1024 * 1024,
        "input exceeds laboratory file limit"
    );
    Ok(fs::read(path)?)
}

pub fn scan(root: &Path) -> Result<()> {
    let mut failures = 0;
    for (index, path) in list(root)?.iter().enumerate() {
        let result = source_bytes(path).and_then(|bytes| {
            let frame = decode::read(path, &bytes)?;
            Ok(json!({"sha256":digest(&bytes),"frame":frame.info}))
        });
        let mut info = result.unwrap_or_else(|err| {
            failures += 1;
            json!({"error":format!("{err:#}")})
        });
        info["index"] = json!(index);
        info["file"] = json!(path.file_name().unwrap().to_str());
        println!("{info}");
    }
    ensure!(failures == 0, "{failures} frame(s) rejected");
    Ok(())
}

fn encode(image: &Rgb32FImage, grade: &Grade) -> Result<Vec<u8>> {
    let (w, h) = image.dimensions();
    let mut samples = Vec::with_capacity(w as usize * h as usize * 3);
    for p in image.pixels() {
        let rgb = grade.apply(p.0);
        ensure!(rgb.iter().all(|v| v.is_finite()), "non-finite RGB sample");
        samples.extend(rgb.map(srgb16));
    }
    let data = samples
        .iter()
        .flat_map(|v| v.to_be_bytes())
        .collect::<Vec<_>>();
    let mut out = vec![];
    {
        let mut encoder = png::Encoder::new(&mut out, w, h);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Sixteen);
        encoder.set_source_srgb(png::SrgbRenderingIntent::RelativeColorimetric);
        let mut writer = encoder.write_header()?;
        writer.write_image_data(&data)?;
        writer.finish()?;
    }
    let DynamicImage::ImageRgb16(rgb) =
        image::load_from_memory_with_format(&out, ImageFormat::Png)?
    else {
        bail!("PNG is not RGB16")
    };
    ensure!(
        rgb.dimensions() == (w, h) && rgb.as_raw() == &samples,
        "PNG readback mismatch"
    );
    Ok(out)
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut f = File::create_new(path)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    Ok(())
}

fn read_json(path: &Path) -> Result<Value> {
    regular(path)?;
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

fn init_output(root: &Path, out: &Path, job: &Value) -> Result<()> {
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .canonicalize()?;
    let dest = parent.join(out.file_name().context("missing output name")?);
    let source = root.canonicalize()?;
    ensure!(
        !dest.starts_with(&source) && !source.starts_with(&dest),
        "keep output and source separate"
    );
    let state = out.join(".state");
    let plan = out.join("job.json");
    if out.try_exists()? {
        ensure!(
            plain_metadata(out)?.is_dir() && plain_metadata(&state)?.is_dir(),
            "output is not a laboratory job"
        );
        ensure!(
            read_json(&plan)? == *job,
            "different source, engine or recipe, use another output directory"
        );
    } else {
        fs::create_dir(out)?;
        fs::create_dir(state)?;
        write_new(&plan, &serde_json::to_vec_pretty(job)?)?;
    }
    Ok(())
}

fn verify(path: &Path, expected: &Value) -> Result<()> {
    regular(path)?;
    ensure!(
        expected.as_str() == Some(&digest(&fs::read(path)?)),
        "changed or incomplete output"
    );
    Ok(())
}

#[cfg(windows)]
fn publish(pending: &Path, dst: &Path) -> Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::MoveFileW;
    let wide = |p: &Path| p.as_os_str().encode_wide().chain([0]).collect::<Vec<_>>();
    let from = wide(pending);
    let to = wide(dst);
    // SAFETY: live, NUL-terminated UTF-16 buffers from OS paths. MoveFileW
    // fails on an existing destination even if created just after preflight.
    if unsafe { MoveFileW(from.as_ptr(), to.as_ptr()) } == 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(())
}

#[cfg(not(windows))]
fn publish(pending: &Path, dst: &Path) -> Result<()> {
    Ok(fs::hard_link(pending, dst)?)
}

fn render_one(
    out: &Path,
    path: &Path,
    index: usize,
    source_hash: &str,
    grade: &Grade,
    expected_size: Option<&Value>,
) -> Result<(bool, Value)> {
    let name = format!("{index:06}");
    let dst = out.join(format!("{name}.png"));
    let state = out.join(".state");
    let receipt = state.join(format!("{name}.json"));
    let check_size = |info: &Value| -> Result<()> {
        ensure!(
            expected_size.is_none_or(|s| s == &info["output_size"]),
            "different frame size"
        );
        Ok(())
    };
    let pending = state.join(format!("{name}.part"));
    if receipt.try_exists()? {
        let info = read_json(&receipt)?;
        ensure!(
            info["source"] == source_hash
                && info["index"] == index
                && info["grade"] == json!(grade),
            "stale frame record"
        );
        check_size(&info["frame"])?;
        if !dst.try_exists()? {
            verify(&pending, &info["png_sha256"])?;
            publish(&pending, &dst)?;
        }
        verify(&dst, &info["png_sha256"])?;
        return Ok((true, info));
    }
    ensure!(
        !dst.try_exists()? && !pending.try_exists()?,
        "unverified name collision"
    );
    let bytes = source_bytes(path)?;
    ensure!(
        digest(&bytes) == source_hash,
        "source changed during render"
    );
    let frame = decode::read(path, &bytes)?;
    check_size(&frame.info)?;
    let png = encode(&frame.pixels, grade)?;
    let info = json!({"index":index,"source":source_hash,"grade":grade,
        "png_sha256":digest(&png),"frame":frame.info});
    write_new(&pending, &png)?;
    verify(&pending, &info["png_sha256"])?;
    write_new(&receipt, &serde_json::to_vec_pretty(&info)?)?;
    publish(&pending, &dst)?;
    Ok((false, info))
}

pub fn render(root: &Path, recipe_path: &Path, out: &Path, limit: Option<usize>) -> Result<()> {
    let paths = list(root)?;
    let dng = |p: &Path| {
        p.extension()
            .unwrap_or_default()
            .eq_ignore_ascii_case("dng")
    };
    ensure!(
        paths.iter().all(|p| dng(p) == dng(&paths[0])),
        "mixed DNG and JPEG sequence"
    );
    regular(recipe_path)?;
    let recipe: Recipe = serde_json::from_slice(&fs::read(recipe_path)?)?;
    recipe.validate(paths.len())?;
    // Read permissions and content are checked again even for a fully cached job.
    let hashes = paths
        .iter()
        .map(|p| Ok(digest(&source_bytes(p)?)))
        .collect::<Result<Vec<_>>>()?;
    let engine = digest(&fs::read(std::env::current_exe()?)?);
    let job = json!({"version":1,"engine":engine,"dng":dng(&paths[0]),"inputs":hashes,
        "recipe":recipe,"output":"PNG RGB16 sRGB"});
    init_output(root, out, &job)?;
    let mut reused = 0;
    let mut frames = vec![];
    let mut size = None;
    for (i, path) in paths.iter().enumerate() {
        if limit.is_some_and(|n| frames.len() == n) {
            break;
        }
        let (hit, info) = render_one(out, path, i, &hashes[i], &recipe.at(i), size.as_ref())
            .with_context(|| format!("frame {i}"))?;
        let current = &info["frame"]["output_size"];
        size.get_or_insert_with(|| current.clone());
        reused += usize::from(hit);
        frames.push(info["png_sha256"].clone());
    }
    let complete = frames.len() == paths.len();
    if complete {
        let manifest = out.join("complete.json");
        let report = json!({"job_sha256":digest(&serde_json::to_vec(&job)?),"png_sha256":frames});
        if manifest.try_exists()? {
            ensure!(
                read_json(&manifest)? == report,
                "invalid completion manifest"
            );
        } else {
            write_new(&manifest, &serde_json::to_vec_pretty(&report)?)?;
        }
    }
    println!(
        "{}",
        json!({"frames":frames.len(),"complete":complete,"reused":reused,"size":size})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn suffix_order_is_numeric() {
        let mut names = ["F10.dng", "F2.dng", "F003.dng", "F1.dng"];
        names.sort_by_cached_key(|p| order(Path::new(*p)));
        assert_eq!(names, ["F1.dng", "F2.dng", "F003.dng", "F10.dng"]);
    }
    #[test]
    fn full_rgb16_ramp_survives_png() {
        let ramp = Rgb32FImage::from_fn(256, 256, |x, y| {
            let v = crate::color::linear((256 * y + x) as f32 / 65535.);
            image::Rgb([v; 3])
        });
        let png = encode(&ramp, &Recipe::default().at(0)).unwrap();
        let decoded = image::load_from_memory(&png).unwrap().into_rgb16();
        for (i, p) in decoded.pixels().enumerate() {
            assert_eq!(p.0, [i as u16; 3]);
        }
    }
}
