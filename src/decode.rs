//! Only the sensor image or the independent JPEG may enter the reference pipeline.
use anyhow::{Context, Result, bail, ensure};
use image::{
    DynamicImage, ImageDecoder, Rgb32FImage, codecs::jpeg::JpegDecoder, metadata::Orientation,
};
use moxcms::{ColorProfile, Layout, TransformOptions};
use serde_json::{Value, json};
use std::{io::Cursor, path::Path};

use crate::{color::linear, digest};

pub struct Frame {
    pub pixels: Rgb32FImage,
    pub info: Value,
}

pub fn check_size(w: u32, h: u32) -> Result<()> {
    ensure!(
        w > 0 && h > 0 && u64::from(w) * u64::from(h) <= 64_000_000,
        "unsupported dimensions {w}x{h}"
    );
    Ok(())
}

impl Frame {
    pub fn oriented(pixels: Rgb32FImage, orientation: u32, mut info: Value) -> Result<Self> {
        let mut image = DynamicImage::ImageRgb32F(pixels);
        image.apply_orientation(
            Orientation::from_exif(orientation.try_into()?).context("invalid orientation")?,
        );
        info["orientation"] = json!(orientation);
        info["output_size"] = json!([image.width(), image.height()]);
        Ok(Self {
            pixels: image.into_rgb32f(),
            info,
        })
    }
}

pub fn read(path: &Path, data: &[u8]) -> Result<Frame> {
    match path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
        .as_str()
    {
        "dng" => std::panic::catch_unwind(|| crate::dng::read(data))
            .map_err(|_| anyhow::anyhow!("RAW decoder aborted this frame"))?,
        "jpeg" | "jpg" => jpeg(data),
        _ => bail!("expected DNG or JPEG"),
    }
}

fn jpeg(data: &[u8]) -> Result<Frame> {
    let mut decoder = JpegDecoder::new(Cursor::new(data))?;
    let (w, h) = decoder.dimensions();
    check_size(w, h)?;
    ensure!(
        decoder.color_type() == image::ColorType::Rgb8,
        "expected 8-bit color JPEG"
    );
    let icc = decoder.icc_profile()?;
    let exif = match exif::Reader::new().read_from_container(&mut Cursor::new(data)) {
        Ok(tags) => Some(tags),
        Err(exif::Error::NotFound(_)) => None,
        Err(e) => return Err(e.into()),
    };
    let field = |tag| exif.as_ref()?.get_field(tag, exif::In::PRIMARY);
    let (date_source, date) = field(exif::Tag::DateTimeOriginal)
        .map(|v| ("DateTimeOriginal", v))
        .or_else(|| field(exif::Tag::DateTime).map(|v| ("DateTime", v)))
        .map(|(key, f)| (key, Some(f.display_value().to_string())))
        .unwrap_or(("missing", None));
    let orientation = field(exif::Tag::Orientation)
        .map(|f| f.value.get_uint(0).context("invalid EXIF orientation"))
        .transpose()?
        .unwrap_or(1);
    let mut rgb = DynamicImage::from_decoder(decoder)?.into_rgb32f();
    let profile = if let Some(profile) = icc {
        let source = ColorProfile::new_from_slice(&profile)?;
        let transform = source.create_transform_f32(
            Layout::Rgb,
            &ColorProfile::new_srgb(),
            Layout::Rgb,
            TransformOptions::default(),
        )?;
        let mut converted = Rgb32FImage::new(w, h);
        transform.transform(&rgb, &mut converted)?;
        rgb = converted;
        json!({"source":"embedded ICC","sha256":digest(&profile)})
    } else {
        if let Some(cs) = field(exif::Tag::ColorSpace) {
            ensure!(
                cs.value.get_uint(0) == Some(1),
                "unresolved JPEG color space without ICC"
            );
        }
        json!({"source":"assumed sRGB"})
    };
    for value in rgb.as_mut() {
        *value = linear(*value);
    }
    Frame::oriented(
        rgb,
        orientation,
        json!({
            "decoder":"image/jpeg", "stored_size":[w,h], "bits":8, "date":date,
            "date_source":date_source, "wb":{"source":"baked JPEG"}, "profile":profile
        }),
    )
}
