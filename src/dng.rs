//! Restricted D65/Bayer reference path. Never fall back to a DNG preview.
use anyhow::{Context, Result, bail, ensure};
use image::{Rgb, Rgb32FImage};
use rawler::{
    RawImageData,
    decoders::{FormatHint, RawDecodeParams, WellKnownIFD},
    formats::tiff::IFD,
    rawsource::RawSource,
    tags::{DngTag as D, ExifTag, TiffCommonTag as T, TiffTag},
};
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::color::{Matrix, Rgb as Triple, inverse, mul};
use crate::decode::{Frame, check_size};

fn numbers<const N: usize>(ifd: &IFD, tag: impl TiffTag) -> Result<[f32; N]> {
    let e = ifd
        .get_entry(tag)
        .with_context(|| format!("missing {tag:?}"))?;
    ensure!(e.count() as usize == N, "wrong length for {tag:?}");
    let mut result = [0.; N];
    for (i, out) in result.iter_mut().enumerate() {
        *out = e
            .value
            .get_f32(i)
            .ok()
            .flatten()
            .filter(|v| v.is_finite())
            .with_context(|| format!("invalid {tag:?} value"))?;
    }
    Ok(result)
}

fn integer(ifd: &IFD, tag: impl TiffTag) -> Result<u32> {
    let e = ifd
        .get_entry(tag)
        .with_context(|| format!("missing {tag:?}"))?;
    ensure!(e.count() == 1, "expected one value for {tag:?}");
    e.value
        .get_u32(0)
        .ok()
        .flatten()
        .with_context(|| format!("invalid {tag:?}"))
}

fn gains(neutral: Triple) -> Result<Triple> {
    ensure!(
        neutral.iter().all(|v| v.is_finite() && *v > 0.),
        "invalid camera neutral"
    );
    let g = neutral.map(|v| neutral[1] / v);
    ensure!(g.iter().all(|v| v.is_finite()), "non-finite white balance");
    Ok(g)
}

fn white_balance(root: &IFD, matrix: &Matrix) -> Result<(Triple, serde_json::Value)> {
    match (
        root.has_entry(D::AsShotNeutral),
        root.has_entry(D::AsShotWhiteXY),
    ) {
        (true, true) => bail!("conflicting AsShotNeutral and AsShotWhiteXY"),
        (false, false) => bail!("missing shot white balance, no automatic fallback"),
        (true, false) => {
            let neutral = numbers::<3>(root, D::AsShotNeutral)?;
            let gain = gains(neutral)?;
            Ok((
                gain,
                json!({"source":"AsShotNeutral","raw":neutral,"gain":gain}),
            ))
        }
        (false, true) => {
            let [x, y] = numbers::<2>(root, D::AsShotWhiteXY)?;
            ensure!(x > 0. && y > 0. && x + y < 1., "invalid white point");
            let gain = gains(mul(matrix, [x / y, 1., (1. - x - y) / y]))?;
            Ok((
                gain,
                json!({"source":"AsShotWhiteXY + ColorMatrix1","raw":[x,y],"gain":gain}),
            ))
        }
    }
}

const XYZ_TO_RGB: Matrix = [
    [3.2404542, -1.5371385, -0.4985314],
    [-0.969266, 1.8760108, 0.041556],
    [0.0556434, -0.2040259, 1.0572252],
];

fn camera_to_rgb(camera: Matrix, gain: Triple) -> Result<Matrix> {
    // Map the balanced unit neutral onto the D65 calibration white, once.
    let white = mul(&camera, [0.95047, 1., 1.08883]);
    ensure!(white.iter().all(|v| *v > 0.), "bad calibration white");
    let inv = inverse(camera)?;
    let mut m = [[0.; 3]; 3];
    for c in 0..3 {
        let column = mul(&XYZ_TO_RGB, inv.map(|r| r[c] * white[c] * gain[c]));
        for i in 0..3 {
            m[i][c] = column[i];
        }
    }
    Ok(m)
}

struct Bayer {
    area: [u32; 4], // active bounds: top, left, bottom, right
    pattern: [usize; 4],
    black: f32,
    white: f32,
    transform: Matrix,
}

impl Bayer {
    fn develop(&self, samples: &[u16], stride: usize) -> Rgb32FImage {
        let [t, l, b, r] = self.area.map(|v| v as usize);
        let (w, h) = (r - l, b - t);
        let channel = |x: usize, y: usize| self.pattern[(y % 2) * 2 + x % 2];
        let value = |x: usize, y: usize| {
            (f32::from(samples[(y + t) * stride + x + l]) - self.black) / (self.white - self.black)
        };
        Rgb32FImage::from_fn(w as u32, h as u32, |x, y| {
            let (x, y) = (x as usize, y as usize);
            let mut sum = [0.; 3];
            let mut count = [0_u8; 3];
            for j in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for i in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let c = channel(i, j);
                    sum[c] += value(i, j);
                    count[c] += 1;
                }
            }
            let mut pixel = std::array::from_fn(|i| sum[i] / f32::from(count[i]));
            pixel[channel(x, y)] = value(x, y);
            Rgb(mul(&self.transform, pixel))
        })
    }
}

// rawler 0.8.0 follows LONG offsets but can miss TIFF type IFD (13).
// Both occupy four bytes in classic TIFF. Only normalize the SubIFDs
// type in the private decoder buffer, leaving its offsets and payload intact.
fn normalize_subifds(data: &mut [u8]) -> Result<bool> {
    let little = match data.get(..4) {
        Some(b"II*\0") => true,
        Some(b"MM\0*") => false,
        _ => bail!("expected classic TIFF header"),
    };
    let word = |v| {
        if little {
            u16::from_le_bytes(v)
        } else {
            u16::from_be_bytes(v)
        }
    };
    let ptr = data.get(4..8).context("missing root offset")?.try_into()?;
    let start = if little {
        u32::from_le_bytes(ptr)
    } else {
        u32::from_be_bytes(ptr)
    } as usize;
    ensure!(start >= 8, "invalid root IFD offset");
    let root = data.get_mut(start..).context("root IFD out of file")?;
    let count = usize::from(word(root.get(..2).context("short IFD")?.try_into()?));
    let mut changed = false;
    for entry in root
        .get_mut(2..2 + 12 * count)
        .context("truncated IFD")?
        .as_chunks_mut::<12>()
        .0
    {
        if word([entry[0], entry[1]]) == 330 && word([entry[2], entry[3]]) == 13 {
            entry[2..4].copy_from_slice(if little { &[4, 0] } else { &[0, 4] });
            changed = true;
        }
    }
    Ok(changed)
}

pub fn read(data: &[u8]) -> Result<Frame> {
    let mut private = data.to_vec();
    let normalized = normalize_subifds(&mut private)?;
    let file = RawSource::new_from_shared_vec(private.into());
    let decoder = rawler::get_decoder(&file)?;
    ensure!(decoder.format_hint() == FormatHint::DNG, "not a DNG");
    let root = decoder
        .ifd(WellKnownIFD::Root)?
        .context("missing root IFD")?;
    let raw = decoder.ifd(WellKnownIFD::Raw)?.context("missing RAW IFD")?;
    ensure!(root.has_entry(D::DNGVersion), "missing DNGVersion");
    ensure!(
        integer(&raw, T::PhotometricInt)? == 32803 && integer(&raw, T::SamplesPerPixel)? == 1,
        "only single-plane Bayer DNG is supported in this experiment"
    );
    for tag in [
        D::OpcodeList1,
        D::OpcodeList2,
        D::OpcodeList3,
        D::LinearizationTable,
        D::CameraCalibration1,
        D::CameraCalibration2,
        D::CameraCalibration3,
        D::AnalogBalance,
        D::ColorMatrix2,
        D::ColorMatrix3,
        D::ForwardMatrix1,
        D::ForwardMatrix2,
        D::ForwardMatrix3,
        D::BlackLevelDeltaH,
        D::BlackLevelDeltaV,
        D::AsShotICCProfile,
        D::ProfileGainTableMap,
    ] {
        ensure!(
            !raw.has_entry(tag) && !root.has_entry(tag),
            "unvalidated {tag:?}"
        );
    }
    let (w, h) = (
        integer(&raw, T::ImageWidth)?,
        integer(&raw, T::ImageLength)?,
    );
    check_size(w, h)?;
    let bits = integer(&raw, T::BitsPerSample)?;
    let compression = integer(&raw, T::Compression)?;
    ensure!(
        (8..=16).contains(&bits) && matches!(compression, 1 | 7),
        "unsupported RAW depth {bits} / compression {compression}"
    );
    let orientation = if root.has_entry(T::Orientation) {
        integer(&root, T::Orientation)?
    } else {
        1
    };
    ensure!(
        integer(&root, D::CalibrationIlluminant1)? == 21,
        "only D65 calibration is tested"
    );
    let values = numbers::<9>(&root, D::ColorMatrix1)?;
    let matrix: Matrix = std::array::from_fn(|i| std::array::from_fn(|j| values[i * 3 + j]));
    let (gain, wb) = white_balance(&root, &matrix)?;
    let transform = camera_to_rgb(matrix, gain)?;
    let area = if raw.has_entry(D::ActiveArea) {
        let coords = numbers::<4>(&raw, D::ActiveArea)?;
        ensure!(
            coords.iter().all(|v| *v >= 0. && v.fract() == 0.),
            "invalid active coordinates"
        );
        coords.map(|v| v as u32)
    } else {
        [0, 0, h, w]
    };
    let [t, l, b, r] = area;
    ensure!(
        b <= h && r <= w && b.saturating_sub(t) >= 2 && r.saturating_sub(l) >= 2,
        "invalid ActiveArea"
    );
    let [black] = numbers::<1>(&raw, D::BlackLevel)?;
    let [white] = numbers::<1>(&raw, D::WhiteLevel)?;
    ensure!(
        black >= 0. && white > black && white <= (1_u32 << bits) as f32 - 1.,
        "invalid black/white level"
    );
    ensure!(
        numbers::<2>(&raw, T::CFARepeatPatternDim)? == [2., 2.],
        "unsupported CFA size"
    );
    if raw.has_entry(D::CFAPlaneColor) {
        ensure!(
            numbers::<3>(&raw, D::CFAPlaneColor)? == [0., 1., 2.],
            "unsupported CFA colors"
        );
    }
    if raw.has_entry(D::CFALayout) {
        ensure!(integer(&raw, D::CFALayout)? == 1, "unsupported CFA layout");
    }
    let pattern = numbers::<4>(&raw, T::CFAPattern)?.map(|v| v as usize);
    ensure!(
        matches!(
            pattern,
            [0, 1, 1, 2] | [2, 1, 1, 0] | [1, 0, 2, 1] | [1, 2, 0, 1]
        ),
        "unsupported Bayer order"
    );
    let decoded = decoder.raw_image(&file, &RawDecodeParams::default(), false)?;
    let RawImageData::Integer(samples) = decoded.data else {
        bail!("not integer sensor data")
    };
    ensure!(
        decoded.cpp == 1
            && decoded.width == w as usize
            && decoded.height == h as usize
            && samples.len() == w as usize * h as usize,
        "sensor size mismatch"
    );
    let mut hash = Sha256::new();
    for &v in &samples {
        hash.update(v.to_le_bytes());
    }
    let pixels = Bayer {
        area,
        pattern,
        black,
        white,
        transform,
    }
    .develop(&samples, w as usize);
    let (date_source, date) = root
        .get_entry_recursive(ExifTag::DateTimeOriginal)
        .and_then(|e| e.as_string())
        .map(|v| ("DateTimeOriginal", Some(v)))
        .or_else(|| {
            root.get_entry(ExifTag::ModifyDate)
                .and_then(|e| e.as_string())
                .map(|v| ("DateTime", Some(v)))
        })
        .unwrap_or(("missing", None));
    Frame::oriented(
        pixels,
        orientation,
        json!({
            "decoder":"rawler 0.8.0", "stored_size":[w,h], "bits":bits, "compression":compression,
            "root_ifd":root.offset, "raw_ifd":raw.offset, "active_tlbr":area,
            "subifd_type_13_normalized":normalized,
            "cfa":pattern, "black":black, "white":white, "date":date, "date_source":date_source, "wb":wb,
            "matrix_d65":matrix,"camera_to_linear_srgb":transform,
            "sensor_u16le_sha256":format!("{:x}",hash.finalize())
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_subifd_type_changes() {
        for mut bytes in [
            *b"II*\0\x08\0\0\0\x01\0\x4a\x01\x0d\0\x01\0\0\0\x30\0\0\0",
            *b"MM\0*\0\0\0\x08\0\x01\x01\x4a\0\x0d\0\0\0\x01\0\0\0\x30",
        ] {
            let original = bytes;
            assert!(normalize_subifds(&mut bytes).unwrap());
            assert_eq!(&bytes[..12], &original[..12]);
            assert_eq!(&bytes[14..], &original[14..]);
            assert!(!normalize_subifds(&mut bytes).unwrap());
            assert!(normalize_subifds(&mut bytes[..18]).is_err());
        }
    }
    #[test]
    fn invalid_neutrals_and_singular_matrices_fail() {
        for x in [f32::NAN, -1., 0., f32::INFINITY] {
            assert!(gains([1., x, 1.]).is_err());
        }
        assert!(camera_to_rgb([[1.; 3]; 3], [1.; 3]).is_err());
        assert_eq!(gains([0.25, 0.5, 0.125]).unwrap(), [2., 1., 4.]);
    }

    #[test]
    fn balanced_camera_neutral_stays_neutral() {
        let m = camera_to_rgb(
            [[0.47, 0., 0.], [0., 1., 0.], [0., 0., 0.62]],
            [2., 1., 1.5],
        )
        .unwrap();
        for v in mul(&m, [0.25, 0.5, 1. / 3.]) {
            assert!((v - 0.5).abs() < 2e-6);
        }
    }
}
