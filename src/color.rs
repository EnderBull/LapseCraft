//! Reference math. RGB and exposure stay linear until the output transform.
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

pub type Rgb = [f32; 3];
pub type Matrix = [Rgb; 3];

pub fn mul(matrix: &Matrix, [r, g, b]: Rgb) -> Rgb {
    matrix.map(|[x, y, z]| x * r + y * g + z * b)
}

pub fn inverse([a, b, c]: Matrix) -> Result<Matrix> {
    let cross = |u: Rgb, v: Rgb| {
        [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ]
    };
    let adj = [cross(b, c), cross(c, a), cross(a, b)];
    let det = mul(&adj, a)[0];
    ensure!(
        det.is_finite() && det.abs() > 1e-7,
        "singular camera matrix"
    );
    Ok(std::array::from_fn(|i| adj.map(|v| v[i] / det)))
}

pub fn linear(x: f32) -> f32 {
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

pub fn srgb16(x: f32) -> u16 {
    let y = if x <= 0.0031308 {
        12.92 * x
    } else {
        1.055 * x.powf(1. / 2.4) - 0.055
    };
    (y.clamp(0., 1.) * 65535.).round() as u16
}

#[derive(Clone, Default, Serialize, Deserialize, Debug)]
#[serde(transparent)]
struct Curve(Vec<(usize, f32)>);

impl Curve {
    fn validate(&self, frames: usize, min: f32, max: f32) -> Result<()> {
        ensure!(
            self.0.windows(2).all(|v| v[0].0 < v[1].0),
            "duplicate or unordered keyframes"
        );
        for &(frame, value) in &self.0 {
            ensure!(
                frame < frames && (min..=max).contains(&value),
                "invalid keyframe {frame} = {value}"
            );
        }
        Ok(())
    }

    fn at(&self, frame: usize) -> f32 {
        let i = self.0.partition_point(|key| key.0 < frame);
        match (self.0[..i].last(), self.0.get(i)) {
            (_, Some(&(x, y))) if x == frame || i == 0 => y,
            (Some(&(x, y)), Some(&(u, v))) => y + (v - y) * ((frame - x) as f32 / (u - x) as f32),
            (Some(&(_, y)), None) => y,
            _ => 0.,
        }
    }
}

/// Independent linear curves indexed by source frame. No implicit auto white balance.
#[derive(Default, Deserialize, Serialize, Debug)]
#[serde(default, deny_unknown_fields)]
pub struct Recipe {
    ev: Curve,
    wb_stops: [Curve; 3],
    hue_degrees: [Curve; 3],
    saturation_delta: [Curve; 3],
}

impl Recipe {
    pub fn validate(&self, frames: usize) -> Result<()> {
        self.ev.validate(frames, -12., 12.)?;
        for curve in &self.wb_stops {
            curve.validate(frames, -4., 4.)?;
        }
        for curve in &self.hue_degrees {
            curve.validate(frames, -45., 45.)?;
        }
        for curve in &self.saturation_delta {
            curve.validate(frames, -1., 1.)?;
        }
        Ok(())
    }

    pub fn at(&self, frame: usize) -> Grade {
        let ev = self.ev.at(frame);
        let gain = self.wb_stops.each_ref().map(|c| (ev + c.at(frame)).exp2());
        // Rotate each primary's chromatic component around the gray axis.
        // Store only the delta so that zero settings are a true identity.
        let mut delta = [[0.; 3]; 3];
        for c in 0..3 {
            let angle = self.hue_degrees[c].at(frame).to_radians();
            let sat = 1. + self.saturation_delta[c].at(frame);
            let (sin, cos) = angle.sin_cos();
            let mut axis = [-1. / 3.; 3];
            axis[c] = 2. / 3.;
            for i in 0..3 {
                let tangent = (axis[(i + 2) % 3] - axis[(i + 1) % 3]) / 3_f32.sqrt();
                delta[i][c] = (sat * cos - 1.) * axis[i] + (sat * sin) * tangent;
            }
        }
        Grade { gain, delta }
    }
}

#[derive(Debug, Serialize, PartialEq)]
pub struct Grade {
    gain: Rgb,
    delta: Matrix,
}

impl Grade {
    pub fn apply(&self, pixel: Rgb) -> Rgb {
        let p: Rgb = std::array::from_fn(|i| pixel[i] * self.gain[i]);
        let gray = p[0] + ((p[1] - p[0]) + (p[2] - p[0])) / 3.;
        let change = mul(&self.delta, p.map(|v| v - gray));
        std::array::from_fn(|i| p[i] + change[i])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_primary_control_has_a_distinct_response_and_keeps_gray() {
        let mut responses = vec![];
        for i in 0..6 {
            let mut r = Recipe::default();
            if i < 3 {
                r.hue_degrees[i].0.push((1, 18.));
            } else {
                r.saturation_delta[i - 3].0.push((1, 0.3));
            }
            let g = r.at(1);
            for x in [-0.1, 0., 0.1, 0.5, 1., 2.] {
                assert_eq!(g.apply([x; 3]), [x; 3]);
            }
            let mixed = [0.8, 0.5, 0.1];
            let response = g.apply(mixed);
            assert_ne!(response, mixed);
            assert!(!responses.contains(&response));
            responses.push(response);
        }
    }

    #[test]
    fn endpoints_midpoint_held_values_and_reopen() {
        let r: Recipe =
            serde_json::from_str(r#"{"ev":[[1,0],[3,2],[5,-1]],"wb_stops":[[[2,1]],[],[]]}"#)
                .unwrap();
        let reopened: Recipe = serde_json::from_slice(&serde_json::to_vec(&r).unwrap()).unwrap();
        for (i, y) in [(0, 1.), (1, 1.), (2, 2.), (3, 4.), (5, 0.5), (6, 0.5)] {
            assert_eq!(r.at(i), reopened.at(i));
            assert_eq!(r.at(i).apply([1.; 3]), [2. * y, y, y]);
        }
    }

    #[test]
    fn invalid_curves_and_unknown_fields_fail() {
        for keys in [
            vec![(0, 1.), (0, 1.)],
            vec![(1, 1.), (0, 1.)],
            vec![(2, 1.)],
            vec![(0, f32::NAN)],
        ] {
            assert!(Curve(keys).validate(2, -1., 1.).is_err());
        }
        assert!(serde_json::from_str::<Recipe>(r#"{"exposure":1}"#).is_err());
    }

    #[test]
    fn exact_zero_bypass_and_srgb_roundtrip() {
        let g = Recipe::default().at(0);
        let p = [-0.35, 0.9, 3.1];
        assert_eq!(g.apply(p), p);
        for x in 0..=u16::MAX {
            assert_eq!(srgb16(linear(f32::from(x) / 65535.)), x);
        }
    }
}
