//! E4: trajectory experiment in 3840x2160 coordinates, not an image tracker.
//! Two independent depth tracks, a masked gap, and a fixed smooth blend zone.
use serde::Serialize;
use std::f64::consts::TAU;

const WIDTH: f64 = 3840.;
const N: usize = 60;
const TARGET: f64 = 5.;

#[derive(Clone, Copy, Debug, Serialize)]
enum Model {
    Global,
    Subject,
    Layered,
}

#[derive(Clone, Copy)]
struct Frame {
    trend: [f64; 2],
    jitter: [f64; 2],
    observed: [Option<f64>; 2],
}

fn scene(orbit: bool) -> Vec<Frame> {
    (0..N)
        .map(|i| {
            let t = i as f64;
            let trend = if orbit {
                [32. * (t / 24.).sin(), 2.5 * t + 24. * (t / 18.).cos()]
            } else {
                [-3. * t, -0.6 * t]
            };
            let pan = 13. * (t * TAU / 3.7).sin() + 7. * (t * TAU / 2.4).cos();
            let lateral = 4. * (t * TAU / 5.).cos();
            let jitter = [pan + 1.35 * lateral, pan + 0.25 * lateral];
            let mut observed = std::array::from_fn(|j| {
                Some(trend[j] + jitter[j] + 0.3 * (t * 3.3 + j as f64).sin())
            });
            if (24..=26).contains(&i) {
                observed[0] = None;
            }
            Frame {
                trend,
                jitter,
                observed,
            }
        })
        .collect()
}

// Local linear regression handles asymmetric windows without flattening the pan.
fn estimate(track: &[Frame], i: usize, plane: usize) -> Option<f64> {
    let here = track[i].observed[plane]?;
    let mut n = 0.;
    let (mut x, mut y, mut xx, mut xy) = (0., 0., 0., 0.);
    for (k, frame) in track
        .iter()
        .enumerate()
        .take(i + 6)
        .skip(i.saturating_sub(5))
    {
        if let Some(v) = frame.observed[plane] {
            let d = k as f64 - i as f64;
            n += 1.;
            x += d;
            y += v;
            xx += d * d;
            xy += d * v;
        }
    }
    let det = n * xx - x * x;
    if det <= 0. {
        return None;
    }
    Some((y * xx - x * xy) / det - here)
}

#[derive(Serialize)]
struct ResultRow {
    model: Model,
    crop_percent: f64,
    rms_before: [f64; 2],
    rms_after: [f64; 2],
    worst_frame: [usize; 2],
    worst_px: [f64; 2],
    line_p95_px: f64,
    jacobian_lower_bound: f64,
    margin_px: f64,
    missing_subject: Vec<usize>,
    budget_limited: Vec<usize>,
    corrections: Vec<[f64; 2]>,
}

fn warp(x: f64, center: f64, [subject, bg]: [f64; 2]) -> f64 {
    // One rigid region around the subject, another beyond a 600 px transition.
    let t = (((x - center).abs() - 400.) / 600.).clamp(0., 1.);
    x + subject + (bg - subject) * t * t * (3. - 2. * t)
}

fn evaluate(frames: &[Frame], model: Model, loss: f64) -> ResultRow {
    let budget = WIDTH * loss / 2.;
    let scale = 1. / (1. - loss);
    let mut result = ResultRow {
        model,
        crop_percent: 100. * loss,
        rms_before: [0.; 2],
        rms_after: [0.; 2],
        worst_frame: [0; 2],
        worst_px: [0.; 2],
        line_p95_px: 0.,
        jacobian_lower_bound: 1.,
        margin_px: budget,
        missing_subject: vec![],
        budget_limited: vec![],
        corrections: vec![],
    };
    let mut lines = Vec::new();
    for (i, f) in frames.iter().enumerate() {
        let bg = estimate(frames, i, 1).unwrap();
        let subject = estimate(frames, i, 0).unwrap_or_else(|| {
            result.missing_subject.push(i);
            bg
        });
        let wanted = match model {
            Model::Global => [(subject + bg) / 2.; 2],
            Model::Subject => [subject; 2],
            Model::Layered => [bg + (subject - bg).clamp(-4., 4.), bg],
        };
        let correction = wanted.map(|c| c.clamp(-budget, budget));
        if correction != wanted {
            result.budget_limited.push(i);
        }
        result.corrections.push(correction);
        // The largest derivative of smoothstep is 1.5. Check the complete
        // transition, including locations between the sampled validation points.
        let bound = 1. - 1.5 * (correction[0] - correction[1]).abs() / 600.;
        result.jacobian_lower_bound = result.jacobian_lower_bound.min(bound);
        let center = WIDTH / 2. + f.observed[0].unwrap_or(0.);
        let project = |x| warp(x, center, correction);
        result.margin_px = result
            .margin_px
            .min(budget - project(0.))
            .min(project(WIDTH) - (WIDTH - budget));
        // Holdout coordinates use known motion without the estimator's observation noise.
        for (j, start) in [2050., 3350.].into_iter().enumerate() {
            let expected = start + f.trend[j];
            let observed = expected + f.jitter[j];
            let residual = (project(observed) - expected) * scale;
            result.rms_before[j] += (f.jitter[j] * scale).powi(2);
            result.rms_after[j] += residual.powi(2);
            if residual.abs() > result.worst_px[j] {
                result.worst_px[j] = residual.abs();
                result.worst_frame[j] = i;
            }
        }
        // A vertical protected edge and an oblique line crossing the blend.
        for (a, b) in [
            (center + 140., center + 140.),
            (center + 260., center + 1250.),
        ] {
            let dx = project(b) - project(a);
            let normal = 1800_f64.hypot(dx);
            let deviation = (0..=100)
                .map(|s| {
                    let u = s as f64 / 100.;
                    (project(a + (b - a) * u) - project(a) - u * dx).abs() * 1800. / normal * scale
                })
                .fold(0_f64, f64::max);
            lines.push(deviation);
        }
    }
    lines.sort_by(f64::total_cmp);
    result.line_p95_px = lines[(lines.len() * 95).div_ceil(100) - 1];
    result.rms_before = result.rms_before.map(|v| (v / frames.len() as f64).sqrt());
    result.rms_after = result.rms_after.map(|v| (v / frames.len() as f64).sqrt());
    result
}

fn report(orbit: bool) -> serde_json::Value {
    let track = scene(orbit);
    let results = [Model::Global, Model::Subject, Model::Layered].map(|model| {
        let same_view = [0.006, 0.025].map(|limit| evaluate(&track, model, limit));
        let matched = (0..=30)
            .map(|i| evaluate(&track, model, i as f64 / 1000.))
            .find(|r| r.rms_after.iter().all(|&v| v <= TARGET));
        serde_json::json!({"model":model,"same_view":same_view,"first_under_target":matched})
    });
    serde_json::json!({"intended":track.iter().map(|f|f.trend).collect::<Vec<_>>(),
        "observations":track.iter().map(|f|f.observed).collect::<Vec<_>>(),"results":results})
}

fn main() {
    println!(
        "{}",
        serde_json::json!({"max_rms_target_px":TARGET,"side":report(false),"orbit":report(true)})
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_exposed_edge_or_fold_and_occlusion_is_visible() {
        for orbit in [false, true] {
            for model in [Model::Global, Model::Subject, Model::Layered] {
                for loss in [0., 0.006, 0.025] {
                    let row = evaluate(&scene(orbit), model, loss);
                    assert!(row.margin_px >= -1e-9 && row.jacobian_lower_bound > 0.);
                    assert_eq!(row.missing_subject, [24, 25, 26]);
                    assert!(row.line_p95_px <= 2.);
                    if loss == 0.025 {
                        for (after, before) in row.rms_after.iter().zip(row.rms_before) {
                            assert!(*after <= before * 0.5);
                        }
                    }
                    if loss == 0. {
                        assert_eq!(row.corrections, vec![[0., 0.]; N]);
                    }
                }
            }
        }
    }
    #[test]
    fn intentional_constant_velocity_is_unchanged() {
        let mut track = scene(false);
        for frame in &mut track {
            frame.observed = frame.trend.map(Some);
        }
        for i in 0..N {
            for j in 0..2 {
                assert!(estimate(&track, i, j).unwrap().abs() < 1e-9);
            }
        }
    }
}
