//! Source-frame speed steps. Piecewise constant rates, no curve fitting.
use anyhow::{Context, Result, ensure};
use num::{BigRational as Q, ToPrimitive, Zero};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Timeline {
    fps: [u32; 2],
    segments: Vec<Segment>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Segment {
    frames: u32,
    speed: [u32; 2],
}

#[derive(Serialize, Debug)]
pub struct Map {
    fps: [u32; 2],
    source_count: u32,
    samples: Vec<Sample>,
}

#[derive(Serialize, Debug)]
struct Sample {
    index: usize,
    left: u32,
    right: u32,
    alpha: f64,
    delay_cs: u64,
}

fn ratio([a, b]: [u32; 2]) -> Result<Q> {
    ensure!(a > 0 && b > 0, "rate must be positive");
    Ok(Q::new(a.into(), b.into()))
}

fn whole(n: usize) -> Q {
    Q::from_integer(n.into())
}

pub fn sample(t: Timeline) -> Result<Map> {
    let fps = ratio(t.fps)?;
    ensure!(
        !t.segments.is_empty() && t.segments.len() <= 64,
        "expected 1 to 64 rate steps"
    );
    let mut end = Q::zero();
    let mut spans = Vec::new();
    let mut total = 0_u32;
    for s in t.segments {
        ensure!(s.frames > 0, "empty segment");
        let speed = ratio(s.speed)?;
        let start = end.clone();
        end += whole(s.frames as usize) / &speed;
        spans.push((start, end.clone(), total, speed));
        total = total
            .checked_add(s.frames)
            .context("too many source frames")?;
    }
    let n = end
        .round()
        .to_integer()
        .to_usize()
        .context("frame count overflow")?;
    ensure!(
        (1..=1_000_000).contains(&n),
        "unsupported experiment length"
    );
    let mut samples = Vec::with_capacity(n);
    let mut previous = 0;
    let mut span = 0;
    for index in 0..n {
        let time = whole(index);
        while time >= spans[span].1 {
            span += 1;
        }
        let (start, _, base, speed) = &spans[span];
        let source = (time - start) * speed + whole(*base as usize);
        let left = source.to_integer().to_u32().context("source overflow")?;
        let alpha = if left == total - 1 {
            0.
        } else {
            source.fract().to_f64().context("bad fraction")?
        };
        let right = if alpha == 0. { left } else { left + 1 };
        let deadline = (whole(index + 1) * whole(100) / &fps)
            .round()
            .to_integer()
            .to_u64()
            .context("delay overflow")?;
        samples.push(Sample {
            index,
            left,
            right,
            alpha,
            delay_cs: deadline - previous,
        });
        previous = deadline;
    }
    Ok(Map {
        fps: t.fps,
        source_count: total,
        samples,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn segment(frames: u32, a: u32, b: u32) -> Segment {
        Segment {
            frames,
            speed: [a, b],
        }
    }
    #[test]
    fn v07_half_speed_and_boundary_hold() {
        let frames = sample(Timeline {
            fps: [30, 1],
            segments: vec![segment(150, 1, 1), segment(150, 1, 2)],
        })
        .unwrap()
        .samples;
        assert_eq!(frames.len(), 450);
        assert_eq!(frames[150].left, 150);
        assert_eq!(frames[151].alpha, 0.5);
        assert_eq!(frames[449].right, 299);
        assert_eq!(frames[449].alpha, 0.);
        assert!(frames.windows(2).all(|w| w[0].left <= w[1].left));
        assert_eq!(frames.iter().map(|f| f.delay_cs).sum::<u64>(), 1500);
    }
    #[test]
    fn no_rounding_per_step_and_fractional_rate() {
        let frames = sample(Timeline {
            fps: [30000, 1001],
            segments: vec![segment(1, 2, 1), segment(1, 2, 1), segment(299, 1, 1)],
        })
        .unwrap()
        .samples;
        assert_eq!(frames.len(), 300);
        assert_eq!(frames[1].left, 2);
        assert_eq!(frames.iter().map(|f| f.delay_cs).sum::<u64>(), 1001);
    }
    #[test]
    fn gif_delays_and_invalid_rates() {
        let frames = sample(Timeline {
            fps: [15, 1],
            segments: vec![segment(150, 1, 1)],
        })
        .unwrap()
        .samples;
        assert_eq!(frames.iter().map(|f| f.delay_cs).sum::<u64>(), 1000);
        assert!(frames.iter().all(|f| matches!(f.delay_cs, 6 | 7)));
        for s in [segment(1, 0, 1), segment(0, 1, 1), segment(1, 1, 0)] {
            assert!(
                sample(Timeline {
                    fps: [15, 1],
                    segments: vec![s]
                })
                .is_err()
            );
        }
    }
}
