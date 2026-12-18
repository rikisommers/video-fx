//! Analog Video: a picture recorded to tape, played back as composite video, shown on a CRT.
//!
//! Written from the published signal specifications and public format figures, not from any
//! other implementation:
//!
//! - **Raster.** Work happens on scan lines: 480 active lines of 754 samples (4 × the colour
//!   subcarrier across the 52.66 µs active line) in SD, 960 lines in Fine, or the picture's own
//!   lines in Source, always at a whole multiple of 754 samples per line so the subcarrier neither
//!   aliases nor leaks through the decoder. Bandwidths are in MHz and times in µs of that line, so
//!   the look does not depend on the raster.
//! - **Signal** (`signal.rs`). Gamma-encoded R'G'B' → Y'IQ. Tape: luma and chroma low-passed
//!   separately (VHS "colour-under"), record peaking, noise, hue drift, grain, RF specks, the
//!   top-line disturbance. Damage: line timing error, tears, the head-switching skew, a
//!   mistracking band, dropouts of several kinds, hum bar, exposure flashes, echo, vertical roll.
//!   Composite: quadrature modulation onto a 3.579545 MHz subcarrier whose phase flips each line
//!   and frame, an optional circuit-bend stage (a resonant band-pass driven into a soft clip, with
//!   feedback), and notch or comb decoding. Waves: moving bands over the picture.
//! - **Post.** RGB split, bloom in the signal, halation.
//! - **Screen** (`screen.rs`). Optional CRT: beam and scanlines, five phosphor masks, bloom,
//!   flicker, a camera's scan bands, faceplate and lens geometry, convergence, glass glow,
//!   spectral bloom, moiré and rainbow interference, vignette.

mod params;
mod screen;
mod signal;

use rayon::prelude::*;

use self::params::{FORMATS, PARAMS, PRESETS};
use self::signal::{SD_LINES, SD_SAMPLES, Sig};
use crate::blur::gaussian;
use crate::frame::Frame;
use crate::param::{ParamDesc, Values};
use crate::{Effect, Preset, RenderCx, luma, px_scale};

/// The Analog Video effect.
pub struct AnalogVideo;

impl Effect for AnalogVideo {
    fn id(&self) -> &'static str {
        "analog_video"
    }

    fn label(&self) -> &'static str {
        "Analog Video"
    }

    fn description(&self) -> &'static str {
        "Tape, composite video and CRT: colour-under smear, rainbowing, circuit bending, signal damage, phosphor masks, scan bands."
    }

    fn params(&self) -> &'static [ParamDesc] {
        PARAMS
    }

    fn presets(&self) -> &'static [Preset] {
        PRESETS
    }

    fn render_linear(&self, frame: &mut Frame, v: &Values, cx: &RenderCx) {
        let (w, h) = (frame.w, frame.h);
        if w == 0 || h == 0 {
            return;
        }
        let mix = v.f("mix");
        let original = (mix < 1.0).then(|| frame.px.clone());
        let fmt = FORMATS[v.choice("format").min(FORMATS.len() - 1)];
        let raster = v.choice("raster");
        let crt = v.choice("screen") == 1;
        let mult = match raster {
            0 => 1,
            1 => 2,
            _ => ((w as f32 / SD_SAMPLES as f32).round() as usize).max(1),
        };
        let lines = match raster {
            0 => SD_LINES,
            1 => SD_LINES * 2,
            _ => h,
        };
        let n = SD_SAMPLES * mult;
        let seed = v.int("seed") as u32;

        // Signal: gamma-encoded R'G'B' on the raster, then Y'IQ.
        let [r, g, b] = frame.planes().map(|p| {
            let enc: Vec<f32> = p.into_iter().map(|c| c.max(0.0).powf(1.0 / 2.4)).collect();
            signal::resize(&enc, w, h, n, lines, false)
        });
        let len = n * lines;
        let (mut y, mut i, mut q) = (vec![0.0f32; len], vec![0.0f32; len], vec![0.0f32; len]);
        y.par_iter_mut()
            .zip(i.par_iter_mut())
            .zip(q.par_iter_mut())
            .enumerate()
            .for_each(|(k, ((y, i), q))| {
                let (r, g, b) = (r[k], g[k], b[k]);
                *y = 0.299 * r + 0.587 * g + 0.114 * b;
                *i = 0.5959 * r - 0.2746 * g - 0.3213 * b;
                *q = 0.2115 * r - 0.5227 * g + 0.3112 * b;
            });
        let mut s = Sig {
            n,
            mult,
            lines,
            fs: n as f32 / signal::ACTIVE_US,
            frame: cx.frame_index,
            fps: cx.fps as f32,
            seed,
            y,
            i,
            q,
        };
        signal::tape(&mut s, v, &fmt);
        signal::damage(&mut s, v, &fmt);
        signal::composite(&mut s, v);
        let mut rgb = signal::to_rgb(&s, v);
        signal::post_sharpen(&mut rgb, &s, v.f("post_sharpen"));
        signal::waves(&mut rgb, &s, v);
        drop(s);

        // Back to the frame's size and to linear light.
        let mut out = rgb.map(|p| {
            let mut p = signal::resize(&p, n, lines, w, h, crt && raster != 2);
            p.par_iter_mut()
                .for_each(|c| *c = c.clamp(0.0, 1.5).powf(2.4));
            p
        });

        post(&mut out, w, h, v);

        let mut alpha: Vec<f32> = frame.px.iter().map(|p| p[3]).collect();
        if crt {
            let screen_lines = if raster == 2 {
                (h as f32 / 2.25).round().max(1.0) as usize
            } else {
                lines
            };
            screen::screen(&mut out, &mut alpha, w, h, screen_lines, v, cx);
        }

        // Final brightness and contrast, on the display-encoded picture.
        let (bright, contrast) = (v.f("brightness"), v.f("contrast"));
        if bright != 0.0 || contrast != 1.0 {
            out.par_iter_mut().for_each(|p| {
                p.iter_mut().for_each(|c| {
                    let e = c.max(0.0).powf(1.0 / 2.4);
                    *c = ((e - 0.5) * contrast + 0.5 + bright).max(0.0).powf(2.4);
                })
            });
        }

        frame.set_planes(&out);
        frame
            .px
            .par_iter_mut()
            .zip(alpha.par_iter())
            .for_each(|(p, a)| p[3] = *a);
        if let Some(orig) = original {
            frame
                .px
                .par_iter_mut()
                .zip(orig.par_iter())
                .for_each(|(p, o)| {
                    for c in 0..4 {
                        p[c] = o[c] + (p[c] - o[c]) * mix;
                    }
                });
        }
    }
}

/// Signal-path colour controls at the frame's size: RGB split, bloom, halation.
fn post(p: &mut [Vec<f32>; 3], w: usize, h: usize, v: &Values) {
    let scale = px_scale(h);
    let split = v.f("rgb_split") * scale;
    if split > 0.0 {
        let (sn, cs) = v.f("rgb_split_angle").to_radians().sin_cos();
        let (dx, dy) = (cs * split, sn * split);
        for (c, sign) in [(0usize, 1.0f32), (2, -1.0)] {
            let src = p[c].clone();
            p[c].par_chunks_mut(w).enumerate().for_each(|(y, row)| {
                for (x, o) in row.iter_mut().enumerate() {
                    let sx = (x as f32 - sign * dx).clamp(0.0, (w - 1) as f32);
                    let sy = (y as f32 - sign * dy).clamp(0.0, (h - 1) as f32);
                    let (x0, y0) = (sx as usize, sy as usize);
                    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
                    let (tx, ty) = (sx - x0 as f32, sy - y0 as f32);
                    let a = src[y0 * w + x0] + (src[y0 * w + x1] - src[y0 * w + x0]) * tx;
                    let b = src[y1 * w + x0] + (src[y1 * w + x1] - src[y1 * w + x0]) * tx;
                    *o = a + (b - a) * ty;
                }
            });
        }
    }
    let glow = v.f("signal_glow");
    let hal = v.f("halation");
    if glow > 0.0 || hal > 0.0 {
        let bright: Vec<f32> = (0..w * h)
            .into_par_iter()
            .map(|k| (luma(p[0][k], p[1][k], p[2][k]) - 0.5).max(0.0))
            .collect();
        let mut wide = bright.clone();
        gaussian(&mut wide, w, h, 16.0 * scale);
        let mut glow_planes = Vec::new();
        if glow > 0.0 {
            for c in p.iter() {
                let mut b = c.clone();
                gaussian(&mut b, w, h, 6.0 * scale);
                glow_planes.push(b);
            }
        }
        let tint = [1.0f32, 0.25, 0.06];
        for (c, plane) in p.iter_mut().enumerate() {
            plane.par_iter_mut().enumerate().for_each(|(k, o)| {
                if glow > 0.0 {
                    *o += glow * 0.35 * (glow_planes[c][k] - 0.5 * *o).max(0.0);
                }
                *o += hal * 2.0 * tint[c] * wide[k];
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Value;

    fn values(set: &[(&str, Value)]) -> Values {
        let params = AnalogVideo.all_params();
        let mut v = Values::new(params.iter());
        v.set("input_transfer", Value::Choice(0));
        for (id, val) in set {
            assert!(v.set(id, *val), "{id}");
        }
        v
    }

    /// No randomness: everything that moves or adds noise switched off.
    fn quiet(extra: &[(&str, Value)]) -> Values {
        let mut base = vec![
            ("noise", Value::Double(0.0)),
            ("hue_drift", Value::Double(0.0)),
            ("jitter", Value::Double(0.0)),
            ("head_switching", Value::Double(0.0)),
            ("dropouts", Value::Double(0.0)),
            ("raster", Value::Choice(2)),
        ];
        base.extend_from_slice(extra);
        values(&base)
    }

    fn run(f: &mut Frame, v: &Values, frame: i64) {
        AnalogVideo.process(f, v, &RenderCx::at(frame));
    }

    fn mean(f: &Frame, x0: usize, x1: usize, y0: usize, y1: usize) -> [f32; 3] {
        let mut s = [0.0f32; 3];
        let mut n = 0.0;
        for y in y0..y1 {
            for x in x0..x1 {
                let p = f.px[y * f.w + x];
                for c in 0..3 {
                    s[c] += p[c];
                }
                n += 1.0;
            }
        }
        s.map(|c| c / n)
    }

    #[test]
    fn flat_grey_keeps_its_level_and_stays_neutral() {
        for fmt in 0..FORMATS.len() {
            let v = quiet(&[("format", Value::Choice(fmt))]);
            let mut f = Frame::filled(200, 60, [0.18, 0.18, 0.18, 1.0]);
            run(&mut f, &v, 0);
            let m = mean(&f, 40, 160, 10, 50);
            for c in 0..3 {
                assert!((m[c] - 0.18).abs() < 0.01, "format {fmt}: {m:?}");
            }
        }
    }

    #[test]
    fn colour_smears_wider_than_detail() {
        let width = |c: [f32; 4], ch: usize| {
            let v = quiet(&[
                ("composite", Value::Double(0.0)),
                ("peaking", Value::Double(0.0)),
            ]);
            let mut f = Frame::filled(754, 8, [0.0, 0.0, 0.0, 1.0]);
            for y in 0..8 {
                for x in 377..754 {
                    f.px[y * 754 + x] = c;
                }
            }
            run(&mut f, &v, 0);
            let row: Vec<f32> = (0..754).map(|x| f.px[4 * 754 + x][ch]).collect();
            let top = row[700];
            row.iter()
                .filter(|&&v| v > 0.1 * top && v < 0.9 * top)
                .count()
        };
        let luma = width([1.0, 1.0, 1.0, 1.0], 1);
        let chroma = width([1.0, 0.0, 0.0, 1.0], 0);
        assert!(
            chroma > luma * 2,
            "chroma edge {chroma} samples, luma edge {luma}"
        );
    }

    #[test]
    fn notch_decoder_rainbows_on_fine_detail_and_comb_does_not() {
        let colour = |decoder: usize| {
            let v = quiet(&[
                ("decoder", Value::Choice(decoder)),
                ("format", Value::Choice(0)),
                ("detail", Value::Double(3.0)),
            ]);
            let mut f = Frame::filled(754, 16, [0.0; 4]);
            for y in 0..16 {
                for x in 0..754 {
                    let c = if (x / 2) % 2 == 0 { 0.6 } else { 0.05 };
                    f.px[y * 754 + x] = [c, c, c, 1.0];
                }
            }
            run(&mut f, &v, 0);
            f.px[754 * 4..754 * 12]
                .iter()
                .map(|p| (p[0] - p[1]).abs() + (p[2] - p[1]).abs())
                .sum::<f32>()
        };
        let (notch, comb) = (colour(0), colour(1));
        assert!(notch > 4.0 * comb, "notch {notch} comb {comb}");
    }

    #[test]
    fn noise_is_new_each_frame_and_repeats_per_frame() {
        let v = values(&[]);
        let src = Frame::filled(320, 180, [0.3, 0.25, 0.2, 1.0]);
        let go = |i| {
            let mut f = src.clone();
            run(&mut f, &v, i);
            f
        };
        assert_eq!(go(9), go(9));
        assert_ne!(go(9), go(10));
    }

    #[test]
    fn head_switching_moves_only_the_bottom_lines() {
        let v = quiet(&[
            ("raster", Value::Choice(0)),
            ("head_switching", Value::Double(3.0)),
            ("composite", Value::Double(0.0)),
        ]);
        let off = quiet(&[
            ("raster", Value::Choice(0)),
            ("composite", Value::Double(0.0)),
        ]);
        let mut src = Frame::filled(640, 480, [0.0, 0.0, 0.0, 1.0]);
        for y in 0..480 {
            for x in 300..340 {
                src.px[y * 640 + x] = [1.0; 4];
            }
        }
        let (mut a, mut b) = (src.clone(), src.clone());
        run(&mut a, &v, 0);
        run(&mut b, &off, 0);
        let diff = |y: usize| {
            (0..640)
                .map(|x| (a.px[y * 640 + x][1] - b.px[y * 640 + x][1]).abs())
                .sum::<f32>()
        };
        assert!(diff(477) > 1.0, "bottom line not displaced");
        assert!(diff(240) < 1e-3, "middle line displaced");
    }

    #[test]
    fn circuit_bend_rings_after_edges() {
        // A single bright bar on black: the resonance leaves a ringing train to its right.
        let ring = |bend: f64| {
            let v = quiet(&[
                ("bend", Value::Double(bend)),
                ("bend_q", Value::Double(12.0)),
                ("bend_freq", Value::Double(1.0)),
                ("composite", Value::Double(0.0)),
            ]);
            let mut f = Frame::filled(754, 8, [0.0, 0.0, 0.0, 1.0]);
            for y in 0..8 {
                for x in 200..220 {
                    f.px[y * 754 + x] = [0.8, 0.8, 0.8, 1.0];
                }
            }
            run(&mut f, &v, 0);
            (240..400)
                .map(|x| f.px[4 * 754 + x][1])
                .fold(0.0f32, f32::max)
        };
        assert!(
            ring(1.0) > 0.02 && ring(0.0) < 0.005,
            "bent {} clean {}",
            ring(1.0),
            ring(0.0)
        );
    }

    #[test]
    fn crt_screen_draws_scanlines_and_keeps_rough_brightness() {
        let v = quiet(&[
            ("raster", Value::Choice(0)),
            ("screen", Value::Choice(1)),
            ("curvature", Value::Double(0.0)),
            ("vignette", Value::Double(0.0)),
            ("convergence", Value::Double(0.0)),
            ("mask", Value::Double(0.0)),
            ("glow", Value::Double(0.0)),
            ("scanlines", Value::Double(1.0)),
        ]);
        let mut f = Frame::filled(640, 1080, [0.18, 0.18, 0.18, 1.0]);
        run(&mut f, &v, 0);
        let col: Vec<f32> = (100..140).map(|y| f.px[y * 640 + 320][1]).collect();
        let (lo, hi) = col
            .iter()
            .fold((f32::MAX, 0.0f32), |(a, b), &c| (a.min(c), b.max(c)));
        assert!(hi > 2.0 * lo, "no visible scanlines: {lo}..{hi}");
        let m = mean(&f, 100, 540, 100, 980)[1];
        assert!((m - 0.18).abs() < 0.05, "mean {m}");
    }

    #[test]
    fn every_mask_keeps_rough_brightness() {
        for kind in 0..params::MASK_TYPES.len() {
            let v = quiet(&[
                ("screen", Value::Choice(1)),
                ("mask_type", Value::Choice(kind)),
                ("mask", Value::Double(1.0)),
                ("scanlines", Value::Double(0.0)),
                ("curvature", Value::Double(0.0)),
                ("vignette", Value::Double(0.0)),
                ("glow", Value::Double(0.0)),
                ("convergence", Value::Double(0.0)),
            ]);
            let mut f = Frame::filled(480, 270, [0.18, 0.18, 0.18, 1.0]);
            run(&mut f, &v, 0);
            let m = mean(&f, 60, 420, 40, 230);
            for c in 0..3 {
                assert!((m[c] - 0.18).abs() < 0.03, "mask {kind}: {m:?}");
            }
        }
    }

    #[test]
    fn transparent_outside_clears_alpha_beyond_the_curved_screen() {
        let v = quiet(&[
            ("screen", Value::Choice(1)),
            ("curvature", Value::Double(1.0)),
            ("outside", Value::Choice(1)),
        ]);
        let mut f = Frame::filled(320, 180, [0.5, 0.5, 0.5, 1.0]);
        run(&mut f, &v, 0);
        assert!(f.px[0][3] < 0.01, "corner alpha {}", f.px[0][3]);
        assert!(f.px[90 * 320 + 160][3] > 0.99);
    }

    #[test]
    fn mix_zero_returns_the_original() {
        let v = values(&[("mix", Value::Double(0.0)), ("screen", Value::Choice(1))]);
        let src = Frame::filled(64, 36, [0.3, 0.2, 0.1, 1.0]);
        let mut f = src.clone();
        run(&mut f, &v, 0);
        for (a, b) in f.px.iter().zip(&src.px) {
            for c in 0..4 {
                assert!((a[c] - b[c]).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn presets_line_up_with_the_look_menu_and_name_real_controls() {
        assert_eq!(params::LOOK_NAMES.len(), PRESETS.len() + 1);
        let ids: Vec<&str> = PARAMS.iter().map(|d| d.id).collect();
        for (k, p) in PRESETS.iter().enumerate() {
            assert_eq!(params::LOOK_NAMES[k + 1], p.name);
            for (id, val) in p.values {
                let d = PARAMS
                    .iter()
                    .find(|d| d.id == *id)
                    .unwrap_or_else(|| panic!("{}: unknown control {id}", p.name));
                assert!(ids.contains(id));
                assert_eq!(
                    d.clamp(*val),
                    Some(*val),
                    "{}: {id} out of range or wrong type",
                    p.name
                );
            }
        }
    }

    #[test]
    fn every_preset_renders_finite_pixels() {
        let src = Frame::filled(160, 90, [0.4, 0.3, 0.2, 1.0]);
        for p in PRESETS {
            let mut v = values(&[]);
            for (id, val) in AnalogVideo.preset_values(p) {
                v.set(id, val);
            }
            let mut f = src.clone();
            run(&mut f, &v, 7);
            assert!(f.px.iter().flatten().all(|c| c.is_finite()), "{}", p.name);
        }
    }

    #[test]
    fn hostile_input_neither_panics_nor_returns_nan() {
        for screen in 0..2 {
            let mut v = values(&[
                ("screen", Value::Choice(screen)),
                ("tracking", Value::Double(1.0)),
                ("bend", Value::Double(1.0)),
                ("bend_motion", Value::Double(1.0)),
                ("roll", Value::Double(1.0)),
                ("tear", Value::Double(1.0)),
                ("waves", Value::Double(1.0)),
                ("specks", Value::Double(1.0)),
            ]);
            v.set("detail", Value::Double(f64::NAN));
            v.set("dropouts", Value::Double(1e9));
            for (w, h) in [(0, 0), (1, 1), (2, 1), (1, 3), (7, 5)] {
                let mut f = Frame::filled(w, h, [f32::NAN, f32::INFINITY, -3.0, 1.0]);
                run(&mut f, &v, -5);
                assert!(f.px.iter().flatten().all(|c| c.is_finite()), "{w}x{h}");
            }
        }
    }
}
