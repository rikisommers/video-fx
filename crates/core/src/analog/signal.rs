//! The signal stages, on the scan-line raster: Y'IQ planes `n` samples × `lines` lines.

use std::f32::consts::{PI, TAU};

use rayon::prelude::*;

use super::params::Format;
use crate::blur::{gaussian, gaussian_rows, transpose};
use crate::noise::{frame_key, gauss, uniform};
use crate::param::Values;

/// Active line duration, µs (NTSC).
pub(super) const ACTIVE_US: f32 = 52.66;
/// Colour subcarrier, MHz (NTSC).
pub(super) const FSC_MHZ: f32 = 3.579_545;
/// SD raster: 4 × fsc sampling across the active line, and 480 active lines.
pub(super) const SD_SAMPLES: usize = 754;
pub(super) const SD_LINES: usize = 480;
/// Gaussian low-pass: σ (in samples) = this × sample rate / cutoff, for −3 dB at the cutoff.
pub(super) const GAUSS_3DB: f32 = 0.1325;

/// The signal of one frame.
pub(super) struct Sig {
    /// Samples per line, a whole multiple (`mult`) of 754.
    pub n: usize,
    pub mult: usize,
    pub lines: usize,
    /// Samples per µs (the sample rate in MHz).
    pub fs: f32,
    pub frame: i64,
    pub fps: f32,
    pub seed: u32,
    pub y: Vec<f32>,
    pub i: Vec<f32>,
    pub q: Vec<f32>,
}

impl Sig {
    pub fn key(&self, layer: u32) -> u32 {
        frame_key(self.seed, self.frame, layer)
    }

    /// Samples per SD sample, for controls authored on the SD raster.
    fn unit(&self) -> f32 {
        self.n as f32 / SD_SAMPLES as f32
    }

    /// Lines per SD line.
    fn vunit(&self) -> f32 {
        self.lines as f32 / SD_LINES as f32
    }

    /// Seconds on the timeline.
    fn seconds(&self) -> f32 {
        self.frame as f32 / self.fps.max(1.0)
    }
}

// ---------------------------------------------------------------------------------------------
// Plane helpers.

/// Resample rows from `sw` to `dw` samples: linear interpolation, low-passed first when shrinking.
pub(super) fn resize_rows(src: &[f32], sw: usize, dw: usize) -> Vec<f32> {
    if sw == dw {
        return src.to_vec();
    }
    let h = src.len() / sw.max(1);
    let mut pre;
    let src = if dw < sw {
        pre = src.to_vec();
        gaussian_rows(&mut pre, sw, 0.45 * sw as f32 / dw as f32);
        &pre[..]
    } else {
        src
    };
    let mut out = vec![0.0; dw * h];
    let ratio = sw as f32 / dw as f32;
    out.par_chunks_mut(dw).enumerate().for_each(|(y, row)| {
        let s = &src[y * sw..(y + 1) * sw];
        for (x, o) in row.iter_mut().enumerate() {
            let fx = ((x as f32 + 0.5) * ratio - 0.5).clamp(0.0, (sw - 1) as f32);
            let i = fx as usize;
            let t = fx - i as f32;
            let j = (i + 1).min(sw - 1);
            *o = s[i] + (s[j] - s[i]) * t;
        }
    });
    out
}

/// Resample a `w` × `h` plane to `dw` × `dh`. With `nearest_rows`, each output row repeats its
/// nearest source row, as a CRT draws discrete lines.
pub(super) fn resize(
    v: &[f32],
    w: usize,
    h: usize,
    dw: usize,
    dh: usize,
    nearest_rows: bool,
) -> Vec<f32> {
    let horiz = resize_rows(v, w, dw);
    if nearest_rows && dh >= h {
        let mut out = vec![0.0; dw * dh];
        out.par_chunks_mut(dw).enumerate().for_each(|(y, row)| {
            let sy = (((y as f32 + 0.5) * h as f32 / dh as f32) as usize).min(h - 1);
            row.copy_from_slice(&horiz[sy * dw..(sy + 1) * dw]);
        });
        out
    } else {
        let t = transpose(&horiz, dw, h);
        transpose(&resize_rows(&t, h, dh), dh, dw)
    }
}

/// Shift every row right by `dx[y]` samples (linear interpolation); uncovered samples get `fill`.
fn shift_rows(v: &mut [f32], w: usize, dx: &[f32], fill: f32) {
    v.par_chunks_mut(w).zip(dx.par_iter()).for_each_init(
        Vec::new,
        |src: &mut Vec<f32>, (row, &d)| {
            if d == 0.0 || !d.is_finite() {
                return;
            }
            src.clear();
            src.extend_from_slice(row);
            for (x, o) in row.iter_mut().enumerate() {
                let fx = x as f32 - d;
                *o = if fx < 0.0 || fx > (w - 1) as f32 {
                    fill
                } else {
                    let i = fx as usize;
                    let j = (i + 1).min(w - 1);
                    let t = fx - i as f32;
                    src[i] + (src[j] - src[i]) * t
                };
            }
        },
    );
}

/// Moving average of exactly `len` samples along every row (odd or even), edges repeated.
fn average_rows(v: &mut [f32], w: usize, len: usize) {
    if len <= 1 || w == 0 {
        return;
    }
    let before = (len / 2) as isize;
    let last = w as isize - 1;
    v.par_chunks_mut(w)
        .for_each_init(Vec::new, |src: &mut Vec<f32>, row| {
            src.clear();
            src.extend_from_slice(row);
            let at = |i: isize| src[i.clamp(0, last) as usize] as f64;
            let mut acc: f64 = (0..len as isize).map(|k| at(k - before)).sum();
            for (x, o) in row.iter_mut().enumerate() {
                *o = (acc / len as f64) as f32;
                let xi = x as isize;
                acc += at(xi - before + len as isize) - at(xi - before);
            }
        });
}

/// White noise filtered along rows by `sigma` samples, scaled back to unit deviation.
fn streak_noise(w: usize, h: usize, key: u32, sigma: f32) -> Vec<f32> {
    let mut n: Vec<f32> = (0..w * h)
        .into_par_iter()
        .map(|i| gauss(key, (i % w) as u32, (i / w) as u32))
        .collect();
    if sigma >= 0.3 {
        gaussian_rows(&mut n, w, sigma);
        // A 1-D Gaussian of σ leaves white noise with variance 1 / (2σ√π).
        let k = (2.0 * sigma * PI.sqrt()).sqrt();
        n.par_iter_mut().for_each(|v| *v *= k);
    }
    n
}

/// Smooth random values along `n` lines: knots every `step` lines, cosine-interpolated.
fn smooth_lines(n: usize, step: usize, key: u32) -> Vec<f32> {
    let step = step.max(1);
    (0..n)
        .map(|y| {
            let k = y / step;
            let t = (y % step) as f32 / step as f32;
            let t = 0.5 - 0.5 * (t * PI).cos();
            let a = gauss(key, k as u32, 0);
            let b = gauss(key, k as u32 + 1, 0);
            a + (b - a) * t
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Tape: bandwidth, peaking, colour-under, hue drift, noise, grain, specks.

pub(super) fn tape(s: &mut Sig, v: &Values, fmt: &Format) {
    let (n, lines, fs) = (s.n, s.lines, s.fs);

    // Gain into the signal.
    let gain = v.f("signal_gain");
    if gain != 1.0 {
        s.y.par_iter_mut().for_each(|y| *y *= gain);
        s.i.par_iter_mut().for_each(|c| *c *= gain);
        s.q.par_iter_mut().for_each(|c| *c *= gain);
    }

    let luma_sigma = GAUSS_3DB * fs / (fmt.luma_mhz * v.f("detail")).max(0.05);
    let chroma_sigma = GAUSS_3DB * fs / (fmt.chroma_mhz * v.f("color_bandwidth")).max(0.02);
    let peak = fmt.peaking * v.f("peaking");
    if peak > 0.0 {
        let mut low = s.y.clone();
        gaussian_rows(&mut low, n, luma_sigma * 2.5 + 0.5);
        gaussian_rows(&mut s.y, n, luma_sigma);
        s.y.par_iter_mut()
            .zip(low.par_iter())
            .for_each(|(y, l)| *y += peak * (*y - l));
    } else {
        gaussian_rows(&mut s.y, n, luma_sigma);
    }
    gaussian_rows(&mut s.i, n, chroma_sigma);
    gaussian_rows(&mut s.q, n, chroma_sigma);
    let delay = fmt.chroma_delay_us * fs + v.f("color_shift") * s.unit();
    if delay != 0.0 {
        let d = vec![delay; lines];
        shift_rows(&mut s.i, n, &d, 0.0);
        shift_rows(&mut s.q, n, &d, 0.0);
    }

    // Streaky luma noise, at about the luma bandwidth.
    let noise = fmt.noise * v.f("noise");
    if noise > 0.0 {
        let nz = streak_noise(n, lines, s.key(1), luma_sigma * 0.7);
        s.y.par_iter_mut()
            .zip(nz.par_iter())
            .for_each(|(y, z)| *y += noise * z);
    }

    // Hue drift: a phase error per line (slow wander plus line to line) and chroma noise.
    let drift = fmt.hue_drift * v.f("hue_drift");
    if drift > 0.0 {
        let slow = smooth_lines(lines, 12, s.key(2));
        let phase: Vec<f32> = (0..lines)
            .map(|l| drift * (1.5 * slow[l] + gauss(s.key(3), l as u32, 1)))
            .collect();
        let ni = streak_noise(n, lines, s.key(4), chroma_sigma * 0.5);
        let nq = streak_noise(n, lines, s.key(5), chroma_sigma * 0.5);
        s.i.par_chunks_mut(n)
            .zip(s.q.par_chunks_mut(n))
            .zip(phase.par_iter())
            .enumerate()
            .for_each(|(l, ((ir, qr), &ph))| {
                let (sn, cs) = ph.sin_cos();
                for x in 0..n {
                    let (a, b) = (ir[x], qr[x]);
                    ir[x] = a * cs - b * sn + drift * 0.5 * ni[l * n + x];
                    qr[x] = a * sn + b * cs + drift * 0.5 * nq[l * n + x];
                }
            });
    }

    // Grain: fine luma grain and broad colour blotches.
    let grain = v.f("grain");
    if grain > 0.0 {
        let k = s.key(12);
        s.y.par_iter_mut()
            .enumerate()
            .for_each(|(j, y)| *y += grain * 0.05 * gauss(k, (j % n) as u32, (j / n) as u32));
        let sigma = 3.0 * s.unit().max(1.0);
        let (seed, frame) = (s.seed, s.frame);
        for (plane, layer) in [(&mut s.i, 13), (&mut s.q, 14)] {
            let key = frame_key(seed, frame, layer);
            let mut b: Vec<f32> = (0..n * lines)
                .into_par_iter()
                .map(|j| gauss(key, (j % n) as u32, (j / n) as u32))
                .collect();
            gaussian(&mut b, n, lines, sigma);
            let k = (4.0 * PI * sigma * sigma).sqrt();
            plane
                .par_iter_mut()
                .zip(b.par_iter())
                .for_each(|(c, z)| *c += grain * 0.1 * k * z);
        }
    }

    // RF specks: the tails of clumped noise become bright and dark specks.
    let specks = v.f("specks");
    if specks > 0.0 {
        let size = v.f("speck_size");
        let mut z: Vec<f32> = (0..n * lines)
            .into_par_iter()
            .map(|j| gauss(s.key(15), (j % n) as u32, (j / n) as u32))
            .collect();
        let sigma = (0.4 + size * 3.0) * s.unit();
        if sigma >= 0.3 {
            gaussian_rows(&mut z, n, sigma);
            let k = (2.0 * sigma * PI.sqrt()).sqrt();
            z.par_iter_mut().for_each(|v| *v *= k);
        }
        let t = 3.3 - 1.5 * specks;
        let ck = s.key(16);
        s.y.par_iter_mut()
            .zip(s.i.par_iter_mut())
            .zip(s.q.par_iter_mut())
            .zip(z.par_iter())
            .enumerate()
            .for_each(|(j, (((y, i), q), &zv))| {
                let a = zv.abs() - t;
                if a > 0.0 {
                    let m = (a * 1.2).min(1.0) * zv.signum();
                    *y += m * (0.4 + 0.6 * specks);
                    *i += 0.15 * m * gauss(ck, j as u32, 0);
                    *q += 0.15 * m * gauss(ck, j as u32, 1);
                }
            });
    }

    // Top-line disturbance: colour and brightness ripple along the first lines.
    let top = v.f("top_line");
    if top > 0.0 {
        let rows = ((lines as f32 * 0.035).round() as usize).clamp(1, lines);
        let t = s.frame as f32;
        let k = s.key(17);
        let unit = s.unit();
        for l in 0..rows {
            let w = (1.0 - l as f32 / rows as f32).powi(2) * top;
            for x in 0..n {
                let ph = x as f32 / unit * 0.07 + t * 1.3 + l as f32 * 0.6;
                let j = l * n + x;
                s.i[j] += w * 0.4 * ph.cos() + 0.1 * w * gauss(k, x as u32, l as u32);
                s.q[j] += w * 0.4 * (ph * 1.13).sin();
                s.y[j] += w * 0.15 * (1.0 + 0.5 * gauss(k, x as u32, l as u32 + 99));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Damage: timing, dropouts, hum, flashes, echo, roll.

pub(super) fn damage(s: &mut Sig, v: &Values, fmt: &Format) {
    let (n, lines, fs) = (s.n, s.lines, s.fs);

    // The mistracking band: where it is, and how strongly each line is inside it.
    let tracking = v.f("tracking");
    let band: Vec<f32> = if tracking > 0.0 {
        let span = lines as f32 * 1.3;
        let centre = ((s.frame as f32 * 2.3 + (s.seed % 997) as f32 * 37.0) * s.vunit() % span)
            - lines as f32 * 0.15;
        let half = lines as f32 * (0.02 + 0.05 * tracking);
        (0..lines)
            .map(|l| (-((l as f32 - centre) / half).powi(2)).exp() * tracking)
            .collect()
    } else {
        vec![0.0; lines]
    };
    if tracking > 0.0 {
        let nz = streak_noise(n, lines, s.key(18), 1.0);
        s.y.par_chunks_mut(n)
            .zip(nz.par_chunks(n))
            .zip(band.par_iter())
            .for_each(|((row, z), b)| {
                if *b > 0.001 {
                    row.iter_mut().zip(z).for_each(|(y, z)| *y += 0.25 * b * z);
                }
            });
    }

    // Line timing.
    let jitter = fmt.jitter_us * v.f("jitter") * fs;
    let head = fmt.head_switch_us * v.f("head_switching") * fs;
    let head_lines = (s.vunit() * 7.0).round().max(1.0) as usize;
    let slow = smooth_lines(lines, (lines / 10).max(1), s.key(6));
    let mut dx: Vec<f32> = (0..lines)
        .map(|l| {
            let mut d = jitter * (2.0 * slow[l] + gauss(s.key(7), l as u32, 2));
            let from_bottom = lines - 1 - l;
            if head > 0.0 && from_bottom < head_lines {
                let t = 1.0 - from_bottom as f32 / head_lines as f32;
                d += head * (t * t + 0.25 * gauss(s.key(8), l as u32, 3));
            }
            if band[l] > 0.001 {
                d += band[l]
                    * fs
                    * (1.5 * gauss(s.key(9), l as u32, 4)
                        + 2.0 * (l as f32 * 0.35 / s.vunit()).sin());
            }
            d
        })
        .collect();
    // Tears: a line loses sync and the lines below recover over a few dozen lines, smeared.
    let tear = v.f("tear");
    let mut smear = vec![0.0f32; lines];
    if tear > 0.0 {
        for t in 0..4u32 {
            if uniform(s.key(19), t, 0) >= tear * 0.7 {
                continue;
            }
            let l0 = (uniform(s.key(19), t, 1) * lines as f32) as usize;
            let len = lines as f32 * (0.03 + 0.2 * uniform(s.key(19), t, 2));
            let sign = if uniform(s.key(19), t, 3) < 0.5 {
                -1.0
            } else {
                1.0
            };
            let amp = sign * (0.5 + uniform(s.key(19), t, 4)) * tear * 8.0 * fs;
            for l in l0..lines.min(l0 + (len * 3.0) as usize) {
                let e = (-((l - l0) as f32) / len).exp();
                dx[l] += amp * e * (1.0 + 0.3 * gauss(s.key(20), l as u32, t));
                smear[l] = smear[l].max(e * tear);
            }
        }
    }
    if dx.iter().any(|d| *d != 0.0) {
        shift_rows(&mut s.y, n, &dx, 0.0);
        shift_rows(&mut s.i, n, &dx, 0.0);
        shift_rows(&mut s.q, n, &dx, 0.0);
    }
    if smear.iter().any(|m| *m > 0.01) {
        for plane in [&mut s.y, &mut s.i, &mut s.q] {
            plane
                .par_chunks_mut(n)
                .zip(smear.par_iter())
                .for_each(|(row, &m)| {
                    if m > 0.01 {
                        gaussian_rows(row, n, m * 1.5 * fs);
                    }
                });
        }
    }

    // Dropouts.
    let rate = fmt.dropouts * v.f("dropouts") * 0.004;
    let style = v.choice("dropout_style");
    if rate > 0.0 || tracking > 0.0 {
        let unit = s.unit();
        for (l, &b) in band.iter().enumerate() {
            let p = rate + 0.25 * b;
            if uniform(s.key(10), l as u32, 0) >= p {
                continue;
            }
            let len = ((4.0 + 70.0 * uniform(s.key(10), l as u32, 1).powi(2)) * unit) as usize;
            let start = (uniform(s.key(10), l as u32, 2) * n as f32) as usize;
            let end = (start + len.max(1)).min(n);
            for x in start..end {
                let k = l * n + x;
                let edge = ((x - start) as f32 / len.max(1) as f32 * PI).sin();
                match style {
                    // Black: the signal is gone.
                    1 => {
                        s.y[k] *= 1.0 - edge;
                        s.i[k] *= 1.0 - edge;
                        s.q[k] *= 1.0 - edge;
                    }
                    // Line hold: the dropout compensator repeats the line above.
                    2 if l > 0 => {
                        s.y[k] = s.y[k - n];
                        s.i[k] = s.i[k - n];
                        s.q[k] = s.q[k - n];
                    }
                    // Colour loss: only chroma drops.
                    3 => {
                        s.i[k] *= 1.0 - edge;
                        s.q[k] *= 1.0 - edge;
                    }
                    // Torn: the rest of the line jumps sideways.
                    4 => {
                        let off = (len as f32 * 0.6) as usize;
                        let src = x.saturating_sub(off).max(start);
                        s.y[k] = s.y[l * n + src];
                        s.i[k] = s.i[l * n + src] * 0.5;
                        s.q[k] = s.q[l * n + src] * 0.5;
                    }
                    // White streak.
                    _ => {
                        s.y[k] +=
                            (0.85 + 0.15 * gauss(s.key(11), x as u32, l as u32) - s.y[k]) * edge;
                        s.i[k] *= 1.0 - edge;
                        s.q[k] *= 1.0 - edge;
                    }
                }
            }
        }
    }

    // Echo: a delayed, softened copy of the line, from a reflection on the cable.
    let echo = v.f("echo");
    if echo != 0.0 {
        let d = vec![1.8 * fs; lines];
        for (plane, soft) in [(&mut s.y, 1.0), (&mut s.i, 2.0), (&mut s.q, 2.0)] {
            let mut e = plane.clone();
            shift_rows(&mut e, n, &d, 0.0);
            gaussian_rows(&mut e, n, soft * 0.3 * fs);
            plane
                .par_iter_mut()
                .zip(e.par_iter())
                .for_each(|(p, e)| *p += echo * 0.5 * e);
        }
    }

    // Hum bar: a broad dark band drifting up the picture.
    let hum = v.f("hum");
    if hum > 0.0 {
        let pos =
            lines as f32 * (1.0 - (s.seconds() * 0.35 + (s.seed % 101) as f32 * 0.01).fract());
        s.y.par_chunks_mut(n)
            .zip(s.i.par_chunks_mut(n).zip(s.q.par_chunks_mut(n)))
            .enumerate()
            .for_each(|(l, (y, (i, q)))| {
                let ph = TAU * (l as f32 - pos) / lines as f32;
                let bump = (0.5 + 0.5 * ph.cos()).powi(3);
                let g = 1.0 - hum * 0.55 * bump;
                y.iter_mut().for_each(|v| *v = *v * g + hum * 0.02 * bump);
                i.iter_mut().for_each(|v| *v *= g);
                q.iter_mut().for_each(|v| *v *= g);
            });
    }

    // Exposure flashes: now and then a frame comes up bright.
    let flash = v.f("flash");
    if flash > 0.0 && uniform(s.key(21), 0, 0) < flash * 0.3 {
        let g = 1.0 + (0.4 + uniform(s.key(21), 0, 1)) * flash * 1.3;
        s.y.par_iter_mut()
            .for_each(|y| *y = *y * g + 0.08 * (g - 1.0));
    }

    // Vertical roll: lines are read from further down; past the last line is the blanking bar.
    let roll = v.f("roll");
    if roll > 0.0 {
        let bar = (lines as f32 * 0.07).max(1.0);
        let period = lines as f32 + bar;
        let t = s.seconds();
        let bounce = roll * 0.03 * lines as f32 * (t * 7.0).sin() * (t * 2.3).cos();
        let rolling = if roll > 0.15 {
            (roll - 0.15) * 1.6 * lines as f32 * t
        } else {
            0.0
        };
        let off = (bounce + rolling).rem_euclid(period);
        if off.abs() > 0.5 {
            for plane in [&mut s.y, &mut s.i, &mut s.q] {
                let src = plane.clone();
                plane.par_chunks_mut(n).enumerate().for_each(|(l, row)| {
                    let sl = (l as f32 + off).rem_euclid(period) as usize;
                    if sl < lines {
                        row.copy_from_slice(&src[sl * n..(sl + 1) * n]);
                    } else {
                        row.fill(0.0);
                    }
                });
            }
            // Sync pulses show as a darker band inside the bar.
            let _ = bar;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Composite: modulate, optionally bend, decode.

/// Carrier `(sin, cos)` for every sample of a line, for each of the two line phases.
fn carrier(n: usize, fs: f32) -> Vec<(f32, f32)> {
    let w0 = TAU * FSC_MHZ / fs;
    (0..2)
        .flat_map(|p| (0..n).map(move |k| (w0 * k as f32 + PI * p as f32).sin_cos()))
        .collect()
}

fn line_phase(l: usize, frame: i64) -> usize {
    (l as i64 + frame).rem_euclid(2) as usize
}

fn encode(s: &Sig, car: &[(f32, f32)]) -> Vec<f32> {
    let n = s.n;
    let mut out = vec![0.0f32; n * s.lines];
    out.par_chunks_mut(n).enumerate().for_each(|(l, row)| {
        let c = &car[line_phase(l, s.frame) * n..][..n];
        for (x, o) in row.iter_mut().enumerate() {
            let k = l * n + x;
            *o = s.y[k] + s.i[k] * c[x].1 + s.q[k] * c[x].0;
        }
    });
    out
}

fn decode(sig: &[f32], s: &Sig, car: &[(f32, f32)], comb: bool) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (n, len) = (s.n, s.n * s.lines);
    let (luma_in, chroma_in): (Vec<f32>, Vec<f32>) = if comb {
        (0..len)
            .into_par_iter()
            .map(|k| {
                let prev = if k >= n { sig[k - n] } else { sig[k] };
                ((sig[k] + prev) * 0.5, (sig[k] - prev) * 0.5)
            })
            .unzip()
    } else {
        (Vec::new(), sig.to_vec())
    };
    let mut di = vec![0.0f32; len];
    let mut dq = vec![0.0f32; len];
    di.par_chunks_mut(n)
        .zip(dq.par_chunks_mut(n))
        .enumerate()
        .for_each(|(l, (ir, qr))| {
            let c = &car[line_phase(l, s.frame) * n..][..n];
            for x in 0..n {
                let v = chroma_in[l * n + x] * 2.0;
                ir[x] = v * c[x].1;
                qr[x] = v * c[x].0;
            }
        });
    // A one-period average nulls the carrier and its harmonics (the demodulated signal sits at
    // 2 × fsc), then a gentle roll-off near 1.3 MHz.
    for d in [&mut di, &mut dq] {
        average_rows(d, n, 4 * s.mult);
        gaussian_rows(d, n, GAUSS_3DB * s.fs / 2.0);
    }
    let dy = if comb {
        luma_in
    } else {
        (0..len)
            .into_par_iter()
            .map(|k| {
                let (sn, cs) = car[line_phase(k / n, s.frame) * n + k % n];
                sig[k] - (di[k] * cs + dq[k] * sn)
            })
            .collect()
    };
    (dy, di, dq)
}

/// The circuit-bend stage on one line of composite signal: a resonant band-pass (the RBJ
/// audio-EQ-cookbook biquad, applied along the line), driven into a soft clip, with feedback.
#[derive(Clone, Copy)]
struct Bend {
    amount: f32,
    motion: f32,
    freq: f32,
    q: f32,
    drive: f32,
    lo: f32,
    hi: f32,
    feedback: f32,
    delay: usize,
}

fn bend_line(row: &mut [f32], fs: f32, b: &Bend, out: &mut Vec<f32>) {
    out.clear();
    out.resize(row.len(), 0.0);
    let (mut x1, mut x2, mut y1, mut y2) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mid = 0.5 * (b.lo + b.hi);
    let half = (0.5 * (b.hi - b.lo)).abs().max(0.02);
    let coef = |f: f32| {
        let w0 = TAU * f.clamp(0.005, 0.45 * fs) / fs;
        let (sn, cs) = w0.sin_cos();
        let alpha = sn / (2.0 * b.q);
        let a0 = 1.0 + alpha;
        (alpha / a0, -2.0 * cs / a0, (1.0 - alpha) / a0)
    };
    let fixed = coef(b.freq);
    for k in 0..row.len() {
        let s_in = row[k];
        let fb = if k >= b.delay.max(1) {
            out[k - b.delay.max(1)]
        } else {
            0.0
        };
        let x = s_in + b.feedback * fb;
        let (b0, a1, a2) = if b.motion != 0.0 {
            coef(b.freq * 2f32.powf(b.motion * 3.0 * (x - 0.4)))
        } else {
            fixed
        };
        let bp = (b0 * x - b0 * x2 - a1 * y1 - a2 * y2).clamp(-50.0, 50.0);
        x2 = x1;
        x1 = x;
        y2 = y1;
        y1 = bp;
        let driven = x + b.drive * bp;
        let clipped = mid + half * ((driven - mid) / half).tanh();
        out[k] = s_in + b.amount * (clipped - s_in);
    }
    row.copy_from_slice(out);
}

pub(super) fn composite(s: &mut Sig, v: &Values) {
    let comp = v.f("composite");
    let bend = v.f("bend");
    if comp <= 0.0 && bend <= 0.0 {
        return;
    }
    let car = carrier(s.n, s.fs);
    let comb = v.choice("decoder") == 1;
    let sig = encode(s, &car);
    let (cy, ci, cq) = decode(&sig, s, &car, comb);
    // The clean decode, blended by Composite Artifacts.
    let mix = |a: &mut Vec<f32>, b: &[f32]| {
        a.par_iter_mut()
            .zip(b.par_iter())
            .for_each(|(a, b)| *a += (b - *a) * comp)
    };
    if bend <= 0.0 {
        mix(&mut s.y, &cy);
        mix(&mut s.i, &ci);
        mix(&mut s.q, &cq);
        return;
    }
    let b = Bend {
        amount: bend,
        motion: v.f("bend_motion"),
        freq: v.f("bend_freq"),
        q: v.f("bend_q").max(0.1),
        drive: 10f32.powf(v.f("bend_boost") / 20.0),
        lo: v.f("bend_low") / 100.0,
        hi: v.f("bend_high") / 100.0,
        feedback: v.f("bend_feedback"),
        delay: (v.f("bend_delay") * s.fs).round() as usize,
    };
    let mut bent = sig;
    let fs = s.fs;
    bent.par_chunks_mut(s.n)
        .for_each_init(Vec::new, |buf, row| bend_line(row, fs, &b, buf));
    let (by, bi, bq) = decode(&bent, s, &car, comb);
    // Composite Artifacts still sets how much of the clean decode shows; the bend adds its
    // difference on top.
    mix(&mut s.y, &cy);
    mix(&mut s.i, &ci);
    mix(&mut s.q, &cq);
    for (dst, (b, c)) in [
        (&mut s.y, (&by, &cy)),
        (&mut s.i, (&bi, &ci)),
        (&mut s.q, (&bq, &cq)),
    ] {
        dst.par_iter_mut()
            .zip(b.par_iter().zip(c.par_iter()))
            .for_each(|(d, (b, c))| *d += b - c);
    }
}

// ---------------------------------------------------------------------------------------------
// Back to R'G'B', then post-decode controls on the raster.

pub(super) fn to_rgb(s: &Sig, v: &Values) -> [Vec<f32>; 3] {
    let len = s.n * s.lines;
    let (hs, hc) = v.f("hue").to_radians().sin_cos();
    let sat = v.f("saturation");
    let mut rgb = [vec![0.0f32; len], vec![0.0f32; len], vec![0.0f32; len]];
    let [r, g, b] = &mut rgb;
    r.par_iter_mut()
        .zip(g.par_iter_mut())
        .zip(b.par_iter_mut())
        .enumerate()
        .for_each(|(k, ((r, g), b))| {
            let (yy, ii, qq) = (s.y[k], s.i[k], s.q[k]);
            let i2 = sat * (ii * hc - qq * hs);
            let q2 = sat * (ii * hs + qq * hc);
            *r = yy + 0.9563 * i2 + 0.6210 * q2;
            *g = yy - 0.2721 * i2 - 0.6474 * q2;
            *b = yy - 1.1070 * i2 + 1.7046 * q2;
        });
    rgb
}

/// The set's sharpness control: horizontal unsharp masking.
pub(super) fn post_sharpen(rgb: &mut [Vec<f32>; 3], s: &Sig, amount: f32) {
    if amount <= 0.0 {
        return;
    }
    for p in rgb.iter_mut() {
        let mut low = p.clone();
        gaussian_rows(&mut low, s.n, 1.6 * s.unit());
        p.par_iter_mut()
            .zip(low.par_iter())
            .for_each(|(v, l)| *v += amount * 2.0 * (*v - l));
    }
}

/// Moving bands over the picture.
pub(super) fn waves(rgb: &mut [Vec<f32>; 3], s: &Sig, v: &Values) {
    let amount = v.f("waves");
    if amount <= 0.0 {
        return;
    }
    let (n, lines) = (s.n, s.lines);
    let count = v.f("wave_count");
    let react = v.f("wave_react");
    let vertical = v.choice("wave_orient") == 1;
    let colour = v.choice("wave_color") == 1;
    let blend = v.choice("wave_blend");
    let t = s.seconds() * v.f("wave_speed");
    let mut lum: Vec<f32> = (0..n * lines)
        .into_par_iter()
        .map(|k| 0.299 * rgb[0][k] + 0.587 * rgb[1][k] + 0.114 * rgb[2][k])
        .collect();
    gaussian(&mut lum, n, lines, v.f("wave_smooth") * 2.0 * s.unit());
    for (c, p) in rgb.iter_mut().enumerate() {
        let off = if colour { c as f32 * TAU / 3.0 } else { 0.0 };
        p.par_iter_mut().enumerate().for_each(|(k, val)| {
            let u = if vertical {
                (k % n) as f32 / n as f32
            } else {
                (k / n) as f32 / lines as f32
            };
            let w = 0.5 + 0.5 * (TAU * (count * u - t) + off + react * 40.0 * lum[k]).sin();
            *val = match blend {
                0 => *val + (w - *val) * amount,
                2 => *val + (1.0 - (1.0 - *val) * (1.0 - w) - *val) * amount,
                3 => *val + (w - 0.5) * 0.6 * amount,
                _ => *val * (1.0 + (w - 1.0) * amount),
            };
        });
    }
}
