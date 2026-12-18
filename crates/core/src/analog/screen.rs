//! The CRT, at the frame's size in linear light: emission on the flat screen (beam, scanlines,
//! phosphor mask, bloom, flicker, the camera's scan bands), then the view of it (faceplate,
//! lens, convergence), then the glass (glow, coloured bloom, moiré and rainbow, vignette).

use std::f32::consts::{PI, TAU};

use rayon::prelude::*;

use crate::blur::gaussian;
use crate::noise::{frame_key, gauss};
use crate::param::Values;
use crate::{RenderCx, luma, px_scale};

fn smooth(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Brightness of each colour's phosphor at screen pixel `(x, y)`, for mask `kind` with triad
/// pitch `p` pixels. `shift[c]` moves that colour's phosphors sideways, in pitches.
fn mask_at(kind: usize, x: f32, y: f32, p: f32, shift: [f32; 3]) -> [f32; 3] {
    let stripe = |phase: f32, c: usize| {
        // Distance from this colour's stripe centre, in pitches, wrapped.
        let d = (phase - (c as f32 + 0.5) / 3.0 + 0.5).rem_euclid(1.0) - 0.5;
        (d.abs() * 3.0 * PI).cos().max(0.0).powi(2)
    };
    std::array::from_fn(|c| {
        let xs = x / p - shift[c];
        match kind {
            // Slot mask (and a finer one): stripes broken into slots, staggered by column.
            1 | 3 => {
                let col = xs.floor();
                let stagger = if (col as i64).rem_euclid(2) == 1 {
                    0.5
                } else {
                    0.0
                };
                let slot_h = if kind == 3 { 1.0 } else { 1.6 };
                let v = (y / (p * slot_h) + stagger).fract();
                stripe(xs.fract(), c) * smooth(0.0, 0.08, v) * (1.0 - smooth(0.78, 0.86, v))
            }
            // Shadow mask: round dots on a triangular lattice.
            2 => {
                let row_h = p * 0.577;
                let row = (y / row_h).floor();
                let stagger = if (row as i64).rem_euclid(2) == 1 {
                    0.5
                } else {
                    0.0
                };
                let fx = (xs + stagger - (c as f32 + 0.5) / 3.0).rem_euclid(1.0) - 0.5;
                let fy = (y / row_h).fract() - 0.5;
                let r2 = (fx * 3.0).powi(2) + (fy * 1.6).powi(2);
                (1.0 - r2).max(0.0)
            }
            // Square grid: three sub-pixels per square cell, with dark gaps around each cell.
            4 => {
                let fx = xs.fract();
                let sub = (fx * 3.0) as usize;
                let gx = (fx * 3.0).fract();
                let gy = (y / p).fract();
                if sub == c {
                    smooth(0.0, 0.1, gx)
                        * (1.0 - smooth(0.85, 0.95, gx))
                        * (1.0 - smooth(0.82, 0.92, gy))
                } else {
                    0.0
                }
            }
            // Aperture grille: continuous vertical stripes.
            _ => stripe(xs.fract(), c),
        }
    })
}

/// Average of `mask_at` over a patch of pixel centres (as the picture samples it), per colour,
/// so the mask can keep mean brightness.
fn mask_mean(kind: usize, p: f32, shift: [f32; 3]) -> [f32; 3] {
    let mut s = [0.0f32; 3];
    let steps = ((p * 8.0).ceil() as usize).clamp(48, 160);
    for j in 0..steps {
        for i in 0..steps {
            let m = mask_at(kind, i as f32 + 0.5, j as f32 + 0.5, p, shift);
            for c in 0..3 {
                s[c] += m[c];
            }
        }
    }
    s.map(|v| (v / (steps * steps) as f32).max(1e-3))
}

pub(super) fn screen(
    p: &mut [Vec<f32>; 3],
    alpha: &mut [f32],
    w: usize,
    h: usize,
    lines: usize,
    v: &Values,
    cx: &RenderCx,
) {
    let seed = v.int("seed") as u32;
    let scale = px_scale(h);
    let pitch = h as f32 / lines as f32;
    let t = cx.frame_index as f32 / (cx.fps as f32).max(1.0);

    // Beam softness: the spot is wider than the line spacing.
    let soft = v.f("beam_softness");
    if soft > 0.0 {
        for c in p.iter_mut() {
            gaussian(c, w, h, soft * pitch * 0.6);
        }
    }

    // Scanlines and the phosphor mask.
    let scan = v.f("scanlines");
    let mask = v.f("mask");
    let kind = v.choice("mask_type");
    // Three colours need at least three pixels per triad.
    let mp = ((3.0 + 9.0 * v.f("mask_scale")) * scale * if kind == 3 { 0.7 } else { 1.0 }).max(3.0);
    let pc = v.f("phosphor_convergence") * 0.25;
    let shift = [pc, 0.0, -pc];
    let mean = mask_mean(kind, mp, shift);
    let flicker = v.f("flicker");
    let fk = frame_key(seed, cx.frame_index, 40);
    let frame_gain = 1.0 + flicker * 0.08 * gauss(fk, 0, 0);
    {
        let [r, g, b] = p;
        r.par_chunks_mut(w)
            .zip(g.par_chunks_mut(w))
            .zip(b.par_chunks_mut(w))
            .enumerate()
            .for_each(|(yy, ((r, g), b))| {
                let f = ((yy as f32 + 0.5) / pitch).fract() - 0.5;
                let ripple = frame_gain
                    * (1.0 + flicker * 0.03 * (TAU * 2.0 * yy as f32 / h as f32 + t * 40.0).sin());
                for x in 0..w {
                    let lum = luma(r[x], g[x], b[x]).clamp(0.0, 1.0);
                    // A brighter beam is a wider spot.
                    let sigma = 0.17 + 0.2 * lum.sqrt() + 0.15 * soft;
                    let beam = (-(f * f) / (2.0 * sigma * sigma)).exp() / (sigma * 2.5066).min(1.0);
                    let s = (1.0 + (beam - 1.0) * scan) * ripple;
                    let m = if mask > 0.0 {
                        mask_at(kind, x as f32 + 0.5, yy as f32 + 0.5, mp, shift)
                    } else {
                        [0.0; 3]
                    };
                    let k = |c: usize| s * (1.0 + (m[c] / mean[c] - 1.0) * mask);
                    r[x] *= k(0);
                    g[x] *= k(1);
                    b[x] *= k(2);
                }
            });
    }

    // Phosphor bloom: small-scale spread of bright phosphors.
    let bloom = v.f("phosphor_bloom");
    if bloom > 0.0 {
        for c in p.iter_mut() {
            let mut b = c.clone();
            gaussian(&mut b, w, h, 1.2 * scale + 0.4 * pitch);
            c.par_iter_mut()
                .zip(b.par_iter())
                .for_each(|(o, b)| *o = *o * (1.0 - 0.3 * bloom) + bloom * 0.55 * b);
        }
    }

    // Scan bands: the camera's shutter catches only part of the screen's refresh lit; outside
    // that band the phosphor has partly faded. The band moves as refresh and frame rate beat.
    let bands = v.f("scan_contrast");
    if bands > 0.0 {
        let refresh = v.f("refresh");
        let lit = (refresh / v.f("shutter")).clamp(0.02, 1.0);
        let persist = v.f("persistence");
        let phase = (cx.frame_index as f32 * refresh / cx.fps.max(1.0) as f32).fract();
        let (sa, ca) = v.f("band_angle").to_radians().sin_cos();
        let avg = lit + (1.0 - lit) * persist;
        let edge = 0.04;
        let [r, g, b] = p;
        r.par_chunks_mut(w)
            .zip(g.par_chunks_mut(w))
            .zip(b.par_chunks_mut(w))
            .enumerate()
            .for_each(|(yy, ((r, g), b))| {
                for x in 0..w {
                    let u = (yy as f32 / h as f32) * ca + (x as f32 / w as f32) * sa;
                    let d = (u - phase).rem_euclid(1.0);
                    let on = smooth(0.0, edge, d) * (1.0 - smooth(lit, lit + edge, d));
                    let e = (on + (1.0 - on) * persist) / avg;
                    let k = (1.0 + (e - 1.0) * bands.min(1.0))
                        * if bands > 1.0 {
                            e.powf(bands - 1.0)
                        } else {
                            1.0
                        };
                    r[x] *= k;
                    g[x] *= k;
                    b[x] *= k;
                }
            });
    }

    // The view: faceplate curvature, lens, overscan, scan linearity, convergence.
    let k = v.f("curvature") * 0.18;
    let fish = v.f("fisheye") * 0.12;
    let zoom = 1.0 - 0.2 * v.f("overscan");
    let stretch = v.f("line_stretch") * 0.25;
    let conv = v.f("convergence") * scale / (0.5 * w as f32);
    let (cs, cc) = v.f("convergence_angle").to_radians().sin_cos();
    let outside = v.choice("outside");
    let vig = v.f("vignette");
    let aspect = w as f32 / h as f32;
    let src = p.clone();
    let sample = |plane: &[f32], u: f32, vv: f32| -> f32 {
        let mut x = (u + 1.0) * 0.5 * w as f32 - 0.5;
        let mut y = (vv + 1.0) * 0.5 * h as f32 - 0.5;
        if outside == 2 {
            x = x.clamp(0.0, (w - 1) as f32);
            y = y.clamp(0.0, (h - 1) as f32);
        } else if x < 0.0 || y < 0.0 || x > (w - 1) as f32 || y > (h - 1) as f32 {
            return 0.0;
        }
        let (x0, y0) = (x as usize, y as usize);
        let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
        let (tx, ty) = (x - x0 as f32, y - y0 as f32);
        let a = plane[y0 * w + x0] + (plane[y0 * w + x1] - plane[y0 * w + x0]) * tx;
        let b = plane[y1 * w + x0] + (plane[y1 * w + x1] - plane[y1 * w + x0]) * tx;
        a + (b - a) * ty
    };
    let [r, g, b] = p;
    r.par_chunks_mut(w)
        .zip(g.par_chunks_mut(w))
        .zip(b.par_chunks_mut(w))
        .zip(alpha.par_chunks_mut(w))
        .enumerate()
        .for_each(|(yy, (((r, g), b), a))| {
            for x in 0..w {
                let u0 = (x as f32 + 0.5) / w as f32 * 2.0 - 1.0;
                let v0 = (yy as f32 + 0.5) / h as f32 * 2.0 - 1.0;
                // Radius on the physical screen (wider than tall).
                let r2 = (u0 * aspect / 1.78).powi(2) + v0 * v0;
                let lens = 1.0 + fish * r2;
                let bulge = 1.0 + k * r2;
                let mut su = u0 * lens * bulge * zoom;
                let sv = v0 * lens * bulge * zoom;
                su += stretch * su * (1.0 - su * su).max(0.0);
                let rad = (su * su + sv * sv).sqrt();
                let (ox, oy) = (cc * conv * 0.5, cs * conv * 0.5);
                let cr = 1.0 + conv * rad;
                let cb = 1.0 - conv * rad;
                let cover = if outside == 2 {
                    1.0
                } else {
                    let soft = 0.006 + 0.03 * k;
                    smooth(0.0, soft, 1.0 - su.abs()) * smooth(0.0, soft, 1.0 - sv.abs())
                };
                // Gentle in the middle, half brightness in the corners at full strength.
                let shade = 1.0 - vig * 0.5 * (r2 * 0.5).powi(2).min(1.0);
                r[x] = sample(&src[0], su * cr + ox, sv * cr + oy) * shade;
                g[x] = sample(&src[1], su, sv) * shade;
                b[x] = sample(&src[2], su * cb - ox, sv * cb - oy) * shade;
                if outside == 1 {
                    a[x] *= cover;
                } else {
                    r[x] *= cover;
                    g[x] *= cover;
                    b[x] *= cover;
                }
            }
        });

    // Moiré and rainbow: the beat between the mask and the camera's pixels, bent by the glass.
    let moire = v.f("moire");
    let rainbow = v.f("rainbow");
    if moire > 0.0 || rainbow > 0.0 {
        let fb = 1.0 / (mp * 7.0);
        let drift = t * 0.15;
        let [r, g, b] = p;
        r.par_chunks_mut(w)
            .zip(g.par_chunks_mut(w))
            .zip(b.par_chunks_mut(w))
            .enumerate()
            .for_each(|(yy, ((r, g), b))| {
                for x in 0..w {
                    let u = x as f32 / w as f32 * 2.0 - 1.0;
                    let vv = yy as f32 / h as f32 * 2.0 - 1.0;
                    let warp = 1.0 + 0.35 * (u * u + vv * vv);
                    let base = (x as f32 * 0.99 + yy as f32 * 0.14) * warp;
                    let l0 = luma(r[x], g[x], b[x]);
                    if moire > 0.0 {
                        let m = 1.0 + moire * 0.4 * (TAU * (fb * base + drift)).cos();
                        r[x] *= m;
                        g[x] *= m;
                        b[x] *= m;
                    }
                    if rainbow > 0.0 && l0 > 1e-4 {
                        // Broad pastel bands: the three colours beat out of step; brightness kept.
                        let ph = TAU * (fb * 0.35 * base + drift * 0.7) + 0.6 * vv;
                        let wgt = rainbow * l0.sqrt().min(1.0) * 0.6;
                        let tr = 1.0 + wgt * ph.cos();
                        let tg = 1.0 + wgt * (ph + TAU / 3.0).cos();
                        let tb = 1.0 + wgt * (ph + 2.0 * TAU / 3.0).cos();
                        let (nr, ng, nb) = (r[x] * tr, g[x] * tg, b[x] * tb);
                        let l1 = luma(nr, ng, nb).max(1e-6);
                        let k = luma(r[x], g[x], b[x]) / l1;
                        r[x] = nr * k;
                        g[x] = ng * k;
                        b[x] = nb * k;
                    }
                }
            });
    }

    // Glass glow and spectral bloom (red spreads furthest, blue least).
    let glow = v.f("glow");
    let spectral = v.f("spectral_bloom");
    if glow > 0.0 || spectral > 0.0 {
        let radii = [1.25f32, 1.0, 0.75];
        for (c, plane) in p.iter_mut().enumerate() {
            let mut near = plane.clone();
            gaussian(&mut near, w, h, 2.5 * scale);
            let mut far = plane.clone();
            gaussian(&mut far, w, h, 14.0 * scale);
            let mut spec = Vec::new();
            if spectral > 0.0 {
                spec = plane.clone();
                gaussian(&mut spec, w, h, 22.0 * scale * radii[c]);
            }
            plane.par_iter_mut().enumerate().for_each(|(j, o)| {
                let mut val = *o * (1.0 - 0.15 * glow) + glow * (0.1 * near[j] + 0.08 * far[j]);
                if spectral > 0.0 {
                    val += spectral * 0.22 * radii[c] * spec[j];
                }
                *o = val;
            });
        }
    }
}
