//! Gaussian blur of a single plane, approximated by three box blurs.
//!
//! The box widths follow Kovesi, "Fast Almost-Gaussian Filtering" (DICTA 2010): three passes of
//! the right widths give a Gaussian of the requested sigma to within a few percent, at a cost that
//! does not depend on the radius. Edges repeat the border pixel.

use rayon::prelude::*;

/// Blur `plane` (`w` × `h`, rows in order) with a Gaussian of standard deviation `sigma` pixels.
/// Sigmas below 0.3 px leave the plane unchanged.
pub fn gaussian(plane: &mut [f32], w: usize, h: usize, sigma: f32) {
    if sigma.is_nan() || sigma < 0.3 || w == 0 || h == 0 || plane.len() != w * h {
        return;
    }
    // Beyond a few frame sizes a wider blur changes nothing but the cost.
    let radii = box_radii(sigma.min(w.max(h) as f32 * 4.0), 3);
    for &r in &radii {
        box_rows(plane, w, r);
    }
    let mut t = transpose(plane, w, h);
    for &r in &radii {
        box_rows(&mut t, h, r);
    }
    let back = transpose(&t, h, w);
    plane.copy_from_slice(&back);
}

/// Blur along rows only (a 1-D Gaussian per row, rows `w` long). Sigmas below 0.3 do nothing.
pub fn gaussian_rows(plane: &mut [f32], w: usize, sigma: f32) {
    if sigma.is_nan() || sigma < 0.3 || w == 0 || !plane.len().is_multiple_of(w) {
        return;
    }
    for r in box_radii(sigma.min(w as f32 * 4.0), 3) {
        box_rows(plane, w, r);
    }
}

/// Radii of `n` box filters whose sequence approximates a Gaussian of `sigma`.
fn box_radii(sigma: f32, n: usize) -> Vec<usize> {
    let s = sigma as f64;
    let nf = n as f64;
    let w_ideal = (12.0 * s * s / nf + 1.0).sqrt();
    let mut wl = w_ideal.floor() as i64;
    if wl % 2 == 0 {
        wl -= 1;
    }
    let wl = wl.max(1);
    let wu = wl + 2;
    let wlf = wl as f64;
    let m =
        ((12.0 * s * s - nf * wlf * wlf - 4.0 * nf * wlf - 3.0 * nf) / (-4.0 * wlf - 4.0)).round();
    (0..n)
        .map(|i| if (i as f64) < m { wl } else { wu })
        .map(|w| ((w - 1) / 2) as usize)
        .collect()
}

/// One box pass of radius `r` along every row.
fn box_rows(buf: &mut [f32], w: usize, r: usize) {
    if r == 0 || w == 0 {
        return;
    }
    let norm = 1.0 / (2 * r + 1) as f64;
    let last = w as isize - 1;
    let ri = r as isize;
    buf.par_chunks_mut(w)
        .for_each_init(Vec::new, |src: &mut Vec<f32>, row| {
            src.clear();
            src.extend_from_slice(row);
            let at = |i: isize| src[i.clamp(0, last) as usize] as f64;
            let mut acc: f64 = (-ri..=ri).map(at).sum();
            for (x, out) in row.iter_mut().enumerate() {
                *out = (acc * norm) as f32;
                let xi = x as isize;
                acc += at(xi + ri + 1) - at(xi - ri);
            }
        });
}

/// `src` (`w` × `h`) with rows and columns swapped (`h` × `w`).
pub fn transpose(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0; w * h];
    out.par_chunks_mut(h).enumerate().for_each(|(x, col)| {
        for (y, o) in col.iter_mut().enumerate() {
            *o = src[y * w + x];
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn variance_of_blurred_impulse(sigma: f32) -> f64 {
        let (w, h) = (161, 1);
        let mut p = vec![0.0; w * h];
        p[80] = 1.0;
        // Blur rows only: blur a 1-row plane, then the column pass is a no-op on a single row.
        gaussian(&mut p, w, h, sigma);
        let sum: f64 = p.iter().map(|&v| v as f64).sum();
        p.iter()
            .enumerate()
            .map(|(i, &v)| v as f64 * ((i as f64 - 80.0).powi(2)))
            .sum::<f64>()
            / sum
    }

    #[test]
    fn spreads_like_a_gaussian_of_the_requested_sigma() {
        for sigma in [1.0f32, 3.0, 8.0] {
            let sd = variance_of_blurred_impulse(sigma).sqrt();
            assert!(
                (sd - sigma as f64).abs() < 0.15 * sigma as f64 + 0.2,
                "sigma {sigma} gave {sd}"
            );
        }
    }

    #[test]
    fn keeps_a_flat_plane_flat_and_energy_constant() {
        let (w, h) = (37, 23);
        let mut p = vec![0.5; w * h];
        gaussian(&mut p, w, h, 6.0);
        assert!(p.iter().all(|v| (v - 0.5).abs() < 1e-5));
    }
}
