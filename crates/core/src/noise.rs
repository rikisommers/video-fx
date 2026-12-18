//! Deterministic per-pixel noise: the same frame, seed and pixel always give the same value.

use std::f32::consts::TAU;

/// A 32-bit integer hash with good avalanche (the "lowbias32" constants published by Chris
/// Wellons, public domain).
#[inline]
pub fn hash32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// A key for one frame of one noise layer, so layers and frames are independent.
#[inline]
pub fn frame_key(seed: u32, frame: i64, layer: u32) -> u32 {
    hash32(
        seed ^ hash32(
            frame as u32 ^ hash32((frame >> 32) as u32 ^ hash32(layer.wrapping_add(0x9e37_79b9))),
        ),
    )
}

/// Uniform in `[0, 1)` for pixel `(x, y)` under `key`.
#[inline]
pub fn uniform(key: u32, x: u32, y: u32) -> f32 {
    (hash32(key ^ hash32(x ^ hash32(y))) >> 8) as f32 / 16_777_216.0
}

/// Standard normal for pixel `(x, y)` under `key` (Box–Muller).
#[inline]
pub fn gauss(key: u32, x: u32, y: u32) -> f32 {
    let k = hash32(key ^ hash32(x ^ hash32(y)));
    let u1 = ((hash32(k) >> 8) as f32 + 0.5) / 16_777_216.0;
    let u2 = (hash32(k ^ 0x68e3_1da4) >> 8) as f32 / 16_777_216.0;
    (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gauss_has_unit_variance_and_zero_mean() {
        let n = 200_000u32;
        let (mut s, mut s2) = (0.0f64, 0.0f64);
        for i in 0..n {
            let g = gauss(7, i % 512, i / 512) as f64;
            s += g;
            s2 += g * g;
        }
        let mean = s / n as f64;
        let var = s2 / n as f64 - mean * mean;
        assert!(
            mean.abs() < 0.02 && (var - 1.0).abs() < 0.03,
            "mean {mean} var {var}"
        );
    }

    #[test]
    fn frames_get_different_noise_and_repeat_exactly() {
        let a = frame_key(1, 10, 0);
        assert_eq!(a, frame_key(1, 10, 0));
        assert_ne!(gauss(a, 3, 4), gauss(frame_key(1, 11, 0), 3, 4));
    }
}
