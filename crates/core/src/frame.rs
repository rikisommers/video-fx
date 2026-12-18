//! The pixel buffer every effect works on.

use rayon::prelude::*;

/// Straight-alpha RGBA in `f32`, rows stored one after another (`px[y * w + x]`).
///
/// Row order is whatever the host uses (top-down in the CLI, bottom-up in OpenFX); the effects
/// never depend on it.
#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    pub w: usize,
    pub h: usize,
    pub px: Vec<[f32; 4]>,
}

impl Frame {
    /// A frame filled with one colour.
    pub fn filled(w: usize, h: usize, c: [f32; 4]) -> Self {
        Self {
            w,
            h,
            px: vec![c; w * h],
        }
    }

    /// Replace NaN and infinite channels with 0 so one bad pixel cannot spread through a blur.
    pub fn sanitize(&mut self) {
        self.px.par_iter_mut().for_each(|p| {
            for c in p.iter_mut() {
                if !c.is_finite() {
                    *c = 0.0;
                }
            }
        });
    }

    /// Split RGB into three planes.
    pub fn planes(&self) -> [Vec<f32>; 3] {
        let mut out = [
            vec![0.0; self.px.len()],
            vec![0.0; self.px.len()],
            vec![0.0; self.px.len()],
        ];
        let [r, g, b] = &mut out;
        r.par_iter_mut()
            .zip(g.par_iter_mut())
            .zip(b.par_iter_mut())
            .zip(self.px.par_iter())
            .for_each(|(((r, g), b), p)| {
                *r = p[0];
                *g = p[1];
                *b = p[2];
            });
        out
    }

    /// Write three planes back as RGB, keeping alpha.
    pub fn set_planes(&mut self, planes: &[Vec<f32>; 3]) {
        let [r, g, b] = planes;
        self.px
            .par_iter_mut()
            .zip(r.par_iter().zip(g.par_iter()).zip(b.par_iter()))
            .for_each(|(p, ((r, g), b))| {
                p[0] = *r;
                p[1] = *g;
                p[2] = *b;
            });
    }
}
