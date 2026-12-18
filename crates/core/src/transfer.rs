//! How the host's pixels are encoded, so effects can work in linear light.

use rayon::prelude::*;

use crate::frame::Frame;
use crate::param::{Kind, ParamDesc};

/// The control every effect gets first.
pub const INPUT_TRANSFER_PARAM: ParamDesc = ParamDesc {
    id: "input_transfer",
    label: "Input Encoding",
    hint: "How the incoming pixels are encoded. Pick Linear for scene-linear or ACES pipelines, \
           Gamma 2.4 for a Rec.709 timeline, sRGB for web or graphics material. The output is \
           encoded the same way.",
    group: "",
    kind: Kind::Choice {
        options: &["Linear", "Gamma 2.4 (Rec.709)", "sRGB"],
        default: 1,
    },
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transfer {
    Linear,
    Gamma24,
    Srgb,
}

impl Transfer {
    pub fn from_index(i: usize) -> Self {
        match i {
            0 => Self::Linear,
            2 => Self::Srgb,
            _ => Self::Gamma24,
        }
    }

    pub fn to_linear(self, v: f32) -> f32 {
        match self {
            Self::Linear => v,
            Self::Gamma24 => v.max(0.0).powf(2.4),
            Self::Srgb => {
                let v = v.max(0.0);
                if v <= 0.04045 {
                    v / 12.92
                } else {
                    ((v + 0.055) / 1.055).powf(2.4)
                }
            }
        }
    }

    pub fn from_linear(self, v: f32) -> f32 {
        match self {
            Self::Linear => v,
            Self::Gamma24 => v.max(0.0).powf(1.0 / 2.4),
            Self::Srgb => {
                let v = v.max(0.0);
                if v <= 0.003_130_8 {
                    v * 12.92
                } else {
                    1.055 * v.powf(1.0 / 2.4) - 0.055
                }
            }
        }
    }

    pub fn decode(self, f: &mut Frame) {
        if self != Self::Linear {
            f.px.par_iter_mut().for_each(|p| {
                for c in &mut p[..3] {
                    *c = self.to_linear(*c);
                }
            });
        }
    }

    pub fn encode(self, f: &mut Frame) {
        if self != Self::Linear {
            f.px.par_iter_mut().for_each(|p| {
                for c in &mut p[..3] {
                    *c = self.from_linear(*c);
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips() {
        for t in [Transfer::Linear, Transfer::Gamma24, Transfer::Srgb] {
            for v in [0.0f32, 0.001, 0.02, 0.18, 0.5, 1.0, 2.0] {
                assert!(
                    (t.to_linear(t.from_linear(v)) - v).abs() < 1e-4 * (1.0 + v),
                    "{t:?} {v}"
                );
            }
        }
    }
}
