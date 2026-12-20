//! ChromaMap: the colour effects of the early desktop video switchers.
//!
//! Those machines had no colour grading. They had a lookup table between the frame buffer and the
//! output: brightness in, colour out. Loading a different table recoloured the picture instantly,
//! and stepping through the table's entries every frame made the colours cycle. This models the
//! same chain on the encoded (display) values, where those tables worked:
//!
//! 1. **Tone**: posterize (fewer levels), solarize (tones above a threshold fold back down, as in
//!    the Sabattier effect), negative.
//! 2. **Palette**: brightness looked up in a gradient, optionally wrapped several times across the
//!    range (bands), offset, and cycling over time, smoothly or in steps.
//! 3. **Colour**: hue rotation (still or cycling) and saturation.
//! 4. **Mix** with the original.

use rayon::prelude::*;

use crate::frame::Frame;
use crate::param::{Kind, ParamDesc, Values};
use crate::{Effect, Preset, RenderCx, Value};

const fn dbl(
    id: &'static str,
    label: &'static str,
    hint: &'static str,
    group: &'static str,
    range: (f64, f64, f64),
    display: (f64, f64),
) -> ParamDesc {
    ParamDesc {
        id,
        label,
        hint,
        group,
        kind: Kind::Double {
            default: range.0,
            min: range.1,
            max: range.2,
            display,
        },
    }
}

const fn int(
    id: &'static str,
    label: &'static str,
    hint: &'static str,
    group: &'static str,
    range: (i32, i32, i32),
) -> ParamDesc {
    ParamDesc {
        id,
        label,
        hint,
        group,
        kind: Kind::Int {
            default: range.0,
            min: range.1,
            max: range.2,
        },
    }
}

const fn choice(
    id: &'static str,
    label: &'static str,
    hint: &'static str,
    group: &'static str,
    options: &'static [&'static str],
    default: usize,
) -> ParamDesc {
    ParamDesc {
        id,
        label,
        hint,
        group,
        kind: Kind::Choice { options, default },
    }
}

const fn rgb(
    id: &'static str,
    label: &'static str,
    hint: &'static str,
    group: &'static str,
    default: [f64; 3],
) -> ParamDesc {
    ParamDesc {
        id,
        label,
        hint,
        group,
        kind: Kind::Rgb { default },
    }
}

const G: &str = "";
const TONE: &str = "Tone";
const PALETTE: &str = "Palette";
const COLOUR: &str = "Colour";

/// One gradient: evenly spaced stops of encoded RGB. A cyclic gradient ends where it starts, so
/// wrapping it shows no seam; any other one is mirrored when it wraps.
struct Gradient {
    stops: &'static [[f32; 3]],
    cyclic: bool,
}

/// Option 0 is no palette; option `k` is `GRADIENTS[k - 1]`; the last is the custom tritone.
const PALETTE_NAMES: &[&str] = &[
    "None",
    "Sepia",
    "Cyanotype",
    "Thermal",
    "Fire",
    "Ice",
    "Gold",
    "Neon",
    "Rainbow",
    "Acid",
    "Ultraviolet",
    "Custom",
];
const PALETTE_NONE: usize = 0;
const PALETTE_CUSTOM: usize = PALETTE_NAMES.len() - 1;

static GRADIENTS: &[Gradient] = &[
    // Sepia
    Gradient {
        stops: &[
            [0.08, 0.05, 0.03],
            [0.42, 0.29, 0.18],
            [0.80, 0.68, 0.50],
            [1.00, 0.96, 0.88],
        ],
        cyclic: false,
    },
    // Cyanotype
    Gradient {
        stops: &[[0.02, 0.05, 0.16], [0.08, 0.28, 0.58], [0.86, 0.93, 1.00]],
        cyclic: false,
    },
    // Thermal
    Gradient {
        stops: &[
            [0.00, 0.00, 0.00],
            [0.10, 0.00, 0.55],
            [0.65, 0.00, 0.70],
            [0.95, 0.10, 0.15],
            [1.00, 0.55, 0.00],
            [1.00, 0.92, 0.10],
            [1.00, 1.00, 1.00],
        ],
        cyclic: false,
    },
    // Fire
    Gradient {
        stops: &[
            [0.00, 0.00, 0.00],
            [0.50, 0.02, 0.00],
            [0.95, 0.35, 0.00],
            [1.00, 0.80, 0.15],
            [1.00, 1.00, 0.85],
        ],
        cyclic: false,
    },
    // Ice
    Gradient {
        stops: &[
            [0.00, 0.01, 0.06],
            [0.05, 0.20, 0.55],
            [0.20, 0.75, 0.95],
            [0.95, 1.00, 1.00],
        ],
        cyclic: false,
    },
    // Gold
    Gradient {
        stops: &[
            [0.10, 0.05, 0.00],
            [0.55, 0.35, 0.05],
            [0.95, 0.78, 0.30],
            [1.00, 0.97, 0.80],
        ],
        cyclic: false,
    },
    // Neon
    Gradient {
        stops: &[
            [0.10, 0.00, 0.25],
            [0.95, 0.05, 0.75],
            [0.05, 0.90, 1.00],
            [0.60, 1.00, 0.10],
        ],
        cyclic: false,
    },
    // Rainbow
    Gradient {
        stops: &[
            [1.00, 0.00, 0.00],
            [1.00, 1.00, 0.00],
            [0.00, 1.00, 0.00],
            [0.00, 1.00, 1.00],
            [0.00, 0.00, 1.00],
            [1.00, 0.00, 1.00],
            [1.00, 0.00, 0.00],
        ],
        cyclic: true,
    },
    // Acid
    Gradient {
        stops: &[
            [0.20, 1.00, 0.10],
            [1.00, 1.00, 0.00],
            [1.00, 0.20, 0.60],
            [0.10, 0.90, 1.00],
            [0.20, 1.00, 0.10],
        ],
        cyclic: true,
    },
    // Ultraviolet
    Gradient {
        stops: &[
            [0.00, 0.00, 0.00],
            [0.18, 0.02, 0.45],
            [0.55, 0.10, 0.95],
            [1.00, 0.50, 0.95],
            [1.00, 0.90, 1.00],
        ],
        cyclic: false,
    },
];

const LOOK_NAMES: &[&str] = &[
    "Custom",
    "Sepia Tone",
    "Cyanotype",
    "Thermal Camera",
    "Solar Flare",
    "Neon Cycle",
    "Rainbow Melt",
    "Palette Cycle",
    "Poster Pop",
    "Negative",
    "X-Ray",
    "Gold Leaf",
    "Acid Bands",
    "Ultraviolet",
];

static PARAMS: &[ParamDesc] = &[
    choice(
        "look",
        "Look",
        "A starting point. Picking one sets the controls below; then adjust from there.",
        G,
        LOOK_NAMES,
        0,
    ),
    dbl(
        "mix",
        "Mix",
        "Blend with the original picture.",
        G,
        (1.0, 0.0, 1.0),
        (0.0, 1.0),
    ),
    int(
        "posterize",
        "Posterize",
        "Levels per channel. 0: off. Few levels give flat areas of colour; before a palette they make its colours step.",
        TONE,
        (0, 0, 64),
    ),
    dbl(
        "solarize",
        "Solarize",
        "Tones brighter than the threshold fold back down, so highlights go dark and edges glow.",
        TONE,
        (0.0, 0.0, 1.0),
        (0.0, 1.0),
    ),
    dbl(
        "solarize_threshold",
        "Solarize Threshold",
        "Where tones start to fold back.",
        TONE,
        (0.5, 0.05, 0.95),
        (0.1, 0.9),
    ),
    dbl(
        "negative",
        "Negative",
        "Inverts the picture.",
        TONE,
        (0.0, 0.0, 1.0),
        (0.0, 1.0),
    ),
    choice(
        "palette",
        "Palette",
        "The colours brightness is mapped to, from dark to light. Custom uses the three colours below.",
        PALETTE,
        PALETTE_NAMES,
        3,
    ),
    dbl(
        "palette_amount",
        "Palette Amount",
        "How much of the palette colour replaces the picture's own.",
        PALETTE,
        (1.0, 0.0, 1.0),
        (0.0, 1.0),
    ),
    dbl(
        "bands",
        "Bands",
        "How many times the palette runs from dark to light. Above 1 brightness wraps round it, drawing contours.",
        PALETTE,
        (1.0, 0.25, 16.0),
        (0.5, 8.0),
    ),
    dbl(
        "offset",
        "Offset",
        "Slides the palette along the brightness range.",
        PALETTE,
        (0.0, -1.0, 1.0),
        (-1.0, 1.0),
    ),
    dbl(
        "cycle_speed",
        "Cycle Speed",
        "Moves the palette over time, in trips round it per second. Negative runs it the other way.",
        PALETTE,
        (0.0, -8.0, 8.0),
        (-2.0, 2.0),
    ),
    int(
        "cycle_steps",
        "Cycle Steps",
        "Steps per trip round the palette while cycling. 0: smooth. A few steps make the colours jump, as palette cycling on old hardware did.",
        PALETTE,
        (0, 0, 64),
    ),
    rgb(
        "custom_shadows",
        "Custom Shadows",
        "Shadow colour of the Custom palette.",
        PALETTE,
        [0.01, 0.0, 0.04],
    ),
    rgb(
        "custom_mids",
        "Custom Mids",
        "Mid-tone colour of the Custom palette.",
        PALETTE,
        [0.6, 0.05, 0.2],
    ),
    rgb(
        "custom_highlights",
        "Custom Highlights",
        "Highlight colour of the Custom palette.",
        PALETTE,
        [1.0, 0.85, 0.4],
    ),
    dbl(
        "hue",
        "Hue",
        "Rotates every colour round the colour wheel, in degrees.",
        COLOUR,
        (0.0, -180.0, 180.0),
        (-180.0, 180.0),
    ),
    dbl(
        "hue_cycle",
        "Hue Cycle",
        "Turns the colour wheel over time, in turns per second.",
        COLOUR,
        (0.0, -8.0, 8.0),
        (-2.0, 2.0),
    ),
    dbl(
        "saturation",
        "Saturation",
        "0: black and white. Above 1: stronger colour.",
        COLOUR,
        (1.0, 0.0, 3.0),
        (0.0, 2.0),
    ),
];

const fn d(id: &'static str, v: f64) -> (&'static str, Value) {
    (id, Value::Double(v))
}
const fn i(id: &'static str, v: i32) -> (&'static str, Value) {
    (id, Value::Int(v))
}
const fn c(id: &'static str, k: usize) -> (&'static str, Value) {
    (id, Value::Choice(k))
}

/// The looks, in `LOOK_NAMES` order after "Custom". Each lists what it changes from the defaults.
static PRESETS: &[Preset] = &[
    Preset {
        name: "Sepia Tone",
        values: &[c("palette", 1)],
    },
    Preset {
        name: "Cyanotype",
        values: &[c("palette", 2), d("palette_amount", 0.9)],
    },
    Preset {
        name: "Thermal Camera",
        values: &[c("palette", 3), i("posterize", 24)],
    },
    // Folded highlights through a fire palette.
    Preset {
        name: "Solar Flare",
        values: &[
            c("palette", 4),
            d("solarize", 0.75),
            d("solarize_threshold", 0.7),
            d("palette_amount", 0.85),
        ],
    },
    Preset {
        name: "Neon Cycle",
        values: &[c("palette", 7), d("bands", 2.0), d("cycle_speed", 0.4)],
    },
    Preset {
        name: "Rainbow Melt",
        values: &[c("palette", 8), d("bands", 3.0), d("cycle_speed", 0.75)],
    },
    // Flat bands of colour that jump round the palette.
    Preset {
        name: "Palette Cycle",
        values: &[
            c("palette", 8),
            i("posterize", 8),
            d("bands", 1.5),
            d("cycle_speed", 1.0),
            i("cycle_steps", 8),
        ],
    },
    Preset {
        name: "Poster Pop",
        values: &[
            c("palette", PALETTE_NONE),
            i("posterize", 4),
            d("saturation", 1.6),
        ],
    },
    Preset {
        name: "Negative",
        values: &[c("palette", PALETTE_NONE), d("negative", 1.0)],
    },
    Preset {
        name: "X-Ray",
        values: &[c("palette", 5), d("negative", 1.0)],
    },
    Preset {
        name: "Gold Leaf",
        values: &[c("palette", 6), d("solarize", 0.3)],
    },
    Preset {
        name: "Acid Bands",
        values: &[c("palette", 9), d("bands", 6.0), d("cycle_speed", 0.25)],
    },
    Preset {
        name: "Ultraviolet",
        values: &[c("palette", 10), d("saturation", 1.2)],
    },
];

/// Encoded values are treated as display gamma 2.4, as the lookup tables of the era saw them.
fn encode(v: f32) -> f32 {
    v.max(0.0).powf(1.0 / 2.4)
}
fn decode(v: f32) -> f32 {
    v.max(0.0).powf(2.4)
}

/// A matrix turning linear (or encoded) RGB round the grey axis by `degrees`.
pub(crate) fn hue_matrix(degrees: f32) -> [[f32; 3]; 3] {
    let (s, c) = degrees.to_radians().sin_cos();
    let k = (1.0 - c) / 3.0;
    let r = 3f32.sqrt().recip() * s;
    [
        [c + k, k - r, k + r],
        [k + r, c + k, k - r],
        [k - r, k + r, c + k],
    ]
}

#[inline]
pub(crate) fn apply(m: &[[f32; 3]; 3], p: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2],
    ]
}

/// Settings for one frame, read once.
struct Settings {
    mix: f32,
    posterize: i32,
    solarize: f32,
    threshold: f32,
    negative: f32,
    /// The palette's stops, or `None` for no palette.
    stops: Option<(Vec<[f32; 3]>, bool)>,
    amount: f32,
    bands: f32,
    /// Offset plus the cycle's position at this frame.
    phase: f32,
    hue: Option<[[f32; 3]; 3]>,
    saturation: f32,
}

impl Settings {
    fn read(v: &Values, cx: &RenderCx) -> Self {
        let secs = cx.frame_index as f64 / cx.fps.max(1e-3);
        let mut cycle = (v.f("cycle_speed") as f64 * secs).rem_euclid(1.0) as f32;
        let steps = v.int("cycle_steps");
        if steps > 0 {
            cycle = (cycle * steps as f32).floor() / steps as f32;
        }
        let palette = v.choice("palette");
        let stops = match palette {
            PALETTE_NONE => None,
            PALETTE_CUSTOM => Some((
                ["custom_shadows", "custom_mids", "custom_highlights"]
                    .iter()
                    .map(|id| v.rgb(id).map(encode))
                    .collect(),
                false,
            )),
            k => GRADIENTS.get(k - 1).map(|g| (g.stops.to_vec(), g.cyclic)),
        };
        let turns = (v.f("hue_cycle") as f64 * secs).rem_euclid(1.0) as f32;
        let hue = (v.f("hue") + 360.0 * turns).rem_euclid(360.0);
        Self {
            mix: v.f("mix"),
            posterize: v.int("posterize"),
            solarize: v.f("solarize"),
            threshold: v.f("solarize_threshold").clamp(0.05, 0.95),
            negative: v.f("negative"),
            stops,
            amount: v.f("palette_amount"),
            bands: v.f("bands").max(0.01),
            phase: v.f("offset") + cycle,
            hue: (hue > 1e-3 && hue < 360.0 - 1e-3).then(|| hue_matrix(hue)),
            saturation: v.f("saturation"),
        }
    }

    /// One pixel, encoded values in and out.
    fn pixel(&self, p: [f32; 3]) -> [f32; 3] {
        let mut q = p;
        if self.posterize >= 2 {
            let n = (self.posterize - 1) as f32;
            for v in &mut q {
                *v = (v.clamp(0.0, 1.0) * n).round() / n;
            }
        }
        if self.solarize > 0.0 {
            let t = self.threshold;
            for v in &mut q {
                let x = v.clamp(0.0, 1.0);
                let folded = if x < t { x } else { t * (1.0 - x) / (1.0 - t) };
                *v += (folded - *v) * self.solarize;
            }
        }
        if self.negative > 0.0 {
            for v in &mut q {
                *v += (1.0 - v.clamp(0.0, 1.0) - *v) * self.negative;
            }
        }
        if let Some((stops, cyclic)) = &self.stops
            && self.amount > 0.0
        {
            let l = crate::luma(q[0], q[1], q[2]).clamp(0.0, 1.0);
            let pal = lookup(stops, *cyclic, l * self.bands + self.phase);
            for k in 0..3 {
                q[k] += (pal[k] - q[k]) * self.amount;
            }
        }
        if let Some(m) = &self.hue {
            q = apply(m, q);
        }
        if self.saturation != 1.0 {
            let l = crate::luma(q[0], q[1], q[2]);
            for v in &mut q {
                *v = l + (*v - l) * self.saturation;
            }
        }
        q
    }
}

/// The gradient's colour at `u`, wrapping (cyclic) or mirroring (otherwise) outside `0..1`.
fn lookup(stops: &[[f32; 3]], cyclic: bool, u: f32) -> [f32; 3] {
    let Some(last) = stops.len().checked_sub(1) else {
        return [0.0; 3];
    };
    if last == 0 {
        return stops[0];
    }
    let u = if !u.is_finite() {
        0.0
    } else if cyclic {
        u.rem_euclid(1.0)
    } else {
        let m = u.rem_euclid(2.0);
        if m > 1.0 { 2.0 - m } else { m }
    };
    let x = u * last as f32;
    let k = (x.floor() as usize).min(last - 1);
    let f = x - k as f32;
    let (a, b) = (stops[k], stops[k + 1]);
    [
        a[0] + (b[0] - a[0]) * f,
        a[1] + (b[1] - a[1]) * f,
        a[2] + (b[2] - a[2]) * f,
    ]
}

pub struct ChromaMap;

impl Effect for ChromaMap {
    fn id(&self) -> &'static str {
        "chroma_map"
    }

    fn label(&self) -> &'static str {
        "Chroma Map"
    }

    fn description(&self) -> &'static str {
        "Switcher-era colour effects: brightness mapped through palettes that can band and cycle, posterize, solarize, negative and hue cycling."
    }

    fn params(&self) -> &'static [ParamDesc] {
        PARAMS
    }

    fn presets(&self) -> &'static [Preset] {
        PRESETS
    }

    fn render_linear(&self, frame: &mut Frame, values: &Values, cx: &RenderCx) {
        let s = Settings::read(values, cx);
        if s.mix <= 0.0 {
            return;
        }
        frame.px.par_iter_mut().for_each(|p| {
            let e = [encode(p[0]), encode(p[1]), encode(p[2])];
            let q = s.pixel(e);
            for k in 0..3 {
                p[k] = decode(e[k] + (q[k] - e[k]) * s.mix);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(set: &[(&str, Value)]) -> Values {
        let params = ChromaMap.all_params();
        let mut v = Values::new(params.iter());
        v.set("input_transfer", Value::Choice(0));
        for (id, val) in set {
            assert!(v.set(id, *val), "{id}");
        }
        v
    }

    fn ramp(w: usize, h: usize) -> Frame {
        let mut f = Frame::filled(w, h, [0.0, 0.0, 0.0, 1.0]);
        for y in 0..h {
            for x in 0..w {
                let g = decode(x as f32 / (w - 1) as f32);
                f.px[y * w + x] = [g, g * 0.8, g * 0.6, 1.0];
            }
        }
        f
    }

    fn render(v: &Values, t: i64) -> Frame {
        let mut f = ramp(64, 4);
        ChromaMap.process(&mut f, v, &RenderCx::at(t));
        f
    }

    #[test]
    fn neutral_settings_pass_the_picture_through() {
        let v = values(&[c("palette", PALETTE_NONE)]);
        let a = ramp(64, 4);
        let b = render(&v, 0);
        for (p, q) in a.px.iter().zip(&b.px) {
            for k in 0..4 {
                assert!((p[k] - q[k]).abs() < 1e-4, "{p:?} {q:?}");
            }
        }
    }

    #[test]
    fn palette_maps_dark_and_light_to_its_ends() {
        let v = values(&[c("palette", 4)]); // Fire: black to near white.
        let f = render(&v, 0);
        let dark = f.px[0];
        let light = f.px[63];
        assert!(dark[0] < 0.01 && dark[2] < 0.01, "{dark:?}");
        assert!(light[0] > 0.9 && light[1] > 0.7, "{light:?}");
    }

    #[test]
    fn mirrored_and_cyclic_wraps_have_no_jumps() {
        for g in GRADIENTS {
            let mut prev = lookup(g.stops, g.cyclic, 0.0);
            for k in 1..=600 {
                let cur = lookup(g.stops, g.cyclic, k as f32 / 100.0);
                let jump = (0..3).map(|c| (cur[c] - prev[c]).abs()).fold(0.0, f32::max);
                assert!(jump < 0.1, "jump {jump} at {k}");
                prev = cur;
            }
        }
    }

    #[test]
    fn cycling_moves_the_colours_and_steps_hold_them() {
        let v = values(&[c("palette", 8), d("cycle_speed", 1.0)]);
        assert_ne!(render(&v, 0).px[20], render(&v, 3).px[20]);
        // Four steps per second at 24 fps: frames 0 and 5 share a step, 6 is the next one.
        let v = values(&[c("palette", 8), d("cycle_speed", 1.0), i("cycle_steps", 4)]);
        assert_eq!(render(&v, 0).px[20], render(&v, 5).px[20]);
        assert_ne!(render(&v, 0).px[20], render(&v, 6).px[20]);
    }

    #[test]
    fn solarize_darkens_the_highlights() {
        let v = values(&[c("palette", PALETTE_NONE), d("solarize", 1.0)]);
        let f = render(&v, 0);
        assert!(f.px[63][0] < 0.01, "{:?}", f.px[63]);
        assert!(f.px[31][0] > 0.1);
    }

    #[test]
    fn posterize_leaves_only_its_levels() {
        let v = values(&[c("palette", PALETTE_NONE), i("posterize", 3)]);
        let f = render(&v, 0);
        for p in &f.px {
            let e = encode(p[0]);
            assert!([0.0, 0.5, 1.0].iter().any(|l| (e - l).abs() < 1e-3), "{e}");
        }
    }

    #[test]
    fn hue_matrix_keeps_grey_and_turns_full_circle() {
        let m = hue_matrix(120.0);
        let g = apply(&m, [0.4, 0.4, 0.4]);
        assert!(g.iter().all(|v| (v - 0.4).abs() < 1e-5));
        let r = apply(&m, [1.0, 0.0, 0.0]);
        assert!(r[1] > 0.9 && r[0].abs() < 1e-5, "{r:?}");
    }

    #[test]
    fn looks_line_up_with_the_menu_and_stay_finite() {
        assert_eq!(LOOK_NAMES.len(), PRESETS.len() + 1);
        assert_eq!(PALETTE_NAMES.len(), GRADIENTS.len() + 2);
        for (k, p) in PRESETS.iter().enumerate() {
            assert_eq!(LOOK_NAMES[k + 1], p.name);
            for (id, val) in p.values {
                let d = PARAMS
                    .iter()
                    .find(|d| d.id == *id)
                    .unwrap_or_else(|| panic!("{}: unknown control {id}", p.name));
                assert_eq!(d.clamp(*val), Some(*val), "{}: {id}", p.name);
            }
            let mut v = values(&[]);
            for (id, val) in ChromaMap.preset_values(p) {
                v.set(id, val);
            }
            let f = render(&v, 17);
            assert!(f.px.iter().flatten().all(|x| x.is_finite()), "{}", p.name);
        }
    }

    #[test]
    fn hostile_input_stays_finite() {
        let v = values(&[c("palette", 8), d("solarize", 0.5), d("bands", 16.0)]);
        let mut f = Frame::filled(4, 1, [0.0; 4]);
        f.px = vec![
            [f32::NAN, 1.0, 0.0, 1.0],
            [f32::INFINITY, -5.0, 1e30, 1.0],
            [-1.0, -1.0, -1.0, 0.0],
            [100.0, 0.0, 0.0, 1.0],
        ];
        ChromaMap.process(&mut f, &v, &RenderCx::at(3));
        assert!(f.px.iter().flatten().all(|x| x.is_finite()));
    }
}
