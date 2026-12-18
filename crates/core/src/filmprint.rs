//! Film print: a digital picture taken through a colour negative and printed onto print stock.
//!
//! The model follows how the photochemical chain behaves, written from the physics and the public
//! sensitometry literature (characteristic "H&D" curves, printer points, interimage effects), not
//! from any other implementation:
//!
//! 1. **Exposure** — the linear picture is the light reaching the negative, scaled by Exposure.
//! 2. **Optics** — a slight Gaussian softness (lens and emulsion MTF).
//! 3. **Halation** — light above a threshold scatters through the base, reflects off its back and
//!    re-exposes the emulsion from behind, mostly the red-sensitive layer that sits nearest the
//!    base. Modelled as the blurred excess highlight light, added back tinted.
//! 4. **Negative** — each layer's density as a function of log exposure: a soft toe, a long
//!    straight line of slope γₙ (about 0.6), and a soft shoulder. Slightly different γ per layer
//!    gives the colour crossover of real stocks (shadows and highlights drift apart in hue).
//! 5. **Grain** — silver/dye clouds: spatially correlated noise added to negative density, part
//!    shared by the layers (luminance grain), part per layer (colour grain).
//! 6. **Interimage effects** — development inhibitors from one layer suppress its neighbours,
//!    which pushes colours apart: modelled as a saturation of the per-layer density deviations.
//! 7. **Printing** — the print is exposed through the negative: print log exposure is the printer
//!    light minus negative density. Printer lights are solved so that mid grey prints neutral at
//!    0.18; Warmth and Tint move them in printer points (0.025 log E each, the trade convention).
//! 8. **Print** — print density rises with exposure along an S-curve (γₚ, a toe for highlights and
//!    a shoulder at maximum density). Silver retention leaves silver alongside the dye, adding a
//!    neutral density that follows the image: higher contrast, lower saturation.
//! 9. **Projection** — transmitted light is `10^-density` above the print's base density.
//!
//! The overall mid-tone slope is about γₙ·γₚ. Real negatives and prints multiply to about 1.6 for a
//! dark-surround projection of scene light; footage arriving here is already display-referred, so
//! the stocks keep the curve shapes but target an overall slope near 1.1–1.4.

use rayon::prelude::*;

use crate::blur::gaussian;
use crate::frame::Frame;
use crate::noise::{frame_key, gauss};
use crate::param::{Kind, ParamDesc, Values};
use crate::{Effect, RenderCx, luma, px_scale};

/// Density of mid grey on the print above base, so that it projects at 0.18.
const GREY_DENSITY: f32 = 0.744_727_5; // -log10(0.18)
/// One printer point in log10 exposure.
const PRINTER_POINT: f32 = 0.025;

/// The characteristic behaviour of one negative + print pairing.
#[derive(Clone, Copy, Debug)]
struct Stock {
    /// Negative straight-line slope per layer (R, G, B).
    neg_gamma: [f32; 3],
    /// Toe and shoulder positions in log10 exposure relative to mid grey, and their softness.
    neg_toe: f32,
    neg_toe_soft: f32,
    neg_shoulder: f32,
    neg_shoulder_soft: f32,
    /// Print straight-line slope per layer.
    print_gamma: [f32; 3],
    /// Print maximum density above base.
    print_range: f32,
    /// Softness of the print's toe (where highlights reach the base) and shoulder (blacks).
    print_toe_soft: f32,
    print_shoulder_soft: f32,
    /// Interimage saturation: 0 none, positive pushes colours apart.
    interimage: f32,
    /// Grain strength at Grain Amount 1.
    grain: f32,
    /// Halation strength at Halation Amount 1.
    halation: f32,
    /// Built-in printer-light bias, in printer points.
    warmth: f32,
    tint: f32,
    /// Built-in silver retention, 0..1.
    silver: f32,
}

const STANDARD: Stock = Stock {
    neg_gamma: [0.60, 0.62, 0.64],
    neg_toe: -1.9,
    neg_toe_soft: 0.35,
    neg_shoulder: 2.6,
    neg_shoulder_soft: 0.5,
    print_gamma: [1.95, 1.92, 1.88],
    print_range: 3.0,
    print_toe_soft: 0.12,
    print_shoulder_soft: 0.35,
    interimage: 0.25,
    grain: 0.6,
    halation: 0.6,
    warmth: 0.0,
    tint: 0.0,
    silver: 0.0,
};

/// Menu names. Descriptive, our own, and not the names of any manufacturer's product.
const STOCK_NAMES: &[&str] = &[
    "Standard Negative",
    "Fine Grain Daylight",
    "High Speed 500",
    "Pastel Portrait",
    "Vivid Slide",
    "Bleach Bypass",
];

const STOCKS: [Stock; 6] = [
    STANDARD,
    Stock {
        interimage: 0.35,
        grain: 0.3,
        halation: 0.45,
        warmth: -0.8,
        ..STANDARD
    },
    Stock {
        neg_gamma: [0.55, 0.56, 0.58],
        neg_toe: -1.6,
        neg_toe_soft: 0.45,
        interimage: 0.15,
        grain: 1.25,
        halation: 1.0,
        tint: -0.6,
        ..STANDARD
    },
    Stock {
        neg_gamma: [0.56, 0.57, 0.58],
        neg_toe_soft: 0.45,
        print_gamma: [1.85, 1.84, 1.82],
        print_toe_soft: 0.18,
        interimage: -0.12,
        grain: 0.5,
        halation: 0.5,
        warmth: 2.0,
        tint: 0.5,
        ..STANDARD
    },
    Stock {
        neg_gamma: [0.74, 0.75, 0.77],
        neg_toe: -1.4,
        neg_toe_soft: 0.25,
        neg_shoulder: 1.5,
        neg_shoulder_soft: 0.3,
        print_gamma: [1.9, 1.88, 1.86],
        print_range: 3.3,
        print_shoulder_soft: 0.25,
        interimage: 0.6,
        grain: 0.35,
        halation: 0.2,
        ..STANDARD
    },
    Stock {
        interimage: -0.15,
        grain: 0.8,
        halation: 0.4,
        silver: 0.85,
        ..STANDARD
    },
];

static PARAMS: &[ParamDesc] = &[
    ParamDesc {
        id: "stock",
        label: "Film Stock",
        hint: "The negative and print pairing: curve shape, colour separation, grain and halation.",
        group: "",
        kind: Kind::Choice {
            options: STOCK_NAMES,
            default: 0,
        },
    },
    ParamDesc {
        id: "exposure",
        label: "Exposure",
        hint: "Exposure of the negative in stops. Highlights roll off on the print's toe.",
        group: "Color",
        kind: Kind::Double {
            default: 0.0,
            min: -6.0,
            max: 6.0,
            display: (-3.0, 3.0),
        },
    },
    ParamDesc {
        id: "contrast",
        label: "Print Contrast",
        hint: "Scales the print's slope. 1 is the stock's own.",
        group: "Color",
        kind: Kind::Double {
            default: 1.0,
            min: 0.3,
            max: 2.5,
            display: (0.5, 1.6),
        },
    },
    ParamDesc {
        id: "saturation",
        label: "Color Separation",
        hint: "Scales the stock's colour separation (interimage effect). 1 is the stock's own.",
        group: "Color",
        kind: Kind::Double {
            default: 1.0,
            min: 0.0,
            max: 3.0,
            display: (0.0, 2.0),
        },
    },
    ParamDesc {
        id: "warmth",
        label: "Warmth",
        hint: "Printer lights toward warm (positive) or cool, in printer points.",
        group: "Color",
        kind: Kind::Double {
            default: 0.0,
            min: -24.0,
            max: 24.0,
            display: (-12.0, 12.0),
        },
    },
    ParamDesc {
        id: "tint",
        label: "Tint",
        hint: "Printer lights toward magenta (positive) or green, in printer points.",
        group: "Color",
        kind: Kind::Double {
            default: 0.0,
            min: -24.0,
            max: 24.0,
            display: (-12.0, 12.0),
        },
    },
    ParamDesc {
        id: "silver",
        label: "Silver Retention",
        hint: "Leaves silver in the print with the dye: denser blacks, harder contrast, less colour.",
        group: "Color",
        kind: Kind::Double {
            default: 0.0,
            min: 0.0,
            max: 1.0,
            display: (0.0, 1.0),
        },
    },
    ParamDesc {
        id: "halation_amount",
        label: "Amount",
        hint: "Strength of the halo around strong highlights. 1 is the stock's own.",
        group: "Halation",
        kind: Kind::Double {
            default: 1.0,
            min: 0.0,
            max: 6.0,
            display: (0.0, 3.0),
        },
    },
    ParamDesc {
        id: "halation_threshold",
        label: "Threshold",
        hint: "Brightness, in stops above mid grey, where light starts to halate.",
        group: "Halation",
        kind: Kind::Double {
            default: 2.0,
            min: -2.0,
            max: 8.0,
            display: (0.0, 5.0),
        },
    },
    ParamDesc {
        id: "halation_radius",
        label: "Radius",
        hint: "Size of the halo, in pixels of a 1080-line frame.",
        group: "Halation",
        kind: Kind::Double {
            default: 14.0,
            min: 0.0,
            max: 300.0,
            display: (0.0, 60.0),
        },
    },
    ParamDesc {
        id: "halation_color",
        label: "Color",
        hint: "Colour of the halo. Red-orange is the red layer re-exposed through the base.",
        group: "Halation",
        kind: Kind::Rgb {
            default: [1.0, 0.22, 0.04],
        },
    },
    ParamDesc {
        id: "grain_amount",
        label: "Amount",
        hint: "Grain strength. 1 is the stock's own.",
        group: "Grain",
        kind: Kind::Double {
            default: 1.0,
            min: 0.0,
            max: 6.0,
            display: (0.0, 3.0),
        },
    },
    ParamDesc {
        id: "grain_size",
        label: "Size",
        hint: "Grain clump size, in pixels of a 1080-line frame.",
        group: "Grain",
        kind: Kind::Double {
            default: 0.8,
            min: 0.0,
            max: 8.0,
            display: (0.0, 3.0),
        },
    },
    ParamDesc {
        id: "grain_color",
        label: "Color Grain",
        hint: "0 is grain shared by all layers (monochrome); 1 is independent grain per layer.",
        group: "Grain",
        kind: Kind::Double {
            default: 0.35,
            min: 0.0,
            max: 1.0,
            display: (0.0, 1.0),
        },
    },
    ParamDesc {
        id: "seed",
        label: "Seed",
        hint: "Changes the grain pattern without changing its character.",
        group: "Grain",
        kind: Kind::Int {
            default: 0,
            min: 0,
            max: 1_000_000,
        },
    },
    ParamDesc {
        id: "softness",
        label: "Softness",
        hint: "Lens and emulsion softness, in pixels of a 1080-line frame.",
        group: "Optics",
        kind: Kind::Double {
            default: 0.5,
            min: 0.0,
            max: 20.0,
            display: (0.0, 3.0),
        },
    },
];

/// The Film Print effect.
pub struct FilmPrint;

/// `s · ln(1 + e^(u/s))`: a straight line for large `u` that eases into 0, without overflow.
#[inline]
fn softplus(u: f32, s: f32) -> f32 {
    let z = u / s;
    if z > 20.0 {
        u
    } else if z < -20.0 {
        0.0
    } else {
        s * z.exp().ln_1p()
    }
}

/// Density curves of one look after the user's controls are applied.
struct Curves {
    neg_gamma: [f32; 3],
    neg_toe: f32,
    neg_toe_soft: f32,
    neg_shoulder: f32,
    neg_shoulder_soft: f32,
    print_gamma: [f32; 3],
    print_range: f32,
    print_toe_soft: f32,
    print_shoulder_soft: f32,
}

impl Curves {
    /// Negative density above base for layer `c` at `x = log10(E / 0.18)`.
    #[inline]
    fn negative(&self, c: usize, x: f32) -> f32 {
        self.neg_gamma[c]
            * (softplus(x - self.neg_toe, self.neg_toe_soft)
                - softplus(x - self.neg_shoulder, self.neg_shoulder_soft))
    }

    /// Print density above base for layer `c` at print log exposure `y`.
    #[inline]
    fn print(&self, c: usize, y: f32) -> f32 {
        let g = self.print_gamma[c];
        let top = self.print_range / g;
        g * (softplus(y, self.print_toe_soft) - softplus(y - top, self.print_shoulder_soft))
    }

    /// Print log exposure that gives density `d` on layer `c` (the print curve is increasing).
    fn print_inverse(&self, c: usize, d: f32) -> f32 {
        let (mut lo, mut hi) = (-10.0f32, 10.0 + self.print_range / self.print_gamma[c]);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if self.print(c, mid) < d {
                lo = mid
            } else {
                hi = mid
            }
        }
        0.5 * (lo + hi)
    }
}

impl Effect for FilmPrint {
    fn id(&self) -> &'static str {
        "film_print"
    }

    fn label(&self) -> &'static str {
        "Film Print"
    }

    fn description(&self) -> &'static str {
        "Digital picture through a colour negative onto print stock: density curves, halation, grain, printer lights."
    }

    fn params(&self) -> &'static [ParamDesc] {
        PARAMS
    }

    fn render_linear(&self, frame: &mut Frame, v: &Values, cx: &RenderCx) {
        let (w, h) = (frame.w, frame.h);
        if w == 0 || h == 0 {
            return;
        }
        let stock = STOCKS[v.choice("stock").min(STOCKS.len() - 1)];
        let scale = px_scale(h);
        let exposure = 2f32.powf(v.f("exposure"));
        let contrast = v.f("contrast");
        let curves = Curves {
            neg_gamma: stock.neg_gamma,
            neg_toe: stock.neg_toe,
            neg_toe_soft: stock.neg_toe_soft,
            neg_shoulder: stock.neg_shoulder,
            neg_shoulder_soft: stock.neg_shoulder_soft,
            print_gamma: stock.print_gamma.map(|g| g * contrast),
            print_range: stock.print_range,
            print_toe_soft: stock.print_toe_soft,
            print_shoulder_soft: stock.print_shoulder_soft,
        };

        let mut planes = frame.planes();

        // 1–2. Exposure and softness.
        planes.par_iter_mut().for_each(|p| {
            p.iter_mut().for_each(|c| *c = c.max(0.0) * exposure);
        });
        let soft = v.f("softness") * scale;
        for p in planes.iter_mut() {
            gaussian(p, w, h, soft);
        }

        // 3. Halation: blurred excess highlight light, added back tinted.
        let hal = v.f("halation_amount") * stock.halation;
        let radius = v.f("halation_radius") * scale;
        if hal > 0.0 && radius > 0.0 {
            let threshold = 0.18 * 2f32.powf(v.f("halation_threshold"));
            let [r, g, b] = &planes;
            let excess: Vec<f32> = r
                .par_iter()
                .zip(g.par_iter())
                .zip(b.par_iter())
                .map(|((r, g), b)| (luma(*r, *g, *b) - threshold).max(0.0))
                .collect();
            // A tight core and a wide skirt, as light scatters at more than one depth.
            let mut near = excess.clone();
            gaussian(&mut near, w, h, radius * 0.35);
            let mut far = excess;
            gaussian(&mut far, w, h, radius);
            let tint = v.rgb("halation_color");
            for (c, p) in planes.iter_mut().enumerate() {
                let k = hal * tint[c] * 1.6;
                p.par_iter_mut()
                    .zip(near.par_iter().zip(far.par_iter()))
                    .for_each(|(e, (n, f))| *e += k * (0.4 * n + 0.6 * f));
            }
        }

        // 4. Negative density per layer, relative to the density mid grey gets.
        let grey: [f32; 3] = std::array::from_fn(|c| curves.negative(c, 0.0));
        for (c, p) in planes.iter_mut().enumerate() {
            let gc = grey[c];
            p.par_iter_mut().for_each(|e| {
                let x = (e.max(1e-7) / 0.18).log10();
                *e = curves.negative(c, x) - gc;
            });
        }

        // 5. Grain in negative density.
        let grain = v.f("grain_amount") * stock.grain * 0.045;
        if grain > 0.0 {
            add_grain(
                &mut planes,
                w,
                h,
                grain,
                v.f("grain_size") * scale,
                v.f("grain_color"),
                v.int("seed"),
                cx.frame_index,
            );
        }

        // 6–9. Interimage separation, printing, silver, projection.
        let sep = (1.0 + stock.interimage) * v.f("saturation");
        let silver = (stock.silver + v.f("silver")).clamp(0.0, 1.0);
        let warmth = (stock.warmth + v.f("warmth")) * PRINTER_POINT;
        let tint = (stock.tint + v.f("tint")) * PRINTER_POINT;
        // Warmer: less red light so less cyan dye, more blue light so more yellow dye. Magenta:
        // more green light so more magenta dye.
        let offset = [-0.5 * warmth, tint, 0.5 * warmth];
        let aim: [f32; 3] =
            std::array::from_fn(|c| curves.print_inverse(c, GREY_DENSITY) + offset[c]);

        let [r, g, b] = &mut planes;
        r.par_iter_mut()
            .zip(g.par_iter_mut())
            .zip(b.par_iter_mut())
            .for_each(|((r, g), b)| {
                let d = [*r, *g, *b];
                let mean = (d[0] + d[1] + d[2]) / 3.0;
                let mut p = [0.0f32; 3];
                for c in 0..3 {
                    let dn = mean + sep * (d[c] - mean);
                    p[c] = curves.print(c, aim[c] - dn);
                }
                let mut out = p.map(|d| 10f32.powf(-d));
                if silver > 0.0 {
                    // Retained silver is neutral and follows the image's density: it pulls colour
                    // toward grey and deepens what is already dense. Measured around mid grey, so
                    // grey keeps its level while shadows sink and highlights open slightly.
                    let l = luma(out[0], out[1], out[2]).max(1e-6);
                    let extra = silver * 0.4 * (-l.log10() - GREY_DENSITY);
                    let k = 10f32.powf(-extra);
                    for o in &mut out {
                        *o = ((*o + silver * 0.55 * (l - *o)) * k).min(1.0);
                    }
                }
                [*r, *g, *b] = out;
            });

        frame.set_planes(&planes);
    }
}

/// Add correlated grain to three density planes: `amount` is the standard deviation in density,
/// `size` the clump size in pixels, `color` the share of independent per-layer grain.
#[allow(clippy::too_many_arguments)]
fn add_grain(
    planes: &mut [Vec<f32>; 3],
    w: usize,
    h: usize,
    amount: f32,
    size: f32,
    color: f32,
    seed: i32,
    frame: i64,
) {
    let n = w * h;
    let layer = |l: u32| -> Vec<f32> {
        let key = frame_key(seed as u32, frame, l);
        let mut p: Vec<f32> = (0..n)
            .into_par_iter()
            .map(|i| gauss(key, (i % w) as u32, (i / w) as u32))
            .collect();
        gaussian(&mut p, w, h, size);
        // Blurring white noise lowers its variance; bring each layer back to unit deviation so the
        // grain size does not change its strength.
        let mean = (ordered_sum(&p, |v| v as f64) / n as f64) as f32;
        let var = (ordered_sum(&p, |v| ((v - mean) as f64).powi(2)) / n as f64) as f32;
        let inv = if var > 1e-12 { 1.0 / var.sqrt() } else { 0.0 };
        p.par_iter_mut().for_each(|v| *v = (*v - mean) * inv);
        p
    };
    let noise = [layer(0), layer(1), layer(2)];
    let c = color.clamp(0.0, 1.0);
    let m = 1.0 - c;
    // The shared part is the mean of the three layers (deviation 1/√3, rescaled to 1). Its
    // correlation with each layer is 1/√3, so the mix's deviation is √(m² + c² + 2mc/√3).
    let norm = 1.0 / (m * m + c * c + 2.0 * m * c / 3f32.sqrt()).sqrt();
    let [nr, ng, nb] = &noise;
    for (ci, p) in planes.iter_mut().enumerate() {
        let own = &noise[ci];
        p.par_iter_mut().enumerate().for_each(|(i, d)| {
            let shared = (nr[i] + ng[i] + nb[i]) / 3f32.sqrt();
            let g = (m * shared + c * own[i]) * norm;
            // Grain reads most in the print's mid-tones; toward either end the print's own curve
            // and the eye's falloff hide it. `d` is density relative to mid grey.
            let weight = 0.35 + 0.65 * (-(*d * *d) / 0.5).exp();
            *d += amount * weight * g;
        });
    }
}

/// Sum of `f` over `p`, in parallel but in a fixed order, so the result is the same on every run
/// (a plain parallel float sum depends on how the work was split).
fn ordered_sum(p: &[f32], f: impl Fn(f32) -> f64 + Sync) -> f64 {
    let parts: Vec<f64> = p
        .par_chunks(4096)
        .map(|c| c.iter().map(|&v| f(v)).sum())
        .collect();
    parts.iter().sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transfer::Transfer;

    fn values(set: &[(&str, crate::Value)]) -> Values {
        let mut v = Values::new(FilmPrint.all_params().iter());
        v.set("input_transfer", crate::Value::Choice(0));
        for (id, val) in set {
            assert!(v.set(id, *val), "{id}");
        }
        v
    }

    fn render(f: &mut Frame, v: &Values) {
        FilmPrint.process(f, v, &RenderCx::at(3));
    }

    fn clean() -> Values {
        use crate::Value::Double;
        values(&[
            ("grain_amount", Double(0.0)),
            ("halation_amount", Double(0.0)),
            ("softness", Double(0.0)),
        ])
    }

    #[test]
    fn stock_tables_line_up() {
        assert_eq!(STOCK_NAMES.len(), STOCKS.len());
    }

    #[test]
    fn mid_grey_stays_neutral_grey_on_every_stock() {
        for (s, stock) in STOCKS.iter().enumerate() {
            let mut v = clean();
            v.set("stock", crate::Value::Choice(s));
            // Cancel the stock's deliberate printer-light bias: grey must then print neutral.
            v.set("warmth", crate::Value::Double(-stock.warmth as f64));
            v.set("tint", crate::Value::Double(-stock.tint as f64));
            let mut f = Frame::filled(8, 8, [0.18, 0.18, 0.18, 1.0]);
            render(&mut f, &v);
            let p = f.px[0];
            for c in 0..3 {
                assert!((p[c] - 0.18).abs() < 0.01, "stock {s} channel {c}: {p:?}");
            }
            assert!(
                (p[0] - p[1]).abs() < 0.004 && (p[1] - p[2]).abs() < 0.004,
                "stock {s} not neutral: {p:?}"
            );
        }
    }

    #[test]
    fn tone_curve_is_monotonic_and_rolls_off() {
        let v = clean();
        let mut last = -1.0f32;
        let mut f = Frame::filled(1, 1, [0.0; 4]);
        let mut outs = vec![];
        for i in 0..=40 {
            let e = 0.18 * 2f32.powf(i as f32 * 0.25 - 6.0);
            f.px[0] = [e, e, e, 1.0];
            render(&mut f, &v);
            let o = f.px[0][1];
            assert!(o >= last - 1e-6, "not monotonic at {e}: {o} < {last}");
            last = o;
            outs.push(o);
        }
        // Blacks stay above zero (print base + Dmax) and highlights stay below base white.
        assert!(outs[0] > 0.0 && outs[0] < 0.01);
        assert!(*outs.last().unwrap() <= 1.0);
    }

    #[test]
    fn warmth_warms_and_tint_adds_magenta() {
        let mut v = clean();
        v.set("warmth", crate::Value::Double(8.0));
        let mut f = Frame::filled(2, 2, [0.18, 0.18, 0.18, 1.0]);
        render(&mut f, &v);
        assert!(f.px[0][0] > f.px[0][2], "{:?}", f.px[0]);

        let mut v = clean();
        v.set("tint", crate::Value::Double(8.0));
        let mut f = Frame::filled(2, 2, [0.18, 0.18, 0.18, 1.0]);
        render(&mut f, &v);
        assert!(
            f.px[0][1] < f.px[0][0] && f.px[0][1] < f.px[0][2],
            "{:?}",
            f.px[0]
        );
    }

    #[test]
    fn halation_reddens_around_a_highlight_and_not_far_away() {
        use crate::Value::Double;
        let (w, h) = (101, 101);
        let base = values(&[
            ("grain_amount", Double(0.0)),
            ("softness", Double(0.0)),
            ("halation_radius", Double(6.0 * 1080.0 / 101.0)),
        ]);
        let mut f = Frame::filled(w, h, [0.02, 0.02, 0.02, 1.0]);
        for y in 48..53 {
            for x in 48..53 {
                f.px[y * w + x] = [8.0, 8.0, 8.0, 1.0];
            }
        }
        render(&mut f, &base);
        let ring = f.px[50 * w + 58];
        let corner = f.px[0];
        assert!(ring[0] > ring[2] * 1.3, "ring not red: {ring:?}");
        assert!(ring[0] > corner[0] * 1.5, "ring {ring:?} corner {corner:?}");
    }

    #[test]
    fn grain_changes_every_frame_and_repeats_per_frame() {
        let v = Values::new(FilmPrint.all_params().iter());
        let src = Frame::filled(64, 36, [0.4, 0.35, 0.3, 1.0]);
        let run = |i| {
            let mut f = src.clone();
            FilmPrint.process(&mut f, &v, &RenderCx::at(i));
            f
        };
        assert_eq!(run(5), run(5));
        assert_ne!(run(5), run(6));
    }

    #[test]
    fn look_matches_across_resolutions() {
        // Mean colour of a flat patch is the same at proxy and full size.
        let v = Values::new(FilmPrint.all_params().iter());
        let mean = |w: usize, h: usize| {
            let mut f = Frame::filled(w, h, [0.5, 0.3, 0.2, 1.0]);
            FilmPrint.process(&mut f, &v, &RenderCx::default());
            let n = f.px.len() as f32;
            let s =
                f.px.iter()
                    .fold([0.0f32; 3], |a, p| [a[0] + p[0], a[1] + p[1], a[2] + p[2]]);
            s.map(|c| c / n)
        };
        let (a, b) = (mean(96, 54), mean(384, 216));
        for c in 0..3 {
            assert!((a[c] - b[c]).abs() < 0.01, "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn hostile_input_neither_panics_nor_returns_nan() {
        let v = Values::new(FilmPrint.all_params().iter());
        for (w, h) in [(0, 0), (1, 1), (3, 1), (1, 5)] {
            let mut f = Frame::filled(w, h, [f32::NAN, f32::INFINITY, -5.0, 0.0]);
            FilmPrint.process(&mut f, &v, &RenderCx::default());
            assert!(f.px.iter().flatten().all(|c| c.is_finite()));
        }
        let mut v = Values::new(FilmPrint.all_params().iter());
        v.set("exposure", crate::Value::Double(f64::NAN));
        v.set("halation_radius", crate::Value::Double(1e9));
        let mut f = Frame::filled(16, 9, [1e30, 0.5, 0.0, 1.0]);
        FilmPrint.process(&mut f, &v, &RenderCx::default());
        assert!(f.px.iter().flatten().all(|c| c.is_finite()));
        let _ = Transfer::Linear;
    }
}
