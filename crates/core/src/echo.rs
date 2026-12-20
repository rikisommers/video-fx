//! ZoomEcho: delayed copies of the picture, scaled out from (or into) a focus point.
//!
//! The digital video effects units of the early switchers could shrink, move and spin the picture,
//! and leave the copies they had drawn behind as trails. This works like a tape delay for
//! pictures: each repeat is the input from `delay` frames further back, drawn a step larger (or
//! smaller), turned and shifted about a focus point, fainter by the feedback each time. With the
//! picture small and repeats growing, the newest image sits at the focus and older ones ripple
//! out from it; with repeats shrinking, they recede into a tunnel. A delay of 0 repeats the current
//! frame, for nested copies with no lag.

use std::collections::HashMap;

use rayon::prelude::*;

use crate::chroma::{apply, hue_matrix};
use crate::frame::Frame;
use crate::param::{Kind, ParamDesc, Values};
use crate::{Effect, FrameSource, Preset, RenderCx, Value, luma, px_scale};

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

const G: &str = "";
const SPACE: &str = "Placement";
const COMPOSITE: &str = "Composite";

const MAX_REPEATS: i32 = 16;
const MAX_DELAY: i32 = 10;

const ORDERS: &[&str] = &["Newest In Front", "Oldest In Front"];
const BLENDS: &[&str] = &["Over", "Screen", "Add", "Lighten"];
const BACKGROUNDS: &[&str] = &["Black", "Transparent", "Original"];

const LOOK_NAMES: &[&str] = &[
    "Custom",
    "Ripple Out",
    "Tunnel",
    "Spiral",
    "Box Trails",
    "Ghost Echo",
    "Rainbow Tunnel",
    "Light Trails",
    "Infinite Mirror",
    "Zoom Burst",
];

static PARAMS: &[ParamDesc] = &[
    choice(
        "look",
        "Look",
        "A starting point. Picking one sets the controls below except the focus point; then adjust from there.",
        G,
        LOOK_NAMES,
        0,
    ),
    int(
        "repeats",
        "Repeats",
        "How many copies are drawn besides the picture itself.",
        G,
        (6, 1, MAX_REPEATS),
    ),
    int(
        "delay",
        "Delay",
        "Frames between one copy and the next, like the time of an echo. 0: every copy is the current frame.",
        G,
        (2, 0, MAX_DELAY),
    ),
    dbl(
        "feedback",
        "Feedback",
        "Strength of each copy relative to the one before. 1: every copy at full strength; lower values fade them out.",
        G,
        (0.8, 0.0, 1.0),
        (0.0, 1.0),
    ),
    dbl(
        "mix",
        "Mix",
        "Blend with the original picture.",
        G,
        (1.0, 0.0, 1.0),
        (0.0, 1.0),
    ),
    dbl(
        "focus_x",
        "Focus X",
        "The point copies grow from or shrink towards, across the frame: 0 left, 1 right.",
        SPACE,
        (0.5, -1.0, 2.0),
        (0.0, 1.0),
    ),
    dbl(
        "focus_y",
        "Focus Y",
        "The point copies grow from or shrink towards, down the frame: 0 top, 1 bottom.",
        SPACE,
        (0.5, -1.0, 2.0),
        (0.0, 1.0),
    ),
    dbl(
        "picture_size",
        "Picture Size",
        "Size of the current picture about the focus point. Below 1 leaves room round it for the copies.",
        SPACE,
        (0.4, 0.02, 4.0),
        (0.1, 1.5),
    ),
    dbl(
        "repeat_scale",
        "Repeat Scale",
        "Each copy's size relative to the one before. Above 1 they grow out from the focus; below 1 they shrink into it.",
        SPACE,
        (1.3, 0.25, 4.0),
        (0.5, 2.0),
    ),
    dbl(
        "rotation",
        "Rotation",
        "Each copy turned this many degrees further than the one before. Positive is clockwise.",
        SPACE,
        (0.0, -180.0, 180.0),
        (-45.0, 45.0),
    ),
    dbl(
        "offset_x",
        "Offset X",
        "Each copy moved this far further sideways, in pixels of a 1080-line frame. Positive moves right.",
        SPACE,
        (0.0, -500.0, 500.0),
        (-100.0, 100.0),
    ),
    dbl(
        "offset_y",
        "Offset Y",
        "Each copy moved this far further up or down, in pixels of a 1080-line frame. Positive moves down.",
        SPACE,
        (0.0, -500.0, 500.0),
        (-100.0, 100.0),
    ),
    choice(
        "order",
        "Order",
        "Which copies are drawn on top: the newest (the picture in front, older copies behind it) or the oldest.",
        COMPOSITE,
        ORDERS,
        0,
    ),
    choice(
        "blend",
        "Blend",
        "How copies combine. Over: solid copies cover what is behind. Screen and Add: copies add light. Lighten: the brighter wins.",
        COMPOSITE,
        BLENDS,
        0,
    ),
    dbl(
        "key",
        "Key Dark Areas",
        "Parts of the copies darker than this are see-through, so only bright things repeat. 0: off.",
        COMPOSITE,
        (0.0, 0.0, 1.0),
        (0.0, 1.0),
    ),
    choice(
        "background",
        "Background",
        "What shows where no copy covers the frame.",
        COMPOSITE,
        BACKGROUNDS,
        0,
    ),
    dbl(
        "border",
        "Border",
        "A frame round every copy, in pixels of a 1080-line frame.",
        COMPOSITE,
        (0.0, 0.0, 60.0),
        (0.0, 20.0),
    ),
    ParamDesc {
        id: "border_colour",
        label: "Border Colour",
        hint: "Colour of the border.",
        group: COMPOSITE,
        kind: Kind::Rgb {
            default: [1.0, 1.0, 1.0],
        },
    },
    dbl(
        "hue_step",
        "Hue Step",
        "Each copy's colours turned this many degrees round the colour wheel further than the one before.",
        COMPOSITE,
        (0.0, -180.0, 180.0),
        (-90.0, 90.0),
    ),
];

/// The focus point depends on the shot, not the look.
const FOCUS: &[&str] = &["focus_x", "focus_y"];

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
    // The picture small at the focus, older copies rippling out behind it.
    Preset {
        name: "Ripple Out",
        values: &[],
    },
    // Older copies shrinking into the focus, in front.
    Preset {
        name: "Tunnel",
        values: &[
            i("repeats", 10),
            i("delay", 1),
            d("feedback", 0.92),
            d("picture_size", 1.0),
            d("repeat_scale", 0.8),
            c("order", 1),
        ],
    },
    Preset {
        name: "Spiral",
        values: &[
            i("repeats", 10),
            i("delay", 1),
            d("feedback", 0.9),
            d("picture_size", 0.45),
            d("repeat_scale", 1.2),
            d("rotation", 12.0),
        ],
    },
    // A shrunken, bordered picture leaving a diagonal trail.
    Preset {
        name: "Box Trails",
        values: &[
            d("feedback", 0.9),
            d("picture_size", 0.45),
            d("repeat_scale", 1.0),
            d("offset_x", -60.0),
            d("offset_y", -35.0),
            d("border", 4.0),
        ],
    },
    // Same size and place: only time separates the copies.
    Preset {
        name: "Ghost Echo",
        values: &[
            i("repeats", 5),
            i("delay", 3),
            d("feedback", 0.55),
            d("picture_size", 1.0),
            d("repeat_scale", 1.0),
            c("blend", 1),
            c("order", 0),
        ],
    },
    Preset {
        name: "Rainbow Tunnel",
        values: &[
            i("repeats", 12),
            i("delay", 1),
            d("feedback", 0.95),
            d("picture_size", 1.0),
            d("repeat_scale", 0.82),
            c("order", 1),
            d("hue_step", 30.0),
            d("border", 2.0),
        ],
    },
    // Only bright things repeat, growing outwards and adding light.
    Preset {
        name: "Light Trails",
        values: &[
            i("repeats", 8),
            i("delay", 1),
            d("feedback", 0.7),
            d("picture_size", 1.0),
            d("repeat_scale", 1.04),
            c("blend", 2),
            d("key", 0.55),
        ],
    },
    // Nested copies of the current frame, no lag.
    Preset {
        name: "Infinite Mirror",
        values: &[
            i("repeats", 16),
            i("delay", 0),
            d("feedback", 1.0),
            d("picture_size", 1.0),
            d("repeat_scale", 0.85),
            c("order", 1),
            d("border", 3.0),
        ],
    },
    // Copies of the current frame pushed outwards, brighter wins: a radial streak.
    Preset {
        name: "Zoom Burst",
        values: &[
            i("repeats", 12),
            i("delay", 0),
            d("feedback", 0.85),
            d("picture_size", 1.0),
            d("repeat_scale", 1.03),
            c("blend", 3),
        ],
    },
];

/// One copy, ready to draw.
struct Layer {
    /// Inverse of the copy's turn and scale: output offset from the focus to source offset.
    inv: [f32; 4],
    /// Where the source's focus point lands in the output.
    centre: (f32, f32),
    /// Where the focus point is in the source.
    focus: (f32, f32),
    scale: f32,
    gain: f32,
    hue: Option<[[f32; 3]; 3]>,
    /// Index into the render's frames.
    slot: usize,
    keyed: bool,
}

pub struct ZoomEcho;

impl ZoomEcho {
    fn repeats(v: &Values) -> i64 {
        v.int("repeats").clamp(1, MAX_REPEATS) as i64
    }
    fn delay(v: &Values) -> i64 {
        v.int("delay").clamp(0, MAX_DELAY) as i64
    }
}

/// Bilinear sample at continuous top-down coordinates `(x, y)`, edges repeated.
#[inline]
fn sample(f: &Frame, x: f32, y: f32, bottom_up: bool) -> [f32; 4] {
    let (w, h) = (f.w, f.h);
    let y = if bottom_up { h as f32 - y } else { y };
    let fx = (x - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = (y - 0.5).clamp(0.0, (h - 1) as f32);
    let (x0, y0) = (fx as usize, fy as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
    let (a, b) = (f.px[y0 * w + x0], f.px[y0 * w + x1]);
    let (c, d) = (f.px[y1 * w + x0], f.px[y1 * w + x1]);
    let mut o = [0.0; 4];
    for k in 0..4 {
        let top = a[k] + (b[k] - a[k]) * tx;
        let bot = c[k] + (d[k] - c[k]) * tx;
        o[k] = top + (bot - top) * ty;
    }
    o
}

impl Effect for ZoomEcho {
    fn id(&self) -> &'static str {
        "zoom_echo"
    }

    fn label(&self) -> &'static str {
        "Zoom Echo"
    }

    fn description(&self) -> &'static str {
        "Delayed copies of the picture scaled out from a focus point, like an echo: ripples, tunnels, spirals and box trails."
    }

    fn params(&self) -> &'static [ParamDesc] {
        PARAMS
    }

    fn presets(&self) -> &'static [Preset] {
        PRESETS
    }

    fn kept_by_looks(&self) -> &'static [&'static str] {
        FOCUS
    }

    fn frames_back(&self, values: &Values) -> u32 {
        (Self::repeats(values) * Self::delay(values)) as u32
    }

    fn frames_kept_playing(&self, values: &Values) -> u32 {
        self.frames_back(values)
    }

    fn render_linear(&self, frame: &mut Frame, values: &Values, cx: &RenderCx) {
        self.render_with_source(frame, values, cx, &crate::NoFrames);
    }

    fn render_with_source(
        &self,
        frame: &mut Frame,
        v: &Values,
        cx: &RenderCx,
        src: &dyn FrameSource,
    ) {
        let (w, h) = (frame.w, frame.h);
        if w == 0 || h == 0 {
            return;
        }
        let mix = v.f("mix");
        if mix <= 0.0 {
            return;
        }
        let n = Self::repeats(v);
        let delay = Self::delay(v);
        let t = cx.frame_index;
        let px = px_scale(h);

        // The frames the copies show. One that cannot be had (before the clip starts) repeats the
        // newer copy in front of it.
        let mut frames = vec![frame.clone()];
        let mut slots = vec![0usize];
        let mut by_index = HashMap::new();
        for k in 1..=n {
            let prev = slots[k as usize - 1];
            let slot = if delay == 0 {
                0
            } else {
                let idx = t - k * delay;
                *by_index.entry(idx).or_insert_with(|| {
                    match src.frame(idx).filter(|f| f.w == w && f.h == h) {
                        Some(f) => {
                            frames.push(f);
                            frames.len() - 1
                        }
                        None => prev,
                    }
                })
            };
            slots.push(slot);
        }

        let focus = (v.f("focus_x") * w as f32, v.f("focus_y") * h as f32);
        let size = v.f("picture_size").max(1e-3);
        let growth = v.f("repeat_scale").max(1e-3);
        let rotation = v.f("rotation");
        let offset = (v.f("offset_x") * px, v.f("offset_y") * px);
        let feedback = v.f("feedback").clamp(0.0, 1.0);
        let hue_step = v.f("hue_step");
        let layers: Vec<Layer> = (0..=n)
            .map(|k| {
                let kf = k as f32;
                let scale = (size * growth.powf(kf)).clamp(1e-4, 1e4);
                let (s, c) = (rotation * kf).to_radians().sin_cos();
                let hue = (hue_step * kf).rem_euclid(360.0);
                Layer {
                    // The inverse of scale × rotation (clockwise on screen, y down).
                    inv: [c / scale, s / scale, -s / scale, c / scale],
                    centre: (focus.0 + offset.0 * kf, focus.1 + offset.1 * kf),
                    focus,
                    scale,
                    gain: feedback.powf(kf),
                    hue: (hue > 1e-3 && hue < 360.0 - 1e-3).then(|| hue_matrix(hue)),
                    slot: slots[k as usize],
                    keyed: k > 0,
                }
            })
            .collect();
        // Back to front.
        let order: Vec<&Layer> = if v.choice("order") == 0 {
            layers.iter().rev().collect()
        } else {
            layers.iter().collect()
        };

        let blend = v.choice("blend");
        let background = v.choice("background");
        let key = v.f("key");
        let border = v.f("border") * px;
        let border_colour = v.rgb("border_colour");
        let bottom_up = cx.bottom_up;
        let frames = &frames;

        frame
            .px
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(row, out)| {
                // Top-down coordinate of this row's pixel centres.
                let y = if bottom_up {
                    h as f32 - (row as f32 + 0.5)
                } else {
                    row as f32 + 0.5
                };
                for (col, o) in out.iter_mut().enumerate() {
                    let x = col as f32 + 0.5;
                    let orig = *o;
                    // Premultiplied colour and coverage.
                    let (mut col_p, mut a) = match background {
                        0 => ([0.0; 3], 1.0),
                        1 => ([0.0; 3], 0.0),
                        _ => (
                            [orig[0] * orig[3], orig[1] * orig[3], orig[2] * orig[3]],
                            orig[3],
                        ),
                    };
                    for l in &order {
                        let (dx, dy) = (x - l.centre.0, y - l.centre.1);
                        let sx = l.focus.0 + l.inv[0] * dx + l.inv[1] * dy;
                        let sy = l.focus.1 + l.inv[2] * dx + l.inv[3] * dy;
                        // Distance inside the copy's edge, in output pixels.
                        let inside = sx.min(w as f32 - sx).min(sy).min(h as f32 - sy) * l.scale;
                        let edge = (inside + 0.5).clamp(0.0, 1.0);
                        if edge <= 0.0 || l.gain <= 0.0 {
                            continue;
                        }
                        let p = sample(&frames[l.slot], sx, sy, bottom_up);
                        let mut s = [p[0], p[1], p[2]];
                        if let Some(m) = &l.hue {
                            s = apply(m, s);
                        }
                        let mut cover = p[3].clamp(0.0, 1.0);
                        if l.keyed && key > 0.0 {
                            let e = luma(s[0], s[1], s[2]).max(0.0).powf(1.0 / 2.4);
                            cover *= ((e - key) / 0.1 + 0.5).clamp(0.0, 1.0);
                        }
                        if border > 0.0 {
                            let b = (border - inside + 0.5).clamp(0.0, 1.0);
                            for k in 0..3 {
                                s[k] += (border_colour[k] - s[k]) * b;
                            }
                            cover += (1.0 - cover) * b;
                        }
                        let al = cover * edge * l.gain;
                        if al <= 0.0 {
                            continue;
                        }
                        for k in 0..3 {
                            let sc = s[k].max(0.0);
                            col_p[k] = match blend {
                                0 => sc * al + col_p[k] * (1.0 - al),
                                1 => col_p[k] + sc * al * (1.0 - col_p[k].clamp(0.0, 1.0)),
                                2 => col_p[k] + sc * al,
                                _ => col_p[k].max(col_p[k] * (1.0 - al) + sc * al),
                            };
                        }
                        a = al + a * (1.0 - al);
                    }
                    let res = if a > 1e-6 {
                        [col_p[0] / a, col_p[1] / a, col_p[2] / a, a]
                    } else {
                        [0.0; 4]
                    };
                    for k in 0..4 {
                        o[k] = orig[k] + (res[k] - orig[k]) * mix;
                    }
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Seq(Vec<Frame>);

    impl FrameSource for Seq {
        fn frame(&self, i: i64) -> Option<Frame> {
            usize::try_from(i).ok().and_then(|i| self.0.get(i)).cloned()
        }
    }

    fn values(set: &[(&str, Value)]) -> Values {
        let params = ZoomEcho.all_params();
        let mut v = Values::new(params.iter());
        v.set("input_transfer", Value::Choice(0));
        for (id, val) in set {
            assert!(v.set(id, *val), "{id}");
        }
        v
    }

    /// Frame `i` is a flat grey of brightness `i / 10`.
    fn greys() -> Seq {
        Seq((0..20)
            .map(|i| {
                Frame::filled(
                    64,
                    36,
                    [i as f32 / 10.0, i as f32 / 10.0, i as f32 / 10.0, 1.0],
                )
            })
            .collect())
    }

    fn render(seq: &Seq, v: &Values, t: i64, bottom_up: bool) -> Frame {
        let mut f = seq.0[t as usize].clone();
        let cx = RenderCx {
            bottom_up,
            ..RenderCx::at(t)
        };
        ZoomEcho.process_with(&mut f, v, &cx, seq);
        f
    }

    fn at(f: &Frame, x: usize, y_from_top: usize, bottom_up: bool) -> [f32; 4] {
        let row = if bottom_up {
            f.h - 1 - y_from_top
        } else {
            y_from_top
        };
        f.px[row * f.w + x]
    }

    #[test]
    fn the_picture_sits_at_the_focus_and_older_frames_ripple_out() {
        let seq = greys();
        let v = values(&[d("feedback", 1.0), i("delay", 2)]);
        let f = render(&seq, &v, 15, false);
        // Centre: the current frame.
        assert!((at(&f, 32, 18, false)[0] - 1.5).abs() < 1e-4);
        // Just outside the picture (0.4 of the frame) but inside the first copy (0.52): two frames back.
        assert!(
            (at(&f, 32 + 15, 18, false)[0] - 1.3).abs() < 1e-4,
            "{:?}",
            at(&f, 47, 18, false)
        );
        // Near the corner: an older copy still.
        assert!(at(&f, 1, 1, false)[0] < 1.3);
    }

    #[test]
    fn delay_reads_the_right_frames_back() {
        let v = values(&[]);
        assert_eq!(ZoomEcho.frames_back(&v), 12);
        let v = values(&[i("delay", 0)]);
        assert_eq!(ZoomEcho.frames_back(&v), 0);
    }

    #[test]
    fn same_size_copies_with_no_delay_change_nothing() {
        let seq = greys();
        let v = values(&[
            i("delay", 0),
            d("picture_size", 1.0),
            d("repeat_scale", 1.0),
        ]);
        let f = render(&seq, &v, 7, false);
        assert!(
            f.px.iter()
                .all(|p| (p[0] - 0.7).abs() < 1e-4 && (p[3] - 1.0).abs() < 1e-5)
        );
    }

    #[test]
    fn missing_early_frames_fall_back_to_newer_ones() {
        let seq = greys();
        let v = values(&[d("feedback", 1.0), i("delay", 3)]);
        let f = render(&seq, &v, 1, false);
        assert!(f.px.iter().all(|p| p.iter().all(|x| x.is_finite())));
        // Every copy is frame 1, so the frame is one flat grey except outside the largest copy.
        assert!((at(&f, 32 + 15, 18, false)[0] - 0.1).abs() < 1e-4);
    }

    #[test]
    fn focus_and_offset_mean_the_same_on_screen_whichever_way_rows_run() {
        let mut seq = greys();
        // A bright spot near the top left of every frame (top-down rows).
        for (k, f) in seq.0.iter_mut().enumerate() {
            let w = f.w;
            f.px[4 * w + 6] = [5.0, 5.0, 5.0, 1.0];
            let _ = k;
        }
        let flipped = Seq(seq
            .0
            .iter()
            .map(|f| {
                let mut g = f.clone();
                for y in 0..f.h {
                    let src = &f.px[y * f.w..(y + 1) * f.w];
                    g.px[(f.h - 1 - y) * f.w..(f.h - y) * f.w].copy_from_slice(src);
                }
                g
            })
            .collect());
        let v = values(&[
            d("focus_x", 0.3),
            d("focus_y", 0.2),
            d("offset_y", 40.0),
            d("rotation", 10.0),
        ]);
        let a = render(&seq, &v, 12, false);
        let b = render(&flipped, &v, 12, true);
        for y in 0..a.h {
            for x in 0..a.w {
                let (p, q) = (at(&a, x, y, false), at(&b, x, y, true));
                assert!((p[0] - q[0]).abs() < 1e-4, "{x},{y}: {p:?} {q:?}");
            }
        }
    }

    #[test]
    fn transparent_background_leaves_alpha_open_outside_the_copies() {
        let seq = greys();
        let v = values(&[
            c("background", 1),
            i("repeats", 1),
            d("repeat_scale", 1.0),
            d("picture_size", 0.5),
        ]);
        let f = render(&seq, &v, 10, false);
        assert!(at(&f, 1, 1, false)[3] < 1e-5);
        assert!((at(&f, 32, 18, false)[3] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn looks_line_up_with_the_menu_and_stay_finite() {
        assert_eq!(LOOK_NAMES.len(), PRESETS.len() + 1);
        let seq = greys();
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
            for (id, val) in ZoomEcho.preset_values(p) {
                v.set(id, val);
            }
            assert!(ZoomEcho.frames_back(&v) <= 160);
            let f = render(&seq, &v, 19, false);
            assert!(f.px.iter().flatten().all(|x| x.is_finite()), "{}", p.name);
        }
    }

    #[test]
    fn hostile_input_stays_finite() {
        let mut seq = greys();
        seq.0[5].px[3] = [f32::NAN, f32::INFINITY, -1e30, f32::NAN];
        let v = values(&[
            c("blend", 1),
            d("key", 0.3),
            d("border", 5.0),
            d("hue_step", 45.0),
        ]);
        let f = render(&seq, &v, 9, false);
        assert!(f.px.iter().flatten().all(|x| x.is_finite()));
    }
}
