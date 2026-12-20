//! ZoomEcho: echoes of the picture pouring out of (or into) a focus point.
//!
//! Two ways to make them, both a delay line for pictures:
//!
//! - **Feedback**: the output is fed back in. Every frame, the output from `delay` frames ago is
//!   zoomed, turned and shifted a little about the focus point, faded by the feedback, and
//!   combined with the live picture, so whatever moves leaves echoes that keep travelling outwards
//!   and fade, as with a camera pointed at its own monitor or a feedback delay in audio. The
//!   picture at a frame depends on everything before it; a render goes back until the feedback
//!   has faded below 1/512, and played forwards a cached state makes each frame one step.
//! - **Echo**: a set number of copies, each the input from `delay` frames further back, drawn a
//!   step larger (or smaller), turned and shifted, fainter each time, like the trails the digital
//!   video effects units of the early switchers left behind.
//!
//! A delay of 0 in Echo mode repeats the current frame, for nested copies with no lag.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Mutex;

use rayon::prelude::*;

use crate::chroma::{apply, hue_matrix};
use crate::frame::Frame;
use crate::meld::fingerprint;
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
/// Feedback never quite reaches 1, so echoes always fade and a render has a limit.
const MAX_FEEDBACK: f32 = 0.97;
/// Longest run of frames a feedback render goes back.
const MAX_CHAIN: i64 = 180;

const MODES: &[&str] = &["Feedback", "Echo"];
const FEEDBACK: usize = 0;
const ORDERS: &[&str] = &["Newest In Front", "Oldest In Front"];
const BLENDS: &[&str] = &["Lighten", "Screen", "Add", "Over", "Average"];
const LIGHTEN: usize = 0;
const SCREEN: usize = 1;
const ADD: usize = 2;
const OVER: usize = 3;
const AVERAGE: usize = 4;
const BACKGROUNDS: &[&str] = &["Black", "Transparent", "Original"];

const LOOK_NAMES: &[&str] = &[
    "Custom",
    "Feedback Bloom",
    "Feedback Spiral",
    "Feedback Tunnel",
    "Melting Trails",
    "Rainbow Feedback",
    "Light Burst",
    "Monitor Loop",
    "Slow Echo",
    "Echo Ripple",
    "Ghost Echo",
    "DVE Ripple",
    "Box Trails",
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
    choice(
        "mode",
        "Mode",
        "Feedback: the output is zoomed and fed back in every frame, so echoes pour out continuously and fade. Echo: a set number of separate copies of earlier frames.",
        G,
        MODES,
        FEEDBACK,
    ),
    int(
        "repeats",
        "Repeats",
        "Echo mode: how many copies are drawn besides the picture itself.",
        G,
        (6, 1, MAX_REPEATS),
    ),
    int(
        "delay",
        "Delay",
        "Frames between one echo and the next, like the time of an audio delay. Longer delays give separate, stepped echoes. In Echo mode 0 repeats the current frame.",
        G,
        (1, 0, MAX_DELAY),
    ),
    dbl(
        "feedback",
        "Feedback",
        "Strength of each echo relative to the one before. Higher values make echoes last longer.",
        G,
        (0.85, 0.0, 1.0),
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
        "The point echoes grow from or shrink towards, across the frame: 0 left, 1 right.",
        SPACE,
        (0.5, -1.0, 2.0),
        (0.0, 1.0),
    ),
    dbl(
        "focus_y",
        "Focus Y",
        "The point echoes grow from or shrink towards, down the frame: 0 top, 1 bottom.",
        SPACE,
        (0.5, -1.0, 2.0),
        (0.0, 1.0),
    ),
    dbl(
        "repeat_scale",
        "Zoom",
        "Each echo's size relative to the one before. Above 1 echoes pour out from the focus; below 1 they shrink into it. Feedback needs only a little (1.02 to 1.1).",
        SPACE,
        (1.04, 0.25, 4.0),
        (0.8, 1.3),
    ),
    dbl(
        "rotation",
        "Rotation",
        "Each echo turned this many degrees further than the one before. Positive is clockwise.",
        SPACE,
        (0.0, -180.0, 180.0),
        (-15.0, 15.0),
    ),
    dbl(
        "offset_x",
        "Offset X",
        "Each echo moved this far further sideways, in pixels of a 1080-line frame. Positive moves right.",
        SPACE,
        (0.0, -500.0, 500.0),
        (-50.0, 50.0),
    ),
    dbl(
        "offset_y",
        "Offset Y",
        "Each echo moved this far further up or down, in pixels of a 1080-line frame. Positive moves down.",
        SPACE,
        (0.0, -500.0, 500.0),
        (-50.0, 50.0),
    ),
    dbl(
        "picture_size",
        "Picture Size",
        "Size of the live picture about the focus point. Below 1 leaves room round it for the echoes.",
        SPACE,
        (1.0, 0.02, 4.0),
        (0.1, 1.5),
    ),
    choice(
        "order",
        "Order",
        "Which is drawn on top: the live picture (newest) or the echoes (oldest).",
        COMPOSITE,
        ORDERS,
        0,
    ),
    choice(
        "blend",
        "Blend",
        "How echoes and picture combine. Lighten: the brighter wins, so bright things leave trails. Screen and Add: echoes add light. Over: solid layers cover what is behind. Average: everything shows through, smeared.",
        COMPOSITE,
        BLENDS,
        LIGHTEN,
    ),
    dbl(
        "key",
        "Key Dark Areas",
        "Dark parts become see-through: of the live picture in Feedback mode (so echoes show through them), of the copies in Echo mode (so only bright things repeat). 0: off.",
        COMPOSITE,
        (0.0, 0.0, 1.0),
        (0.0, 1.0),
    ),
    choice(
        "background",
        "Background",
        "What shows where neither picture nor echo covers the frame.",
        COMPOSITE,
        BACKGROUNDS,
        0,
    ),
    dbl(
        "border",
        "Border",
        "A frame round the picture (and so round its echoes), in pixels of a 1080-line frame.",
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
        "Each echo's colours turned this many degrees round the colour wheel further than the one before.",
        COMPOSITE,
        (0.0, -180.0, 180.0),
        (-45.0, 45.0),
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
    // The defaults: bright things pour out from the focus and fade.
    Preset {
        name: "Feedback Bloom",
        values: &[],
    },
    Preset {
        name: "Feedback Spiral",
        values: &[
            d("feedback", 0.9),
            d("repeat_scale", 1.03),
            d("rotation", 3.0),
        ],
    },
    // Echoes shrinking into the focus, over the picture.
    Preset {
        name: "Feedback Tunnel",
        values: &[d("feedback", 0.9), d("repeat_scale", 0.93), c("order", 1)],
    },
    // Everything smears outwards, not only bright things.
    Preset {
        name: "Melting Trails",
        values: &[
            d("feedback", 0.8),
            d("repeat_scale", 1.02),
            c("blend", AVERAGE),
        ],
    },
    Preset {
        name: "Rainbow Feedback",
        values: &[
            d("feedback", 0.92),
            d("repeat_scale", 1.05),
            d("hue_step", 15.0),
        ],
    },
    // Only highlights feed back, adding light as they spread.
    Preset {
        name: "Light Burst",
        values: &[
            d("feedback", 0.75),
            d("repeat_scale", 1.06),
            c("blend", ADD),
            d("key", 0.5),
        ],
    },
    // A camera pointed at its own monitor: a shrunken picture inside ever larger copies of itself.
    Preset {
        name: "Monitor Loop",
        values: &[
            d("feedback", 0.95),
            d("picture_size", 0.8),
            d("repeat_scale", 1.12),
            d("rotation", 2.0),
            c("blend", OVER),
            d("border", 3.0),
        ],
    },
    // A long delay: separate echoes stepping outwards.
    Preset {
        name: "Slow Echo",
        values: &[i("delay", 4), d("feedback", 0.7), d("repeat_scale", 1.1)],
    },
    Preset {
        name: "Echo Ripple",
        values: &[
            c("mode", 1),
            i("delay", 3),
            d("feedback", 0.75),
            d("repeat_scale", 1.06),
        ],
    },
    // Same size and place: only time separates the copies.
    Preset {
        name: "Ghost Echo",
        values: &[
            c("mode", 1),
            i("repeats", 5),
            i("delay", 3),
            d("feedback", 0.7),
            d("repeat_scale", 1.0),
            c("blend", AVERAGE),
        ],
    },
    // The picture small at the focus, older copies rippling out behind it.
    Preset {
        name: "DVE Ripple",
        values: &[
            c("mode", 1),
            i("delay", 2),
            d("feedback", 0.8),
            d("picture_size", 0.4),
            d("repeat_scale", 1.3),
            c("blend", OVER),
        ],
    },
    // A shrunken, bordered picture leaving a diagonal trail.
    Preset {
        name: "Box Trails",
        values: &[
            c("mode", 1),
            i("delay", 2),
            d("feedback", 0.9),
            d("picture_size", 0.45),
            d("repeat_scale", 1.0),
            d("offset_x", -60.0),
            d("offset_y", -35.0),
            c("blend", OVER),
            d("border", 4.0),
        ],
    },
    // Nested copies of the current frame, no lag.
    Preset {
        name: "Infinite Mirror",
        values: &[
            c("mode", 1),
            i("repeats", 16),
            i("delay", 0),
            d("feedback", 1.0),
            d("repeat_scale", 0.85),
            c("order", 1),
            c("blend", OVER),
            d("border", 3.0),
        ],
    },
    // Copies of the current frame pushed outwards, brighter wins: a radial streak.
    Preset {
        name: "Zoom Burst",
        values: &[
            c("mode", 1),
            i("repeats", 12),
            i("delay", 0),
            d("repeat_scale", 1.03),
        ],
    },
];

/// The controls, read once per render.
struct Settings {
    feedback_mode: bool,
    repeats: i64,
    delay: i64,
    feedback: f32,
    mix: f32,
    /// Focus point in top-down pixels.
    focus: (f32, f32),
    size: f32,
    growth: f32,
    rotation: f32,
    /// Offset per echo in pixels of this frame.
    offset: (f32, f32),
    newest_in_front: bool,
    blend: usize,
    key: f32,
    background: usize,
    border: f32,
    border_colour: [f32; 3],
    hue_step: f32,
}

impl Settings {
    fn read(v: &Values, w: usize, h: usize) -> Self {
        let px = px_scale(h);
        let feedback_mode = v.choice("mode") == FEEDBACK;
        let feedback = v.f("feedback").clamp(0.0, 1.0);
        let delay = v.int("delay").clamp(0, MAX_DELAY) as i64;
        Self {
            feedback_mode,
            repeats: v.int("repeats").clamp(1, MAX_REPEATS) as i64,
            delay: if feedback_mode { delay.max(1) } else { delay },
            feedback: if feedback_mode {
                feedback.min(MAX_FEEDBACK)
            } else {
                feedback
            },
            mix: v.f("mix"),
            focus: (v.f("focus_x") * w as f32, v.f("focus_y") * h as f32),
            size: v.f("picture_size").max(1e-3),
            growth: v.f("repeat_scale").max(1e-3),
            rotation: v.f("rotation"),
            offset: (v.f("offset_x") * px, v.f("offset_y") * px),
            newest_in_front: v.choice("order") == 0,
            blend: v.choice("blend"),
            key: v.f("key"),
            background: v.choice("background"),
            border: v.f("border") * px,
            border_colour: v.rgb("border_colour"),
            hue_step: v.f("hue_step"),
        }
    }

    /// How many frames back a render reads.
    fn frames_back(&self) -> i64 {
        if self.feedback_mode {
            // Steps until an echo has faded below 1/512.
            let steps = if self.feedback < 0.002 {
                1
            } else {
                ((1.0f32 / 512.0).ln() / self.feedback.ln()).ceil() as i64
            };
            (steps * self.delay).clamp(1, MAX_CHAIN)
        } else {
            self.repeats * self.delay
        }
    }

    /// The `k`-th step of the turn, scale and shift about the focus point, with `base` the size of
    /// step 0.
    fn layer(&self, k: i64, base: f32, slot: usize, gain: f32, weight: f32) -> Layer {
        let kf = k as f32;
        let scale = (base * self.growth.powf(kf)).clamp(1e-4, 1e4);
        let (s, c) = (self.rotation * kf).to_radians().sin_cos();
        let hue = (self.hue_step * kf).rem_euclid(360.0);
        Layer {
            // The inverse of scale × rotation (clockwise on screen, y down).
            inv: [c / scale, s / scale, -s / scale, c / scale],
            centre: (
                self.focus.0 + self.offset.0 * kf,
                self.focus.1 + self.offset.1 * kf,
            ),
            focus: self.focus,
            scale,
            gain,
            weight,
            hue: (hue > 1e-3 && hue < 360.0 - 1e-3).then(|| hue_matrix(hue)),
            slot,
            keyed: false,
            border: true,
        }
    }
}

/// One layer, ready to draw.
struct Layer {
    /// Inverse of the layer's turn and scale: output offset from `centre` to source offset.
    inv: [f32; 4],
    /// Where the source's focus point lands in the output.
    centre: (f32, f32),
    /// Where the focus point is in the source.
    focus: (f32, f32),
    scale: f32,
    /// Strength for every blend but Average.
    gain: f32,
    /// Share for Average.
    weight: f32,
    hue: Option<[[f32; 3]; 3]>,
    /// Index into the render's frames.
    slot: usize,
    keyed: bool,
    border: bool,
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

/// Draw `layers` (back to front) of `frames` into `out`, which holds the original picture on entry
/// (for the Original background) and the composite, unmixed, on return.
fn composite(out: &mut Frame, layers: &[Layer], frames: &[&Frame], s: &Settings, bottom_up: bool) {
    let (w, h) = (out.w, out.h);
    out.px
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(row, line)| {
            // Top-down coordinate of this row's pixel centres.
            let y = if bottom_up {
                h as f32 - (row as f32 + 0.5)
            } else {
                row as f32 + 0.5
            };
            for (col, o) in line.iter_mut().enumerate() {
                let x = col as f32 + 0.5;
                let orig = *o;
                // Premultiplied colour and coverage.
                let (mut cp, mut a) = match s.background {
                    0 => ([0.0; 3], 1.0),
                    1 => ([0.0; 3], 0.0),
                    _ => (
                        [orig[0] * orig[3], orig[1] * orig[3], orig[2] * orig[3]],
                        orig[3],
                    ),
                };
                // Average: weighted sum and combined coverage of the layers.
                let (mut acc, mut wsum, mut cover_all) = ([0.0f32; 3], 0.0f32, 0.0f32);
                for l in layers {
                    let (dx, dy) = (x - l.centre.0, y - l.centre.1);
                    let sx = l.focus.0 + l.inv[0] * dx + l.inv[1] * dy;
                    let sy = l.focus.1 + l.inv[2] * dx + l.inv[3] * dy;
                    // Distance inside the layer's edge, in output pixels.
                    let inside = sx.min(w as f32 - sx).min(sy).min(h as f32 - sy) * l.scale;
                    let edge = (inside + 0.5).clamp(0.0, 1.0);
                    if edge <= 0.0 {
                        continue;
                    }
                    let p = sample(frames[l.slot], sx, sy, bottom_up);
                    let mut c = [p[0], p[1], p[2]];
                    if let Some(m) = &l.hue {
                        c = apply(m, c);
                    }
                    let mut cover = p[3].clamp(0.0, 1.0);
                    if l.keyed && s.key > 0.0 {
                        let e = luma(c[0], c[1], c[2]).max(0.0).powf(1.0 / 2.4);
                        cover *= ((e - s.key) / 0.1 + 0.5).clamp(0.0, 1.0);
                    }
                    if l.border && s.border > 0.0 {
                        let b = (s.border - inside + 0.5).clamp(0.0, 1.0);
                        for k in 0..3 {
                            c[k] += (s.border_colour[k] - c[k]) * b;
                        }
                        cover += (1.0 - cover) * b;
                    }
                    cover *= edge;
                    if s.blend == AVERAGE {
                        let wt = cover * l.weight;
                        for k in 0..3 {
                            acc[k] += c[k].max(0.0) * wt;
                        }
                        wsum += wt;
                        cover_all += cover * (1.0 - cover_all);
                        continue;
                    }
                    let al = cover * l.gain;
                    if al <= 0.0 {
                        continue;
                    }
                    for k in 0..3 {
                        let sc = c[k].max(0.0);
                        cp[k] = match s.blend {
                            OVER => sc * al + cp[k] * (1.0 - al),
                            SCREEN => cp[k] + sc * al * (1.0 - cp[k].clamp(0.0, 1.0)),
                            ADD => cp[k] + sc * al,
                            _ => cp[k].max(cp[k] * (1.0 - al) + sc * al),
                        };
                    }
                    a = al + a * (1.0 - al);
                }
                if s.blend == AVERAGE && wsum > 1e-6 {
                    for k in 0..3 {
                        cp[k] = acc[k] / wsum * cover_all + cp[k] * (1.0 - cover_all);
                    }
                    a = cover_all + a * (1.0 - cover_all);
                }
                *o = if a > 1e-6 {
                    [cp[0] / a, cp[1] / a, cp[2] / a, a]
                } else {
                    [0.0; 4]
                };
            }
        });
}

/// The feedback state at the end of the last render: recent outputs (unmixed), each with the
/// fingerprint of the input it was made from.
struct State {
    key: u64,
    ring: Vec<(i64, u64, Frame)>,
}

pub struct ZoomEcho {
    state: Mutex<Option<State>>,
}

pub static ZOOM_ECHO: ZoomEcho = ZoomEcho::new();

impl ZoomEcho {
    pub const fn new() -> Self {
        Self {
            state: Mutex::new(None),
        }
    }

    /// One feedback step: the live picture and the zoomed earlier output.
    fn step(input: &Frame, earlier: Option<&Frame>, s: &Settings, bottom_up: bool) -> Frame {
        let mut live = s.layer(0, s.size, 0, 1.0, 1.0);
        live.keyed = true;
        let mut layers = vec![live];
        let mut frames = vec![input];
        if let Some(e) = earlier {
            let mut echo = s.layer(1, 1.0, 1, s.feedback, {
                // Average: the echo's share of the result is the feedback.
                s.feedback / (1.0 - s.feedback).max(1e-3)
            });
            // The earlier output already carries its own border.
            echo.border = false;
            frames.push(e);
            if s.newest_in_front {
                layers.insert(0, echo);
            } else {
                layers.push(echo);
            }
        }
        let mut out = input.clone();
        composite(&mut out, &layers, &frames, s, bottom_up);
        out
    }

    fn render_feedback(
        &self,
        frame: &Frame,
        v: &Values,
        s: &Settings,
        t: i64,
        bottom_up: bool,
        src: &dyn FrameSource,
    ) -> Frame {
        let (w, h) = (frame.w, frame.h);
        let get = |i: i64| src.frame(i).filter(|f| f.w == w && f.h == h);
        let key = key(v);
        let d = s.delay;
        let trim = |ring: &mut Vec<(i64, u64, Frame)>, newest: i64| {
            ring.retain(|e| e.0 >= newest - d);
        };

        // Continue from the cached state if it ends just before this frame on the same input.
        let cached = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .filter(|st| st.key == key);
        let mut ring: Vec<(i64, u64, Frame)> = cached
            .and_then(|st| {
                let fp = st.ring.iter().find(|e| e.0 == t - 1)?.1;
                (fingerprint(&get(t - 1)?) == fp)
                    .then(|| st.ring.into_iter().filter(|e| e.0 < t).collect())
            })
            .unwrap_or_default();
        if ring.is_empty() {
            // Rebuild from far enough back for older echoes to have faded.
            for i in t - s.frames_back()..t {
                let Some(input) = get(i) else { continue };
                let earlier = ring.iter().find(|e| e.0 == i - d).map(|e| &e.2);
                let out = Self::step(&input, earlier, s, bottom_up);
                ring.push((i, fingerprint(&input), out));
                trim(&mut ring, i);
            }
        }
        let earlier = ring.iter().find(|e| e.0 == t - d).map(|e| &e.2);
        let out = Self::step(frame, earlier, s, bottom_up);
        ring.push((t, fingerprint(frame), out.clone()));
        trim(&mut ring, t);
        *self.state.lock().unwrap_or_else(|e| e.into_inner()) = Some(State { key, ring });
        out
    }

    fn render_echo(
        frame: &Frame,
        s: &Settings,
        t: i64,
        bottom_up: bool,
        src: &dyn FrameSource,
    ) -> Frame {
        let (w, h) = (frame.w, frame.h);
        // The frames the copies show. One that cannot be had (before the clip starts) repeats the
        // newer copy in front of it.
        let mut owned: Vec<Frame> = Vec::new();
        let mut slots = vec![0usize];
        let mut by_index: Vec<(i64, usize)> = Vec::new();
        for k in 1..=s.repeats {
            let prev = slots[k as usize - 1];
            let slot = if s.delay == 0 {
                0
            } else {
                let idx = t - k * s.delay;
                match by_index.iter().find(|e| e.0 == idx) {
                    Some(e) => e.1,
                    None => {
                        let slot = match src.frame(idx).filter(|f| f.w == w && f.h == h) {
                            Some(f) => {
                                owned.push(f);
                                owned.len()
                            }
                            None => prev,
                        };
                        by_index.push((idx, slot));
                        slot
                    }
                }
            };
            slots.push(slot);
        }
        let frames: Vec<&Frame> = std::iter::once(frame).chain(owned.iter()).collect();
        let mut layers: Vec<Layer> = (0..=s.repeats)
            .map(|k| {
                let gain = s.feedback.powf(k as f32);
                let mut l = s.layer(k, s.size, slots[k as usize], gain, gain);
                l.keyed = k > 0;
                l
            })
            .collect();
        // Back to front.
        if s.newest_in_front {
            layers.reverse();
        }
        let mut out = frame.clone();
        composite(&mut out, &layers, &frames, s, bottom_up);
        out
    }
}

impl Default for ZoomEcho {
    fn default() -> Self {
        Self::new()
    }
}

/// What the feedback state depends on: every control but the look and the mix.
fn key(v: &Values) -> u64 {
    let mut h = DefaultHasher::new();
    v.choice("input_transfer").hash(&mut h);
    for d in PARAMS.iter().filter(|d| d.id != "mix" && d.id != "look") {
        d.id.hash(&mut h);
        match d.kind {
            Kind::Double { .. } => v.f(d.id).to_bits().hash(&mut h),
            Kind::Int { .. } => v.int(d.id).hash(&mut h),
            Kind::Choice { .. } => v.choice(d.id).hash(&mut h),
            Kind::Rgb { .. } => v.rgb(d.id).map(f32::to_bits).hash(&mut h),
        }
    }
    h.finish()
}

impl Effect for ZoomEcho {
    fn id(&self) -> &'static str {
        "zoom_echo"
    }

    fn label(&self) -> &'static str {
        "Zoom Echo"
    }

    fn description(&self) -> &'static str {
        "Video feedback and echo: earlier frames zoomed about a focus point and fed back, so echoes pour out from it and fade."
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
        // The frame size only moves the focus, not how far back a render reads.
        Settings::read(values, 1920, 1080).frames_back() as u32
    }

    fn frames_kept_playing(&self, values: &Values) -> u32 {
        let s = Settings::read(values, 1920, 1080);
        if s.feedback_mode {
            // The cached state carries the rest; the previous frame confirms it still applies.
            1
        } else {
            s.frames_back() as u32
        }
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
        if frame.w == 0 || frame.h == 0 {
            return;
        }
        let s = Settings::read(v, frame.w, frame.h);
        if s.mix <= 0.0 {
            return;
        }
        let t = cx.frame_index;
        let out = if s.feedback_mode {
            self.render_feedback(frame, v, &s, t, cx.bottom_up, src)
        } else {
            Self::render_echo(frame, &s, t, cx.bottom_up, src)
        };
        let mix = s.mix;
        frame
            .px
            .par_iter_mut()
            .zip(out.px.par_iter())
            .for_each(|(o, r)| {
                for k in 0..4 {
                    o[k] += (r[k] - o[k]) * mix;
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
        let params = ZOOM_ECHO.all_params();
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
                let g = i as f32 / 10.0;
                Frame::filled(64, 36, [g, g, g, 1.0])
            })
            .collect())
    }

    /// Black frames, with a white square 4 px across at the centre of frame 0 only.
    fn flash() -> Seq {
        Seq((0..12)
            .map(|i| {
                let mut f = Frame::filled(64, 36, [0.0, 0.0, 0.0, 1.0]);
                if i == 0 {
                    for y in 16..20 {
                        for x in 30..34 {
                            f.px[y * 64 + x] = [1.0, 1.0, 1.0, 1.0];
                        }
                    }
                }
                f
            })
            .collect())
    }

    fn render_with(fx: &ZoomEcho, seq: &Seq, v: &Values, t: i64, bottom_up: bool) -> Frame {
        let mut f = seq.0[t as usize].clone();
        let cx = RenderCx {
            bottom_up,
            ..RenderCx::at(t)
        };
        fx.process_with(&mut f, v, &cx, seq);
        f
    }

    fn render(seq: &Seq, v: &Values, t: i64, bottom_up: bool) -> Frame {
        render_with(&ZoomEcho::new(), seq, v, t, bottom_up)
    }

    fn at(f: &Frame, x: usize, y_from_top: usize, bottom_up: bool) -> [f32; 4] {
        let row = if bottom_up {
            f.h - 1 - y_from_top
        } else {
            y_from_top
        };
        f.px[row * f.w + x]
    }

    const ECHO: (&str, Value) = ("mode", Value::Choice(1));

    #[test]
    fn feedback_echoes_travel_outwards_and_fade() {
        let seq = flash();
        let v = values(&[d("repeat_scale", 1.5), d("feedback", 0.8)]);
        // Three steps on, the square has grown 1.5³ ≈ 3.4 times: ±6.75 px about the centre.
        let f = render(&seq, &v, 3, false);
        let near = at(&f, 32 + 3, 18, false)[0];
        assert!((near - 0.512).abs() < 0.05, "{near}");
        assert!(at(&f, 32 + 12, 18, false)[0] < 1e-4);
        // Further on it has spread past that point and faded further.
        let later = at(&render(&seq, &v, 6, false), 32 + 12, 18, false)[0];
        assert!(later > 0.05 && later < near, "{later}");
    }

    #[test]
    fn feedback_delay_holds_echoes_back() {
        let seq = flash();
        let v = values(&[i("delay", 3), d("repeat_scale", 2.0)]);
        assert!(at(&render(&seq, &v, 2, false), 32 + 3, 18, false)[0] < 1e-4);
        assert!(at(&render(&seq, &v, 3, false), 32 + 3, 18, false)[0] > 0.5);
    }

    #[test]
    fn playing_forwards_matches_rendering_cold() {
        let seq = flash();
        let v = values(&[d("repeat_scale", 1.3), d("rotation", 7.0), i("delay", 2)]);
        let fx = ZoomEcho::new();
        let mut warm = Vec::new();
        for t in 0..10 {
            warm.push(render_with(&fx, &seq, &v, t, false));
        }
        for t in [4, 9] {
            let cold = render(&seq, &v, t, false);
            assert_eq!(cold, warm[t as usize], "frame {t}");
        }
    }

    #[test]
    fn feedback_reads_back_until_echoes_fade() {
        let v = values(&[]);
        // 0.85^39 < 1/512.
        assert_eq!(ZOOM_ECHO.frames_back(&v), 39);
        let v = values(&[i("delay", 3)]);
        assert_eq!(ZOOM_ECHO.frames_back(&v), 117);
        let v = values(&[d("feedback", 1.0), i("delay", 10)]);
        assert_eq!(ZOOM_ECHO.frames_back(&v), MAX_CHAIN as u32);
        let v = values(&[ECHO, i("delay", 2)]);
        assert_eq!(ZOOM_ECHO.frames_back(&v), 12);
        let v = values(&[ECHO, i("delay", 0)]);
        assert_eq!(ZOOM_ECHO.frames_back(&v), 0);
    }

    #[test]
    fn feedback_lighten_on_a_brightening_still_changes_nothing() {
        let seq = greys();
        let v = values(&[d("repeat_scale", 1.0)]);
        let f = render(&seq, &v, 9, false);
        assert!(
            f.px.iter()
                .all(|p| (p[0] - 0.9).abs() < 1e-4 && (p[3] - 1.0).abs() < 1e-5)
        );
    }

    #[test]
    fn average_smears_towards_the_past() {
        let seq = greys();
        let v = values(&[
            d("repeat_scale", 1.0),
            c("blend", AVERAGE),
            d("feedback", 0.5),
        ]);
        let f = render(&seq, &v, 10, false);
        // Half the new frame (1.0), half the last output (itself behind the frame before).
        let g = f.px[0][0];
        assert!(g < 0.95 && g > 0.85, "{g}");
    }

    #[test]
    fn echo_picture_sits_at_the_focus_and_older_frames_ripple_out() {
        let seq = greys();
        let v = values(&[
            ECHO,
            d("feedback", 1.0),
            i("delay", 2),
            d("picture_size", 0.4),
            d("repeat_scale", 1.3),
            c("blend", OVER),
        ]);
        let f = render(&seq, &v, 15, false);
        // Centre: the current frame.
        assert!((at(&f, 32, 18, false)[0] - 1.5).abs() < 1e-4);
        // Just outside the picture (0.4 of the frame) but inside the first copy (0.52): two frames back.
        assert!((at(&f, 32 + 15, 18, false)[0] - 1.3).abs() < 1e-4);
        assert!(at(&f, 1, 1, false)[0] < 1.3);
    }

    #[test]
    fn echo_same_size_copies_with_no_delay_change_nothing() {
        let seq = greys();
        let v = values(&[ECHO, i("delay", 0), d("repeat_scale", 1.0)]);
        let f = render(&seq, &v, 7, false);
        assert!(
            f.px.iter()
                .all(|p| (p[0] - 0.7).abs() < 1e-4 && (p[3] - 1.0).abs() < 1e-5)
        );
    }

    #[test]
    fn echo_missing_early_frames_fall_back_to_newer_ones() {
        let seq = greys();
        let v = values(&[
            ECHO,
            d("feedback", 1.0),
            i("delay", 3),
            d("picture_size", 0.4),
            d("repeat_scale", 1.3),
            c("blend", OVER),
        ]);
        let f = render(&seq, &v, 1, false);
        assert!(f.px.iter().all(|p| p.iter().all(|x| x.is_finite())));
        assert!((at(&f, 32 + 15, 18, false)[0] - 0.1).abs() < 1e-4);
    }

    #[test]
    fn placement_means_the_same_on_screen_whichever_way_rows_run() {
        let mut seq = flash();
        // Something off-centre to move about.
        for f in &mut seq.0 {
            let w = f.w;
            f.px[4 * w + 6] = [5.0, 5.0, 5.0, 1.0];
        }
        let flipped = Seq(seq
            .0
            .iter()
            .map(|f| {
                let mut g = f.clone();
                for y in 0..f.h {
                    g.px[(f.h - 1 - y) * f.w..(f.h - y) * f.w]
                        .copy_from_slice(&f.px[y * f.w..(y + 1) * f.w]);
                }
                g
            })
            .collect());
        for mode in [0, 1] {
            let v = values(&[
                c("mode", mode),
                d("focus_x", 0.3),
                d("focus_y", 0.2),
                d("offset_y", 40.0),
                d("rotation", 10.0),
                d("repeat_scale", 1.2),
            ]);
            let a = render(&seq, &v, 6, false);
            let b = render(&flipped, &v, 6, true);
            for y in 0..a.h {
                for x in 0..a.w {
                    let (p, q) = (at(&a, x, y, false), at(&b, x, y, true));
                    assert!(
                        (p[0] - q[0]).abs() < 1e-4,
                        "mode {mode} {x},{y}: {p:?} {q:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn transparent_background_leaves_alpha_open_outside_the_picture() {
        let seq = greys();
        let v = values(&[
            ECHO,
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
        let seq = flash();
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
            for (id, val) in ZOOM_ECHO.preset_values(p) {
                v.set(id, val);
            }
            assert!(ZOOM_ECHO.frames_back(&v) <= MAX_CHAIN as u32);
            let f = render(&seq, &v, 8, false);
            assert!(f.px.iter().flatten().all(|x| x.is_finite()), "{}", p.name);
        }
    }

    #[test]
    fn hostile_input_stays_finite() {
        let mut seq = greys();
        seq.0[5].px[3] = [f32::NAN, f32::INFINITY, -1e30, f32::NAN];
        for mode in [0, 1] {
            for blend in 0..BLENDS.len() {
                let v = values(&[
                    c("mode", mode),
                    c("blend", blend),
                    d("key", 0.3),
                    d("border", 5.0),
                    d("hue_step", 45.0),
                ]);
                let f = render(&seq, &v, 9, false);
                assert!(f.px.iter().flatten().all(|x| x.is_finite()));
            }
        }
    }
}
