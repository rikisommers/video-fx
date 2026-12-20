//! DigitalMeld: what a video decoder shows when a keyframe goes missing.
//!
//! A compressed stream mostly stores frames as *predictions*: for every block of the new frame, a
//! motion vector saying where in the previous picture it came from, plus a residual correcting
//! what the vector got wrong. Remove the keyframe at a cut and the new shot's vectors go on moving
//! the old shot's pixels around; keep a frame's vectors and repeat them and the picture pours in
//! one direction ("echo").
//!
//! This models that directly rather than corrupting a real stream: block-matching motion
//! estimation between consecutive frames (as an encoder does), motion compensation of the melded
//! picture with those vectors, and a controllable share of the residual. From a start frame `a`,
//! the reference is the clean frame `a − 1`; every later frame is predicted from the melded one
//! before it.
//!
//! The picture at frame `t` depends on every frame since the start, so a render reads those frames
//! from the host. Played forwards, a small cache of the last state makes each frame one step.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Mutex;

use rayon::prelude::*;

use crate::frame::Frame;
use crate::noise::{frame_key, uniform};
use crate::param::{Kind, ParamDesc, Values};
use crate::{Effect, FrameSource, Preset, RenderCx, Value, luma, px_scale};

/// Longest run of melded frames, so a render never reads more than this many frames back.
const MAX_CHAIN: i64 = 240;
/// Cached states kept (each holds two frames).
const CACHE_SLOTS: usize = 4;

const TRIGGERS: &[&str] = &["Scene Cuts", "Interval", "From Frame"];
const BLOCK_NAMES: &[&str] = &["8", "16", "32", "64"];
const BLOCK_SIZES: [f32; 4] = [8.0, 16.0, 32.0, 64.0];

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
const MOTION: &str = "Motion";
const DETAIL: &str = "Detail";
const GLITCH: &str = "Glitch";

/// Option 0 keeps whatever the controls are set to.
const LOOK_NAMES: &[&str] = &[
    "Custom",
    "Clean Break",
    "Pour",
    "Sink",
    "Ghost Trails",
    "Sideways Drift",
    "Colour Bleed",
    "Pulse",
    "Block Storm",
    "Frozen Tiles",
    "Slow Heal",
    "Overdrive",
];

/// Controls a look leaves alone: when the meld starts depends on the footage.
const TIMING: &[&str] = &[
    "trigger",
    "cut_sensitivity",
    "interval",
    "start_frame",
    "duration",
];

static PARAMS: &[ParamDesc] = &[
    choice(
        "look",
        "Look",
        "A starting point. Picking one sets the controls below except when the meld starts; then adjust from there.",
        G,
        LOOK_NAMES,
        0,
    ),
    choice(
        "trigger",
        "Start",
        "When the meld starts. Scene Cuts: at each cut the old shot is pushed around by the new shot's motion. Interval: every few frames. From Frame: once, at a chosen frame.",
        G,
        TRIGGERS,
        0,
    ),
    dbl(
        "cut_sensitivity",
        "Cut Sensitivity",
        "How readily a change between two frames counts as a cut. Higher finds softer cuts.",
        G,
        (0.5, 0.0, 1.0),
        (0.0, 1.0),
    ),
    int(
        "interval",
        "Interval",
        "Frames between starts, for Interval.",
        G,
        (48, 2, 240),
    ),
    int(
        "start_frame",
        "Start Frame",
        "Timeline frame the meld starts on, for From Frame.",
        G,
        (0, -1_000_000, 1_000_000),
    ),
    int(
        "duration",
        "Duration",
        "Frames until a clean picture returns. 0: until the next start (at most 240).",
        G,
        (0, 0, 240),
    ),
    dbl(
        "mix",
        "Mix",
        "Blend with the clean picture.",
        G,
        (1.0, 0.0, 1.0),
        (0.0, 1.0),
    ),
    choice(
        "block_size",
        "Block Size",
        "Size of the blocks that move together, in pixels of a 1080-line frame.",
        MOTION,
        BLOCK_NAMES,
        1,
    ),
    dbl(
        "search",
        "Search Range",
        "How far the motion search looks between frames, in pixels of a 1080-line frame. Fast motion needs more.",
        MOTION,
        (24.0, 2.0, 96.0),
        (4.0, 64.0),
    ),
    dbl(
        "motion_scale",
        "Motion Scale",
        "Multiplies the motion. Above 1 the old picture streaks further every frame; 0 freezes it.",
        MOTION,
        (1.0, 0.0, 4.0),
        (0.0, 3.0),
    ),
    dbl(
        "echo",
        "Echo Motion",
        "Repeats the motion of the start frame on every frame instead of following the footage, so the picture keeps pouring the same way.",
        MOTION,
        (0.0, 0.0, 1.0),
        (0.0, 1.0),
    ),
    dbl(
        "drift_x",
        "Drift X",
        "Pushes the old picture sideways every frame, in pixels of a 1080-line frame. Positive moves it right.",
        MOTION,
        (0.0, -32.0, 32.0),
        (-8.0, 8.0),
    ),
    dbl(
        "drift_y",
        "Drift Y",
        "Pushes the old picture up or down every frame, in pixels of a 1080-line frame. Positive moves it down.",
        MOTION,
        (0.0, -32.0, 32.0),
        (-8.0, 8.0),
    ),
    dbl(
        "colour_smear",
        "Colour Smear",
        "Colour travels further than brightness, so it slides off the shapes it belongs to.",
        MOTION,
        (0.0, 0.0, 3.0),
        (0.0, 2.0),
    ),
    dbl(
        "residual",
        "Residual",
        "How much of each new frame's own detail gets through. 0: only motion moves the old picture. 1: the new shot rebuilds and only the errors remain.",
        DETAIL,
        (0.0, 0.0, 1.0),
        (0.0, 1.0),
    ),
    dbl(
        "blockiness",
        "Blockiness",
        "Detail that gets through arrives as flat colour per block, as a starved encoder sends it.",
        DETAIL,
        (0.5, 0.0, 1.0),
        (0.0, 1.0),
    ),
    dbl(
        "recovery",
        "Recovery",
        "Heals towards the clean picture a little every frame.",
        DETAIL,
        (0.0, 0.0, 1.0),
        (0.0, 0.5),
    ),
    dbl(
        "refresh_still",
        "Refresh Still Areas",
        "Parts of the new shot that do not move come through clean, so only motion smears.",
        DETAIL,
        (0.0, 0.0, 1.0),
        (0.0, 1.0),
    ),
    dbl(
        "block_errors",
        "Block Errors",
        "Blocks that take a wrong motion vector, different every frame.",
        GLITCH,
        (0.0, 0.0, 1.0),
        (0.0, 1.0),
    ),
    dbl(
        "crush",
        "Crush",
        "Detail that gets through (see Residual) is rounded to coarse steps: faint changes never arrive, strong ones arrive as bands.",
        GLITCH,
        (0.0, 0.0, 1.0),
        (0.0, 1.0),
    ),
    dbl(
        "stuck",
        "Stuck Blocks",
        "Blocks that freeze at the start of each meld and never update.",
        GLITCH,
        (0.0, 0.0, 1.0),
        (0.0, 1.0),
    ),
    int(
        "seed",
        "Seed",
        "Changes the pattern of block errors and stuck blocks.",
        GLITCH,
        (0, 0, 9999),
    ),
];

const fn d(id: &'static str, v: f64) -> (&'static str, Value) {
    (id, Value::Double(v))
}
const fn c(id: &'static str, i: usize) -> (&'static str, Value) {
    (id, Value::Choice(i))
}

/// The looks, in `LOOK_NAMES` order after "Custom". Each lists what it changes from the defaults;
/// none sets when the meld starts except Pulse, which is about timing.
static PRESETS: &[Preset] = &[
    // The textbook meld: the old picture dragged by the new motion, nothing else.
    Preset {
        name: "Clean Break",
        values: &[d("blockiness", 0.5)],
    },
    // The first frame's motion repeated, so the picture keeps flowing one way.
    Preset {
        name: "Pour",
        values: &[d("echo", 1.0), d("motion_scale", 1.4), d("search", 32.0)],
    },
    // Some new detail seeps in as blocks while the old picture sags.
    Preset {
        name: "Sink",
        values: &[
            d("motion_scale", 1.2),
            d("residual", 0.15),
            d("blockiness", 0.85),
            d("recovery", 0.02),
            d("colour_smear", 0.4),
        ],
    },
    // The new shot comes through with the old one still faintly over it.
    Preset {
        name: "Ghost Trails",
        values: &[d("residual", 0.5), d("blockiness", 0.0)],
    },
    // The old picture slides off sideways while the motion keeps tearing at it.
    Preset {
        name: "Sideways Drift",
        values: &[d("drift_x", 10.0), d("echo", 0.3), d("residual", 0.05)],
    },
    // Colour peels away from the shapes.
    Preset {
        name: "Colour Bleed",
        values: &[
            d("colour_smear", 1.5),
            d("residual", 0.3),
            d("blockiness", 0.1),
            d("recovery", 0.02),
        ],
    },
    // Short melds at a steady beat: two a second at 24 fps.
    Preset {
        name: "Pulse",
        values: &[
            c("trigger", 1),
            ("interval", Value::Int(12)),
            ("duration", Value::Int(8)),
            d("motion_scale", 1.5),
            d("residual", 0.1),
        ],
    },
    // Big blocks, wrong vectors, crushed detail.
    Preset {
        name: "Block Storm",
        values: &[
            c("block_size", 2),
            d("search", 48.0),
            d("residual", 0.35),
            d("blockiness", 1.0),
            d("crush", 0.5),
            d("block_errors", 0.4),
        ],
    },
    // A scatter of blocks stays frozen while the rest moves on.
    Preset {
        name: "Frozen Tiles",
        values: &[
            c("block_size", 2),
            d("residual", 0.45),
            d("blockiness", 0.3),
            d("stuck", 0.5),
        ],
    },
    // A meld that gives way to the new shot over a few seconds.
    Preset {
        name: "Slow Heal",
        values: &[
            d("residual", 0.08),
            d("blockiness", 0.7),
            d("recovery", 0.03),
            d("crush", 0.2),
        ],
    },
    // Everything pushed: fine blocks, long smears, repeated motion, colour adrift.
    Preset {
        name: "Overdrive",
        values: &[
            c("block_size", 0),
            d("search", 40.0),
            d("motion_scale", 2.5),
            d("echo", 0.7),
            d("colour_smear", 0.8),
            d("block_errors", 0.15),
        ],
    },
];

/// The controls, read once per render.
struct Settings {
    trigger: usize,
    cut_threshold: f32,
    interval: i64,
    start: i64,
    /// Frames a meld lasts (already capped at `MAX_CHAIN`).
    duration: i64,
    block_1080: f32,
    search_1080: f32,
    motion_scale: f32,
    echo: f32,
    drift: (f32, f32),
    colour_smear: f32,
    residual: f32,
    blockiness: f32,
    recovery: f32,
    refresh_still: f32,
    crush: f32,
    stuck: f32,
    errors: f32,
    seed: u32,
    mix: f32,
}

impl Settings {
    fn read(v: &Values) -> Self {
        let duration = match v.int("duration") as i64 {
            0 => MAX_CHAIN,
            d => d.min(MAX_CHAIN),
        };
        let sens = v.f("cut_sensitivity").clamp(0.0, 1.0);
        Self {
            trigger: v.choice("trigger"),
            // Mean change of gamma-encoded R'G'B' between frames: within a shot it stays under
            // about 0.05; across a cut it is usually 0.1 or more.
            cut_threshold: 0.02 + 0.25 * (1.0 - sens).powi(2),
            interval: (v.int("interval") as i64).max(1),
            start: v.int("start_frame") as i64,
            duration,
            block_1080: BLOCK_SIZES[v.choice("block_size").min(BLOCK_SIZES.len() - 1)],
            search_1080: v.f("search"),
            motion_scale: v.f("motion_scale"),
            echo: v.f("echo"),
            drift: (v.f("drift_x"), v.f("drift_y")),
            colour_smear: v.f("colour_smear"),
            residual: v.f("residual"),
            blockiness: v.f("blockiness"),
            recovery: v.f("recovery"),
            refresh_still: v.f("refresh_still"),
            crush: v.f("crush"),
            stuck: v.f("stuck"),
            errors: v.f("block_errors"),
            seed: v.int("seed") as u32,
            mix: v.f("mix"),
        }
    }

    /// The start frame for `t` in the modes that do not depend on the pictures.
    fn fixed_anchor(&self, t: i64) -> Option<i64> {
        match self.trigger {
            1 => Some(self.start + (t - self.start).div_euclid(self.interval) * self.interval),
            2 => (t >= self.start).then_some(self.start),
            _ => None,
        }
    }
}

/// Where a render left off, to continue from on the next frame.
struct State {
    /// Hash of every control that changes the melded picture.
    key: u64,
    frame: i64,
    /// The start frame in force at `frame`, if any.
    anchor: Option<i64>,
    /// Fingerprint of `actual`, to tell whether the host's frame `frame` is still the same.
    fingerprint: u64,
    /// The clean input at `frame` (linear).
    actual: Frame,
    /// The melded picture at `frame`, before Mix; `None` while clean.
    melded: Option<Frame>,
    /// The motion vectors of the start frame, for Echo Motion.
    anchor_vectors: Vec<(f32, f32)>,
    /// Use counter, for replacing the least recently used slot.
    used: u64,
}

/// The DigitalMeld effect. It keeps a small cache, so it lives in a static.
pub struct DigitalMeld {
    cache: Mutex<(u64, Vec<State>)>,
}

pub static DIGITAL_MELD: DigitalMeld = DigitalMeld::new();

impl DigitalMeld {
    pub const fn new() -> Self {
        Self {
            cache: Mutex::new((0, Vec::new())),
        }
    }

    fn take_state(&self, key: u64, frame: i64) -> Option<State> {
        let mut c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let i = c.1.iter().position(|s| s.key == key && s.frame == frame)?;
        Some(c.1.swap_remove(i))
    }

    fn put_state(&self, mut s: State) {
        let mut c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        c.0 += 1;
        s.used = c.0;
        c.1.retain(|o| !(o.key == s.key && o.frame == s.frame));
        if c.1.len() >= CACHE_SLOTS
            && let Some(i) =
                c.1.iter()
                    .enumerate()
                    .min_by_key(|(_, o)| o.used)
                    .map(|(i, _)| i)
        {
            c.1.swap_remove(i);
        }
        c.1.push(s);
    }
}

impl Default for DigitalMeld {
    fn default() -> Self {
        Self::new()
    }
}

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

pub(crate) fn fingerprint(f: &Frame) -> u64 {
    let mut h = DefaultHasher::new();
    (f.w, f.h).hash(&mut h);
    let step = (f.px.len() / 509).max(1);
    for p in f.px.iter().step_by(step) {
        p.map(f32::to_bits).hash(&mut h);
    }
    h.finish()
}

/// Gamma-encoded luma, what an encoder's motion search compares.
fn luma_plane(f: &Frame) -> Vec<f32> {
    f.px.par_iter()
        .map(|p| luma(p[0], p[1], p[2]).clamp(0.0, 16.0).powf(1.0 / 2.2))
        .collect()
}

/// A 64 × 36 thumbnail of gamma-encoded R'G'B' (three values per cell), for cut detection.
fn thumb(f: &Frame) -> Vec<f32> {
    const TW: usize = 64;
    const TH: usize = 36;
    (0..TW * TH * 3)
        .into_par_iter()
        .map(|j| {
            let (k, ch) = (j / 3, j % 3);
            let (tx, ty) = (k % TW, k / TW);
            let (x0, x1) = (tx * f.w / TW, ((tx + 1) * f.w / TW).max(tx * f.w / TW + 1));
            let (y0, y1) = (ty * f.h / TH, ((ty + 1) * f.h / TH).max(ty * f.h / TH + 1));
            let (mut s, mut n) = (0.0f32, 0.0f32);
            for y in (y0..y1.min(f.h)).step_by(2) {
                for x in (x0..x1.min(f.w)).step_by(2) {
                    s += f.px[y * f.w + x][ch].clamp(0.0, 16.0).powf(1.0 / 2.2);
                    n += 1.0;
                }
            }
            if n > 0.0 { s / n } else { 0.0 }
        })
        .collect()
}

fn is_cut(a: &[f32], b: &[f32], threshold: f32) -> bool {
    let d: f32 = a.iter().zip(b).map(|(a, b)| (a - b).abs()).sum::<f32>() / a.len().max(1) as f32;
    d > threshold
}

/// Box-average a plane by `c` in both directions.
fn downsample(p: &[f32], w: usize, h: usize, c: usize) -> (Vec<f32>, usize, usize) {
    if c == 1 {
        return (p.to_vec(), w, h);
    }
    let (dw, dh) = ((w / c).max(1), (h / c).max(1));
    let out = (0..dw * dh)
        .into_par_iter()
        .map(|k| {
            let (x, y) = (k % dw, k / dw);
            let mut s = 0.0;
            let mut n = 0.0;
            for yy in y * c..((y + 1) * c).min(h) {
                for xx in x * c..((x + 1) * c).min(w) {
                    s += p[yy * w + xx];
                    n += 1.0;
                }
            }
            if n > 0.0 { s / n } else { 0.0 }
        })
        .collect();
    (out, dw, dh)
}

/// Sum of absolute differences between the block at `(x0, y0)` (`bw` × `bh`) of `cur` and the
/// block displaced by `(dx, dy)` in `prev`, reading every `step`-th row. Edges repeat.
#[allow(clippy::too_many_arguments)]
fn sad(
    prev: &[f32],
    cur: &[f32],
    w: usize,
    h: usize,
    (x0, y0, bw, bh): (usize, usize, usize, usize),
    dx: i32,
    dy: i32,
    step: usize,
    limit: f32,
) -> f32 {
    let mut s = 0.0;
    for y in (y0..y0 + bh).step_by(step) {
        let py = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
        let crow = &cur[y * w..];
        let prow = &prev[py * w..(py + 1) * w];
        let px0 = x0 as i32 + dx;
        if px0 >= 0 && px0 as usize + bw <= w {
            let p = &prow[px0 as usize..px0 as usize + bw];
            s += crow[x0..x0 + bw]
                .iter()
                .zip(p)
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>();
        } else {
            for (x, c) in crow[x0..x0 + bw].iter().enumerate() {
                let px = ((x0 + x) as i32 + dx).clamp(0, w as i32 - 1) as usize;
                s += (c - prow[px]).abs();
            }
        }
        if s > limit {
            break;
        }
    }
    s
}

/// Motion vectors, one per `b` × `b` block of `cur`: the offset of its best match in `prev`.
/// A coarse full search at reduced size, refined at full size, with a small preference for short
/// vectors so flat areas stay still.
fn estimate(prev: &[f32], cur: &[f32], w: usize, h: usize, b: usize, r: f32) -> Vec<(f32, f32)> {
    let c = if b >= 16 {
        4
    } else if b >= 8 {
        2
    } else {
        1
    };
    let (pc, cw, ch) = downsample(prev, w, h, c);
    let (cc, _, _) = downsample(cur, w, h, c);
    let rc = (r / c as f32).ceil().max(1.0) as i32;
    let rmax = r.ceil() as i32;
    let (bw, bh) = (w.div_ceil(b), h.div_ceil(b));
    (0..bw * bh)
        .into_par_iter()
        .map(|k| {
            let (x0, y0) = ((k % bw) * b, (k / bw) * b);
            let (wb, hb) = (b.min(w - x0), b.min(h - y0));
            let n = (wb * hb) as f32;
            let still = sad(prev, cur, w, h, (x0, y0, wb, hb), 0, 0, 1, f32::MAX);
            if still < 0.004 * n {
                return (0.0, 0.0);
            }
            // Coarse search.
            let (cx0, cy0) = ((x0 / c).min(cw - 1), (y0 / c).min(ch - 1));
            let (cbw, cbh) = ((wb / c).max(1).min(cw - cx0), (hb / c).max(1).min(ch - cy0));
            let lam_c = 0.002 * (cbw * cbh) as f32;
            let block_c = (cx0, cy0, cbw, cbh);
            let mut best = (0, 0);
            let mut best_cost = sad(&pc, &cc, cw, ch, block_c, 0, 0, 1, f32::MAX);
            for dy in -rc..=rc {
                for dx in -rc..=rc {
                    let pen = lam_c * (dx.abs() + dy.abs()) as f32;
                    if pen >= best_cost {
                        continue;
                    }
                    let cost = sad(&pc, &cc, cw, ch, block_c, dx, dy, 1, best_cost - pen) + pen;
                    if cost < best_cost {
                        best_cost = cost;
                        best = (dx, dy);
                    }
                }
            }
            // Refine at full size around the coarse answer (and keep "no motion" in the running).
            let lam = 0.002 * n / 2.0;
            let block = (x0, y0, wb, hb);
            let full = |dx: i32, dy: i32, limit: f32| {
                sad(prev, cur, w, h, block, dx, dy, 2, limit) + lam * (dx.abs() + dy.abs()) as f32
            };
            let mut fb = (0, 0);
            let mut fcost = full(0, 0, f32::MAX);
            let span = c as i32 - 1;
            for dy in -span..=span {
                for dx in -span..=span {
                    let (vx, vy) = (best.0 * c as i32 + dx, best.1 * c as i32 + dy);
                    if vx.abs() > rmax || vy.abs() > rmax {
                        continue;
                    }
                    let cost = full(vx, vy, fcost);
                    if cost < fcost {
                        fcost = cost;
                        fb = (vx, vy);
                    }
                }
            }
            (fb.0 as f32, fb.1 as f32)
        })
        .collect()
}

/// Motion compensation: every pixel of block `k` copied from `src` at its offset `vecs[k]`.
fn compensate(src: &Frame, vecs: &[(i32, i32)], b: usize) -> Vec<[f32; 4]> {
    let (w, h) = (src.w, src.h);
    let bw = w.div_ceil(b);
    let mut out = vec![[0.0f32; 4]; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            let (dx, dy) = vecs[(y / b) * bw + x / b];
            let sx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
            let sy = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
            *o = src.px[sy * w + sx];
        }
    });
    out
}

/// One decoded frame: the melded picture at `i` from the melded picture before it.
struct Step<'a> {
    s: &'a Settings,
    /// Block size and search range in pixels of this frame.
    b: usize,
    r: f32,
    /// Pixels of this frame per pixel of a 1080-line frame.
    scale: f32,
    /// -1 when rows run bottom-up, so a positive Drift Y still moves the picture down the screen.
    down: f32,
}

impl Step<'_> {
    fn run(
        &self,
        melded_prev: &Frame,
        actual_prev: &Frame,
        cur: &Frame,
        i: i64,
        anchor: i64,
        anchor_vectors: &mut Vec<(f32, f32)>,
    ) -> Frame {
        let (s, b) = (self.s, self.b);
        let (w, h) = (cur.w, cur.h);
        let vecs = estimate(&luma_plane(actual_prev), &luma_plane(cur), w, h, b, self.r);
        if i == anchor || anchor_vectors.len() != vecs.len() {
            *anchor_vectors = vecs.clone();
        }
        let key = frame_key(s.seed, i, 70);
        let wild = self.r * 2.0;
        // Drift moves the picture by whole pixels that add up to the fractional speed over time.
        let n = (i - anchor) as f32;
        let drift = |d: f32| {
            let d = d * self.scale;
            (d * (n + 1.0)).round() - (d * n).round()
        };
        let (drift_x, drift_y) = (drift(s.drift.0), drift(s.drift.1 * self.down));
        // Stuck blocks are picked once per meld.
        let stuck_key = frame_key(s.seed, anchor, 71);
        let stuck: Vec<bool> = (0..vecs.len())
            .map(|k| s.stuck > 0.0 && uniform(stuck_key, k as u32, 0) < s.stuck * 0.3)
            .collect();
        let motion: Vec<(f32, f32)> = vecs
            .iter()
            .zip(anchor_vectors.iter())
            .enumerate()
            .map(|(k, (&(lx, ly), &(ax, ay)))| {
                // Errors pile up frame after frame, so even full strength hits few blocks at once.
                if s.errors > 0.0 && uniform(key, k as u32, 0) < s.errors * 0.02 {
                    let rx = (uniform(key, k as u32, 1) * 2.0 - 1.0) * wild;
                    let ry = (uniform(key, k as u32, 2) * 2.0 - 1.0) * wild;
                    return (rx, ry);
                }
                let vx = (lx + (ax - lx) * s.echo) * s.motion_scale;
                let vy = (ly + (ay - ly) * s.echo) * s.motion_scale;
                (vx, vy)
            })
            .collect();
        // A vector says where a block's pixels come from, so drifting right reads from the left.
        let to_int = |g: f32| -> Vec<(i32, i32)> {
            motion
                .iter()
                .zip(&stuck)
                .map(|(&(x, y), &st)| {
                    if st {
                        (0, 0)
                    } else {
                        (
                            (x * g - drift_x).round() as i32,
                            (y * g - drift_y).round() as i32,
                        )
                    }
                })
                .collect()
        };
        let mut px = compensate(melded_prev, &to_int(1.0), b);
        if s.colour_smear > 0.0 {
            // Colour from a picture moved further, brightness from the one moved as usual.
            let far = compensate(melded_prev, &to_int(1.0 + s.colour_smear), b);
            px.par_iter_mut().zip(far.par_iter()).for_each(|(p, f)| {
                let dy = luma(p[0], p[1], p[2]) - luma(f[0], f[1], f[2]);
                for c in 0..3 {
                    p[c] = (f[c] + dy).max(0.0);
                }
            });
        }

        if s.residual > 0.0 {
            // The residual the encoder would send: the new frame minus its own prediction.
            let ivecs: Vec<(i32, i32)> = vecs.iter().map(|&(x, y)| (x as i32, y as i32)).collect();
            let pred = compensate(actual_prev, &ivecs, b);
            let mut res: Vec<[f32; 4]> = cur
                .px
                .par_iter()
                .zip(pred.par_iter())
                .map(|(c, p)| [c[0] - p[0], c[1] - p[1], c[2] - p[2], 0.0])
                .collect();
            if s.blockiness > 0.0 {
                let bw = w.div_ceil(b);
                let means: Vec<[f32; 3]> = (0..bw * h.div_ceil(b))
                    .into_par_iter()
                    .map(|k| {
                        let (x0, y0) = ((k % bw) * b, (k / bw) * b);
                        let mut m = [0.0f32; 3];
                        let mut n = 0.0;
                        for y in y0..(y0 + b).min(h) {
                            for x in x0..(x0 + b).min(w) {
                                let r = res[y * w + x];
                                m[0] += r[0];
                                m[1] += r[1];
                                m[2] += r[2];
                                n += 1.0;
                            }
                        }
                        m.map(|v| v / n)
                    })
                    .collect();
                res.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
                    for (x, r) in row.iter_mut().enumerate() {
                        let m = means[(y / b) * bw + x / b];
                        for c in 0..3 {
                            r[c] += (m[c] - r[c]) * s.blockiness;
                        }
                    }
                });
            }
            if s.crush > 0.0 {
                // A starved encoder's quantiser: changes below half a step vanish.
                let q = s.crush * 0.25;
                res.par_iter_mut().for_each(|r| {
                    for c in r.iter_mut().take(3) {
                        *c = (*c / q).round() * q;
                    }
                });
            }
            px.par_iter_mut().zip(res.par_iter()).for_each(|(p, r)| {
                for c in 0..3 {
                    p[c] += r[c] * s.residual;
                }
            });
        }
        let bw = w.div_ceil(b);
        px.par_chunks_mut(w)
            .zip(cur.px.par_chunks(w))
            .enumerate()
            .for_each(|(y, (row, crow))| {
                for (x, (p, c)) in row.iter_mut().zip(crow).enumerate() {
                    let k = (y / b) * bw + x / b;
                    if stuck[k] {
                        let o = melded_prev.px[y * w + x];
                        *p = [o[0], o[1], o[2], c[3]];
                        continue;
                    }
                    let mut heal = s.recovery;
                    if vecs[k] == (0.0, 0.0) {
                        heal += (1.0 - heal) * s.refresh_still;
                    }
                    for ch in 0..3 {
                        p[ch] = (p[ch] + (c[ch] - p[ch]) * heal).clamp(0.0, 64.0);
                    }
                    p[3] = c[3];
                }
            });
        Frame { w, h, px }
    }
}

impl Effect for DigitalMeld {
    fn id(&self) -> &'static str {
        "digital_meld"
    }

    fn label(&self) -> &'static str {
        "Digital Meld"
    }

    fn description(&self) -> &'static str {
        "Missing-keyframe decoding: the old picture is dragged around by the new footage's motion, block by block."
    }

    fn params(&self) -> &'static [ParamDesc] {
        PARAMS
    }

    fn presets(&self) -> &'static [Preset] {
        PRESETS
    }

    fn kept_by_looks(&self) -> &'static [&'static str] {
        TIMING
    }

    fn frames_back(&self, values: &Values) -> u32 {
        // The start can be up to `duration` frames back, and its reference one more.
        Settings::read(values).duration as u32 + 1
    }

    /// Without other frames there is nothing to meld with: the picture passes through.
    fn render_linear(&self, _frame: &mut Frame, _values: &Values, _cx: &RenderCx) {}

    fn render_with_source(
        &self,
        frame: &mut Frame,
        values: &Values,
        cx: &RenderCx,
        src: &dyn FrameSource,
    ) {
        if frame.w == 0 || frame.h == 0 {
            return;
        }
        let s = Settings::read(values);
        let t = cx.frame_index;
        let key = key(values);
        let (w, h) = (frame.w, frame.h);
        let get = |i: i64| src.frame(i).filter(|f| f.w == w && f.h == h);

        // Continue from the previous frame's state if the host's previous frame is unchanged.
        let hit = self.take_state(key, t - 1).and_then(|st| {
            let prev = get(t - 1)?;
            (fingerprint(&prev) == st.fingerprint).then_some(st)
        });

        // The start frame in force at `t`.
        let anchor = if s.trigger == 0 {
            let here = thumb(frame);
            match &hit {
                Some(st) if is_cut(&thumb(&st.actual), &here, s.cut_threshold) => Some(t),
                Some(st) => st.anchor,
                None => {
                    // Look back for the most recent cut.
                    let mut after = here;
                    let mut found = None;
                    for i in (t - s.duration + 1..=t).rev() {
                        let Some(before) = get(i - 1) else { break };
                        let bt = thumb(&before);
                        if is_cut(&bt, &after, s.cut_threshold) {
                            found = Some(i);
                            break;
                        }
                        after = bt;
                    }
                    found
                }
            }
        } else {
            s.fixed_anchor(t)
        };
        let active = anchor.filter(|a| t - a < s.duration);

        let step = Step {
            s: &s,
            b: (s.block_1080 * px_scale(h)).round().max(4.0) as usize,
            r: (s.search_1080 * px_scale(h)).max(1.0),
            scale: px_scale(h),
            down: if cx.bottom_up { -1.0 } else { 1.0 },
        };
        let mut anchor_vectors = Vec::new();
        let melded = active.and_then(|a| {
            let (mut mp, mut ap, from) = match &hit {
                // One step on from the cached state.
                Some(st) if st.anchor == Some(a) && st.melded.is_some() && a < t => {
                    anchor_vectors = st.anchor_vectors.clone();
                    (st.melded.clone()?, st.actual.clone(), t)
                }
                // Starting now, from the cached previous frame.
                Some(st) if a == t => (st.actual.clone(), st.actual.clone(), t),
                // Rebuild from the start.
                _ => match get(a - 1) {
                    Some(r) => (r.clone(), r, a),
                    // Nothing before the start (the clip's first frame, say).
                    None if a == t => return None,
                    None => {
                        let f = get(a)?;
                        (f.clone(), f, a + 1)
                    }
                },
            };
            for i in from..t {
                let Some(cur) = get(i) else { continue };
                mp = step.run(&mp, &ap, &cur, i, a, &mut anchor_vectors);
                ap = cur;
            }
            Some(step.run(&mp, &ap, frame, t, a, &mut anchor_vectors))
        });

        let clean = frame.clone();
        if let Some(m) = &melded {
            let mix = s.mix;
            frame
                .px
                .par_iter_mut()
                .zip(m.px.par_iter())
                .for_each(|(o, m)| {
                    for c in 0..3 {
                        o[c] += (m[c] - o[c]) * mix;
                    }
                });
        }
        self.put_state(State {
            key,
            frame: t,
            anchor,
            fingerprint: fingerprint(&clean),
            actual: clean,
            melded,
            anchor_vectors,
            used: 0,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Value;

    /// Frames from a list, by timeline index.
    struct Seq(Vec<Frame>);

    impl FrameSource for Seq {
        fn frame(&self, i: i64) -> Option<Frame> {
            usize::try_from(i).ok().and_then(|i| self.0.get(i)).cloned()
        }
    }

    fn values(set: &[(&str, Value)]) -> Values {
        let params = DIGITAL_MELD.all_params();
        let mut v = Values::new(params.iter());
        v.set("input_transfer", Value::Choice(0));
        for (id, val) in set {
            assert!(v.set(id, *val), "{id}");
        }
        v
    }

    /// A textured frame: smooth stripes in both directions, `phase` shifting them right.
    fn textured(w: usize, h: usize, shift: i32, tint: [f32; 3]) -> Frame {
        let mut f = Frame::filled(w, h, [0.0, 0.0, 0.0, 1.0]);
        for y in 0..h {
            for x in 0..w {
                let u = x as f32 - shift as f32;
                let v = 0.5
                    + 0.25 * (u * 0.21).sin() * (y as f32 * 0.17).cos()
                    + 0.15 * (u * 0.05 + y as f32 * 0.03).sin();
                f.px[y * w + x] = [v * tint[0], v * tint[1], v * tint[2], 1.0];
            }
        }
        f
    }

    /// Shot A (red, still) for frames 0..5, then shot B (blue, moving right 3 px a frame).
    fn two_shots() -> Seq {
        Seq((0..12)
            .map(|i| {
                if i < 5 {
                    textured(128, 72, 0, [1.0, 0.2, 0.1])
                } else {
                    textured(128, 72, 3 * (i - 5), [0.1, 0.2, 1.0])
                }
            })
            .collect())
    }

    fn render(fx: &DigitalMeld, seq: &Seq, v: &Values, t: i64) -> Frame {
        let mut f = seq.0[t as usize].clone();
        fx.process_with(&mut f, v, &RenderCx::at(t), seq);
        f
    }

    fn mean(f: &Frame) -> [f32; 3] {
        let n = f.px.len() as f32;
        let mut m = [0.0; 3];
        for p in &f.px {
            for c in 0..3 {
                m[c] += p[c] / n;
            }
        }
        m
    }

    #[test]
    fn motion_search_finds_a_shift() {
        let (w, h) = (160, 96);
        let a = luma_plane(&textured(w, h, 0, [1.0; 3]));
        let b = luma_plane(&textured(w, h, 5, [1.0; 3]));
        let v = estimate(&a, &b, w, h, 16, 12.0);
        let bw = w.div_ceil(16);
        // Interior blocks: content moved right by 5, so each block's source is 5 to the left.
        for by in 1..5 {
            for bx in 1..9 {
                assert_eq!(v[by * bw + bx], (-5.0, 0.0), "block {bx},{by}");
            }
        }
    }

    #[test]
    fn after_a_cut_the_old_shot_stays_on_screen() {
        let seq = two_shots();
        let fx = DigitalMeld::new();
        let v = values(&[]);
        let out = render(&fx, &seq, &v, 8);
        let m = mean(&out);
        assert!(m[0] > 2.0 * m[2], "old (red) shot should dominate: {m:?}");
        // Before the cut nothing changes.
        assert_eq!(render(&fx, &seq, &v, 3), seq.0[3]);
    }

    #[test]
    fn full_residual_rebuilds_the_new_shot() {
        let seq = two_shots();
        let v = values(&[
            ("residual", Value::Double(1.0)),
            ("blockiness", Value::Double(0.0)),
        ]);
        let m = mean(&render(&DigitalMeld::new(), &seq, &v, 9));
        assert!(m[2] > 2.0 * m[0], "new (blue) shot should be back: {m:?}");
    }

    #[test]
    fn one_moving_shot_has_no_cut_and_stays_clean() {
        let seq = Seq((0..10)
            .map(|i| textured(128, 72, 3 * i, [0.1, 0.2, 1.0]))
            .collect());
        let v = values(&[]);
        let fx = DigitalMeld::new();
        for t in 0..10 {
            assert_eq!(render(&fx, &seq, &v, t), seq.0[t as usize], "frame {t}");
        }
    }

    #[test]
    fn playing_forwards_matches_rendering_cold() {
        let seq = two_shots();
        for set in [
            vec![],
            vec![
                ("trigger", Value::Choice(1)),
                ("interval", Value::Int(4)),
                ("echo", Value::Double(0.6)),
            ],
            vec![
                ("residual", Value::Double(0.4)),
                ("block_errors", Value::Double(0.5)),
                ("motion_scale", Value::Double(1.7)),
            ],
            vec![
                ("residual", Value::Double(0.3)),
                ("drift_x", Value::Double(20.0)),
                ("drift_y", Value::Double(-7.5)),
                ("colour_smear", Value::Double(1.2)),
                ("crush", Value::Double(0.6)),
                ("stuck", Value::Double(0.5)),
                ("refresh_still", Value::Double(0.5)),
            ],
        ] {
            let v = values(&set);
            let warm = DigitalMeld::new();
            let mut last = None;
            for t in 0..12 {
                last = Some(render(&warm, &seq, &v, t));
            }
            let cold = render(&DigitalMeld::new(), &seq, &v, 11);
            assert_eq!(last.unwrap(), cold, "{set:?}");
        }
    }

    #[test]
    fn duration_ends_the_meld() {
        let seq = two_shots();
        let v = values(&[("duration", Value::Int(3))]);
        let fx = DigitalMeld::new();
        assert_ne!(render(&fx, &seq, &v, 7), seq.0[7]);
        assert_eq!(render(&fx, &seq, &v, 8), seq.0[8]);
    }

    #[test]
    fn without_other_frames_the_picture_passes_through() {
        let src = textured(64, 36, 0, [0.5, 0.4, 0.3]);
        let mut f = src.clone();
        DIGITAL_MELD.process(&mut f, &values(&[]), &RenderCx::at(10));
        assert_eq!(f, src);
    }

    #[test]
    fn hostile_input_neither_panics_nor_returns_nan() {
        let v = values(&[
            ("trigger", Value::Choice(1)),
            ("interval", Value::Int(2)),
            ("block_errors", Value::Double(1.0)),
            ("residual", Value::Double(0.5)),
            ("drift_x", Value::Double(-32.0)),
            ("colour_smear", Value::Double(3.0)),
            ("crush", Value::Double(1.0)),
            ("stuck", Value::Double(1.0)),
        ]);
        for (w, h) in [(0, 0), (1, 1), (3, 2), (17, 5)] {
            let seq = Seq((0..4)
                .map(|i| Frame::filled(w, h, [f32::NAN, f32::INFINITY, -3.0 + i as f32, 1.0]))
                .collect());
            let fx = DigitalMeld::new();
            for t in 0..4 {
                let f = render(&fx, &seq, &v, t);
                assert!(f.px.iter().flatten().all(|c| c.is_finite()), "{w}x{h}");
            }
        }
    }

    #[test]
    fn looks_line_up_with_the_menu_and_name_real_controls() {
        assert_eq!(LOOK_NAMES.len(), PRESETS.len() + 1);
        for (k, p) in PRESETS.iter().enumerate() {
            assert_eq!(LOOK_NAMES[k + 1], p.name);
            for (id, val) in p.values {
                let d = PARAMS
                    .iter()
                    .find(|d| d.id == *id)
                    .unwrap_or_else(|| panic!("{}: unknown control {id}", p.name));
                assert_eq!(d.clamp(*val), Some(*val), "{}: {id}", p.name);
            }
        }
        for id in TIMING {
            assert!(PARAMS.iter().any(|d| d.id == *id), "{id}");
        }
    }

    #[test]
    fn looks_leave_the_start_alone_unless_they_are_about_timing() {
        let sink = PRESETS.iter().find(|p| p.name == "Sink").unwrap();
        let ids: Vec<&str> = DIGITAL_MELD
            .preset_values(sink)
            .iter()
            .map(|(id, _)| *id)
            .collect();
        assert!(ids.contains(&"residual") && ids.contains(&"stuck"));
        for id in TIMING {
            assert!(!ids.contains(id), "{id}");
        }
        let pulse = PRESETS.iter().find(|p| p.name == "Pulse").unwrap();
        let set = DIGITAL_MELD.preset_values(pulse);
        assert!(set.contains(&("trigger", Value::Choice(1))));
        assert!(!set.iter().any(|(id, _)| *id == "start_frame"));
    }

    #[test]
    fn every_look_melds_and_stays_finite() {
        let seq = two_shots();
        for p in PRESETS {
            let mut v = values(&[]);
            for (id, val) in DIGITAL_MELD.preset_values(p) {
                v.set(id, val);
            }
            let fx = DigitalMeld::new();
            let mut melded = false;
            for t in 0..12 {
                let f = render(&fx, &seq, &v, t);
                assert!(f.px.iter().flatten().all(|c| c.is_finite()), "{}", p.name);
                melded |= f != seq.0[t as usize];
            }
            assert!(melded, "{} changed nothing", p.name);
        }
    }

    #[test]
    fn drift_slides_the_old_picture() {
        // A still shot, melded from frame 2 with no motion: only the drift moves it.
        let seq = Seq((0..8).map(|_| textured(128, 72, 0, [0.6; 3])).collect());
        let v = values(&[
            ("trigger", Value::Choice(2)),
            ("start_frame", Value::Int(2)),
            ("drift_x", Value::Double(32.0)),
        ]);
        // 32 px of a 1080-line frame is 2.13 px here; after 4 frames (2..=5) that rounds to 9.
        let out = render(&DigitalMeld::new(), &seq, &v, 5);
        let want = textured(128, 72, 9, [0.6; 3]);
        for y in 0..72 {
            for x in 16..112 {
                let (a, b) = (out.px[y * 128 + x], want.px[y * 128 + x]);
                assert!((a[1] - b[1]).abs() < 1e-5, "{x},{y}: {a:?} vs {b:?}");
            }
        }
    }

    #[test]
    fn drift_y_moves_down_the_screen_whichever_way_rows_run() {
        let flip = |f: &Frame| {
            let mut g = f.clone();
            for y in 0..f.h {
                g.px[(f.h - 1 - y) * f.w..(f.h - y) * f.w]
                    .copy_from_slice(&f.px[y * f.w..(y + 1) * f.w]);
            }
            g
        };
        let seq = Seq((0..8).map(|_| textured(128, 72, 0, [0.6; 3])).collect());
        let up = Seq(seq.0.iter().map(flip).collect());
        let v = values(&[
            ("trigger", Value::Choice(2)),
            ("start_frame", Value::Int(2)),
            ("drift_y", Value::Double(32.0)),
        ]);
        let down = render(&DigitalMeld::new(), &seq, &v, 5);
        let mut f = up.0[5].clone();
        let cx = RenderCx {
            bottom_up: true,
            ..RenderCx::at(5)
        };
        DigitalMeld::new().process_with(&mut f, &v, &cx, &up);
        assert_ne!(down, seq.0[5], "drift did nothing");
        let back = flip(&f);
        for (a, b) in down.px.iter().zip(&back.px) {
            assert!((a[1] - b[1]).abs() < 1e-5, "{a:?} vs {b:?}");
        }
    }

    /// Shot A (red) for frames 0..5, then shot B (blue), both still.
    fn two_still_shots() -> Seq {
        Seq((0..10)
            .map(|i| {
                let tint = if i < 5 {
                    [1.0, 0.2, 0.1]
                } else {
                    [0.1, 0.2, 1.0]
                };
                textured(128, 72, 0, tint)
            })
            .collect())
    }

    #[test]
    fn refresh_still_areas_shows_what_does_not_move() {
        let seq = two_still_shots();
        let fx = DigitalMeld::new();
        let held = mean(&render(&fx, &seq, &values(&[]), 7));
        assert!(
            held[0] > 2.0 * held[2],
            "without refresh the old shot stays: {held:?}"
        );
        let v = values(&[("refresh_still", Value::Double(1.0))]);
        let fresh = mean(&render(&fx, &seq, &v, 7));
        assert!(
            fresh[2] > 2.0 * fresh[0],
            "still areas should refresh: {fresh:?}"
        );
    }

    #[test]
    fn stuck_blocks_keep_the_old_shot() {
        let seq = two_still_shots();
        let v = values(&[
            ("refresh_still", Value::Double(1.0)),
            ("stuck", Value::Double(1.0)),
        ]);
        let out = render(&DigitalMeld::new(), &seq, &v, 8);
        // Blocks of 16 × 72/1080 → 4 px here (the floor); count the ones still red.
        let red = out.px.iter().filter(|p| p[0] > p[2]).count() as f32 / out.px.len() as f32;
        assert!((0.1..0.6).contains(&red), "stuck share {red}");
    }
}
