//! Host-independent image processing for the filmlook effects.
//!
//! Every effect works on a [`Frame`] of straight-alpha, linear-light RGB in `f32`. Hosts (the
//! OpenFX plugin, the CLI) convert their pixels into a frame, call [`Effect::process`], and copy the
//! result back. Each effect describes its controls once, as a table of [`ParamDesc`], and every
//! host builds its own UI or flags from that table, so the controls stay identical everywhere.
//!
//! Spatial sizes (blur radii, grain size) are authored in pixels of a 1080-line frame and scaled by
//! the frame height, so a look matches at proxy resolution, in HD and in UHD.

#![forbid(unsafe_code)]

pub mod analog;
pub mod blur;
pub mod chroma;
pub mod echo;
pub mod filmprint;
pub mod frame;
pub mod meld;
pub mod noise;
pub mod param;
pub mod transfer;

pub use frame::Frame;
pub use param::{Kind, ParamDesc, Value, Values};

/// What an effect knows about the frame being rendered, beyond its pixels.
#[derive(Clone, Copy, Debug)]
pub struct RenderCx {
    /// Frame number on the host's timeline. Seeds anything random, so the same frame always renders
    /// the same and consecutive frames differ.
    pub frame_index: i64,
    /// Frames per second of the host's timeline (for effects that model a refresh or shutter).
    pub fps: f64,
    /// Whether the frame's first row is the bottom of the picture (OpenFX) rather than the top.
    /// Only effects that place things on screen (a point, a direction) need to know.
    pub bottom_up: bool,
}

impl Default for RenderCx {
    fn default() -> Self {
        Self {
            frame_index: 0,
            fps: 24.0,
            bottom_up: false,
        }
    }
}

impl RenderCx {
    pub fn at(frame_index: i64) -> Self {
        Self {
            frame_index,
            ..Self::default()
        }
    }
}

/// Other frames of the input, for effects that look back in time.
pub trait FrameSource {
    /// Input frame `index` on the host's timeline, encoded as the input is, or `None` when the
    /// host cannot supply it (before the clip's start, say).
    fn frame(&self, index: i64) -> Option<Frame>;
}

/// A source with no other frames: temporal effects then render as if every frame were the first.
pub struct NoFrames;

impl FrameSource for NoFrames {
    fn frame(&self, _index: i64) -> Option<Frame> {
        None
    }
}

/// Wraps a source so its frames arrive in linear light, as the current frame does.
struct Decoded<'a> {
    src: &'a dyn FrameSource,
    tf: transfer::Transfer,
}

impl FrameSource for Decoded<'_> {
    fn frame(&self, index: i64) -> Option<Frame> {
        let mut f = self.src.frame(index)?;
        f.sanitize();
        self.tf.decode(&mut f);
        Some(f)
    }
}

/// A named starting point: these controls at these values, every other control at its default.
#[derive(Clone, Copy, Debug)]
pub struct Preset {
    pub name: &'static str,
    pub values: &'static [(&'static str, Value)],
}

/// The id of the control that picks a preset. Its option 0 means "keep the current values"; option
/// `k` applies `presets()[k - 1]`.
pub const LOOK_PARAM: &str = "look";

/// One effect: its identity, its controls, and its render.
pub trait Effect: Sync {
    /// Stable identifier, lower snake case (`film_print`).
    fn id(&self) -> &'static str;
    /// Name shown to the user.
    fn label(&self) -> &'static str;
    /// One-sentence description shown as a tooltip or help text.
    fn description(&self) -> &'static str;
    /// The effect's own controls, in display order.
    fn params(&self) -> &'static [ParamDesc];
    /// Render in place on linear-light pixels.
    fn render_linear(&self, frame: &mut Frame, values: &Values, cx: &RenderCx);

    /// How many frames before the current one the effect may read with these values (0: none).
    fn frames_back(&self, _values: &Values) -> u32 {
        0
    }

    /// How many of the frames just before the current one a host playing forwards should keep at
    /// hand. Effects that cache their own state need only the previous one.
    fn frames_kept_playing(&self, _values: &Values) -> u32 {
        1
    }

    /// Render with access to other input frames (in linear light). Effects that need no other
    /// frames keep the default, which ignores the source.
    fn render_with_source(
        &self,
        frame: &mut Frame,
        values: &Values,
        cx: &RenderCx,
        _src: &dyn FrameSource,
    ) {
        self.render_linear(frame, values, cx);
    }

    /// Named looks, in the order of the `look` control's options after option 0.
    fn presets(&self) -> &'static [Preset] {
        &[]
    }

    /// Controls a look leaves as they are unless it names them (say, when an effect starts),
    /// because they depend on the footage rather than the look.
    fn kept_by_looks(&self) -> &'static [&'static str] {
        &[]
    }

    /// The values a preset sets: every control of the effect at the preset's value or its default,
    /// except the look itself, the input encoding (it describes the footage, not the look) and the
    /// controls of `kept_by_looks` the preset does not name.
    fn preset_values(&self, preset: &Preset) -> Vec<(&'static str, Value)> {
        let named = |id: &str| {
            preset
                .values
                .iter()
                .find(|(p, _)| *p == id)
                .map(|(_, v)| *v)
        };
        self.params()
            .iter()
            .filter(|d| d.id != LOOK_PARAM)
            .filter(|d| !self.kept_by_looks().contains(&d.id) || named(d.id).is_some())
            .map(|d| {
                let v = named(d.id).unwrap_or(d.default_value());
                (d.id, d.clamp(v).unwrap_or(d.default_value()))
            })
            .collect()
    }

    /// All controls: the shared input-encoding control followed by the effect's own.
    fn all_params(&self) -> Vec<&'static ParamDesc> {
        std::iter::once(&transfer::INPUT_TRANSFER_PARAM)
            .chain(self.params())
            .collect()
    }

    /// Render in place on pixels encoded as the `input_transfer` control says: decode to linear,
    /// render, and encode back the same way.
    fn process(&self, frame: &mut Frame, values: &Values, cx: &RenderCx) {
        self.process_with(frame, values, cx, &NoFrames);
    }

    /// [`Effect::process`] with access to other input frames, encoded as the current one is.
    fn process_with(
        &self,
        frame: &mut Frame,
        values: &Values,
        cx: &RenderCx,
        src: &dyn FrameSource,
    ) {
        frame.sanitize();
        let tf = transfer::Transfer::from_index(values.choice("input_transfer"));
        tf.decode(frame);
        self.render_with_source(frame, values, cx, &Decoded { src, tf });
        frame.sanitize();
        tf.encode(frame);
    }
}

/// Every effect this library provides, in menu order.
pub fn effects() -> &'static [&'static dyn Effect] {
    static EFFECTS: [&dyn Effect; 5] = [
        &filmprint::FilmPrint,
        &analog::AnalogVideo,
        &meld::DIGITAL_MELD,
        &chroma::ChromaMap,
        &echo::ZOOM_ECHO,
    ];
    &EFFECTS
}

/// Look up an effect by its [`Effect::id`].
pub fn effect(id: &str) -> Option<&'static dyn Effect> {
    effects().iter().copied().find(|e| e.id() == id)
}

/// Pixels per 1080-line pixel for a frame `h` pixels tall.
pub(crate) fn px_scale(h: usize) -> f32 {
    (h.max(1) as f32 / 1080.0).max(1e-3)
}

/// Rec. 709 luminance of linear RGB.
#[inline]
pub(crate) fn luma(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}
