//! OpenFX plugin: every effect in `filmlook-core` as an image-effect plugin, in the Filter and
//! General contexts, on 32-bit float RGBA or RGB.
//!
//! The host loads the binary, calls `OfxGetNumberOfPlugins` / `OfxGetPlugin`, then drives each
//! plugin through its main entry with named actions. Controls are generated from the core's
//! parameter table, so they match the CLI one-to-one.
//!
//! The effects need the whole frame (blurs, grain normalisation), so tiles and multi-resolution
//! are off and each render reads the full source image.

mod ffi;

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::{self, null, null_mut};
use std::sync::atomic::{AtomicPtr, Ordering};

use filmlook_core::{
    Effect, Frame, FrameSource, Kind, LOOK_PARAM, ParamDesc, RenderCx, Value, Values, effects,
};

use ffi::*;

static HOST: AtomicPtr<OfxHost> = AtomicPtr::new(null_mut());
static PROP: AtomicPtr<OfxPropertySuiteV1> = AtomicPtr::new(null_mut());
static FX: AtomicPtr<OfxImageEffectSuiteV1> = AtomicPtr::new(null_mut());
static PARAM: AtomicPtr<OfxParameterSuiteV1> = AtomicPtr::new(null_mut());

/// The suites, once `OfxActionLoad` has fetched them.
struct Suites {
    prop: &'static OfxPropertySuiteV1,
    fx: &'static OfxImageEffectSuiteV1,
    param: &'static OfxParameterSuiteV1,
}

fn suites() -> Option<Suites> {
    let (p, f, a) = (
        PROP.load(Ordering::Acquire),
        FX.load(Ordering::Acquire),
        PARAM.load(Ordering::Acquire),
    );
    if p.is_null() || f.is_null() || a.is_null() {
        return None;
    }
    // SAFETY: the pointers came from the host's fetchSuite, which guarantees them valid while the
    // binary is loaded; they are only ever replaced by other suite pointers or null.
    unsafe {
        Some(Suites {
            prop: &*p,
            fx: &*f,
            param: &*a,
        })
    }
}

fn fetch_suites() -> OfxStatus {
    let host = HOST.load(Ordering::Acquire);
    if host.is_null() {
        return STAT_ERR_MISSING_HOST_FEATURE;
    }
    // SAFETY: `host` was given to setHost by the host and stays valid while we are loaded.
    let host = unsafe { &*host };
    let fetch = |name: &CStr| unsafe { (host.fetch_suite)(host.host, name.as_ptr(), 1) };
    let (p, f, a) = (
        fetch(PROPERTY_SUITE),
        fetch(IMAGE_EFFECT_SUITE),
        fetch(PARAMETER_SUITE),
    );
    if p.is_null() || f.is_null() || a.is_null() {
        return STAT_ERR_MISSING_HOST_FEATURE;
    }
    PROP.store(p as *mut _, Ordering::Release);
    FX.store(f as *mut _, Ordering::Release);
    PARAM.store(a as *mut _, Ordering::Release);
    STAT_OK
}

// ---------------------------------------------------------------------------------------------
// Plugin table.

struct Plugin(OfxPlugin);
// SAFETY: the table is immutable and only holds pointers to static C strings and functions.
unsafe impl Sync for Plugin {}

unsafe extern "C" fn set_host(host: *mut OfxHost) {
    HOST.store(host, Ordering::Release);
}

macro_rules! plugins {
    ($($idx:literal => $entry:ident, $ident:literal;)*) => {
        $(
            unsafe extern "C" fn $entry(action: *const c_char, handle: *const c_void, in_args: OfxPropertySetHandle, out_args: OfxPropertySetHandle) -> OfxStatus {
                main_entry($idx, action, handle, in_args, out_args)
            }
        )*
        static PLUGINS: &[Plugin] = &[$(
            Plugin(OfxPlugin {
                plugin_api: IMAGE_EFFECT_PLUGIN_API.as_ptr(),
                api_version: 1,
                plugin_identifier: $ident.as_ptr(),
                plugin_version_major: 0,
                plugin_version_minor: 1,
                set_host,
                main_entry: $entry,
            }),
        )*];
    };
}

// One line per effect in `filmlook_core::effects()`, in the same order.
plugins! {
    0 => entry_film_print, c"io.github.filmlook.FilmPrint";
    1 => entry_analog_video, c"io.github.filmlook.AnalogVideo";
    2 => entry_digital_meld, c"io.github.filmlook.DigitalMeld";
    3 => entry_chroma_map, c"io.github.filmlook.ChromaMap";
    4 => entry_zoom_echo, c"io.github.filmlook.ZoomEcho";
}

/// Whether an effect reads frames other than the one being rendered.
fn temporal(effect: &dyn Effect) -> bool {
    let params = effect.all_params();
    effect.frames_back(&Values::new(params.iter())) > 0
}

/// The source frames needed for one output frame, as the outArgs property the spec names after
/// the clip.
const FRAME_RANGE_SOURCE: &CStr = c"OfxImageClipPropFrameRange_Source";

/// Number of plugins in this binary.
#[unsafe(no_mangle)]
pub extern "C" fn OfxGetNumberOfPlugins() -> c_int {
    PLUGINS.len().min(effects().len()) as c_int
}

/// The `nth` plugin, or null.
#[unsafe(no_mangle)]
pub extern "C" fn OfxGetPlugin(nth: c_int) -> *mut OfxPlugin {
    match usize::try_from(nth).ok().and_then(|i| PLUGINS.get(i)) {
        Some(p) if (nth as usize) < effects().len() => ptr::from_ref(&p.0).cast_mut(),
        _ => null_mut(),
    }
}

fn main_entry(
    idx: usize,
    action: *const c_char,
    handle: *const c_void,
    in_args: OfxPropertySetHandle,
    out_args: OfxPropertySetHandle,
) -> OfxStatus {
    if action.is_null() {
        return STAT_ERR_BAD_HANDLE;
    }
    // SAFETY: the host passes a NUL-terminated action name.
    let action = unsafe { CStr::from_ptr(action) };
    let Some(effect) = effects().get(idx).copied() else {
        return STAT_ERR_FATAL;
    };
    // A panic must not unwind into the host.
    catch_unwind(AssertUnwindSafe(|| {
        dispatch(effect, action, handle as *mut c_void, in_args, out_args)
    }))
    .unwrap_or(STAT_ERR_FATAL)
}

fn dispatch(
    effect: &dyn Effect,
    action: &CStr,
    handle: OfxImageEffectHandle,
    in_args: OfxPropertySetHandle,
    out_args: OfxPropertySetHandle,
) -> OfxStatus {
    if action == ACTION_LOAD {
        return fetch_suites();
    }
    if action == ACTION_UNLOAD
        || action == ACTION_CREATE_INSTANCE
        || action == ACTION_DESTROY_INSTANCE
    {
        return STAT_OK;
    }
    let Some(s) = suites() else {
        return STAT_ERR_MISSING_HOST_FEATURE;
    };
    if action == ACTION_DESCRIBE {
        describe(&s, effect, handle)
    } else if action == IMAGE_EFFECT_ACTION_DESCRIBE_IN_CONTEXT {
        describe_in_context(&s, effect, handle)
    } else if action == IMAGE_EFFECT_ACTION_GET_FRAMES_NEEDED {
        frames_needed(&s, effect, handle, in_args, out_args)
    } else if action == ACTION_INSTANCE_CHANGED {
        instance_changed(&s, effect, handle, in_args)
    } else if action == IMAGE_EFFECT_ACTION_RENDER {
        render(&s, effect, handle, in_args)
    } else {
        STAT_REPLY_DEFAULT
    }
}

// ---------------------------------------------------------------------------------------------
// Property helpers. Each wraps one suite call; the host copies strings it is given.

fn cstring(s: &str) -> CString {
    CString::new(s.replace('\0', "")).unwrap_or_default()
}

impl Suites {
    fn set_str(&self, p: OfxPropertySetHandle, name: &CStr, i: c_int, v: &CStr) {
        // SAFETY: `p` is a property set handed to us by the host; strings are NUL-terminated.
        unsafe { (self.prop.prop_set_string)(p, name.as_ptr(), i, v.as_ptr()) };
    }
    fn set_text(&self, p: OfxPropertySetHandle, name: &CStr, v: &str) {
        self.set_str(p, name, 0, &cstring(v));
    }
    fn set_int(&self, p: OfxPropertySetHandle, name: &CStr, i: c_int, v: c_int) {
        // SAFETY: as in `set_str`.
        unsafe { (self.prop.prop_set_int)(p, name.as_ptr(), i, v) };
    }
    fn set_double(&self, p: OfxPropertySetHandle, name: &CStr, i: c_int, v: f64) {
        // SAFETY: as in `set_str`.
        unsafe { (self.prop.prop_set_double)(p, name.as_ptr(), i, v) };
    }
    fn get_double(&self, p: OfxPropertySetHandle, name: &CStr, i: c_int) -> Option<f64> {
        let mut v = 0.0;
        // SAFETY: as in `set_str`; `v` outlives the call.
        (unsafe { (self.prop.prop_get_double)(p, name.as_ptr(), i, &mut v) } == STAT_OK)
            .then_some(v)
    }
    fn get_int(&self, p: OfxPropertySetHandle, name: &CStr, i: c_int) -> Option<c_int> {
        let mut v = 0;
        // SAFETY: as in `get_double`.
        (unsafe { (self.prop.prop_get_int)(p, name.as_ptr(), i, &mut v) } == STAT_OK).then_some(v)
    }
    fn get_rect(&self, p: OfxPropertySetHandle, name: &CStr) -> Option<[c_int; 4]> {
        let mut v = [0; 4];
        // SAFETY: as in `get_double`; the property has dimension 4.
        (unsafe { (self.prop.prop_get_int_n)(p, name.as_ptr(), 4, v.as_mut_ptr()) } == STAT_OK)
            .then_some(v)
    }
    fn get_ptr(&self, p: OfxPropertySetHandle, name: &CStr) -> Option<*mut c_void> {
        let mut v = null_mut();
        // SAFETY: as in `get_double`.
        (unsafe { (self.prop.prop_get_pointer)(p, name.as_ptr(), 0, &mut v) } == STAT_OK
            && !v.is_null())
        .then_some(v)
    }
    fn get_string(&self, p: OfxPropertySetHandle, name: &CStr) -> Option<&CStr> {
        let mut v: *mut c_char = null_mut();
        // SAFETY: as in `get_double`; the host keeps the returned string alive with the set.
        (unsafe { (self.prop.prop_get_string)(p, name.as_ptr(), 0, &mut v) } == STAT_OK
            && !v.is_null())
        .then(|| unsafe { CStr::from_ptr(v) })
    }
}

// ---------------------------------------------------------------------------------------------
// Describe.

fn describe(s: &Suites, effect: &dyn Effect, handle: OfxImageEffectHandle) -> OfxStatus {
    let mut p = null_mut();
    // SAFETY: `handle` is the descriptor the host passed with this action.
    if unsafe { (s.fx.get_property_set)(handle, &mut p) } != STAT_OK {
        return STAT_FAILED;
    }
    s.set_text(p, PROP_LABEL, effect.label());
    s.set_text(p, PROP_SHORT_LABEL, effect.label());
    s.set_text(p, PROP_LONG_LABEL, effect.label());
    s.set_text(p, PROP_PLUGIN_DESCRIPTION, effect.description());
    s.set_str(p, IMAGE_EFFECT_PLUGIN_PROP_GROUPING, 0, c"filmlook");
    s.set_str(
        p,
        IMAGE_EFFECT_PROP_SUPPORTED_CONTEXTS,
        0,
        IMAGE_EFFECT_CONTEXT_FILTER,
    );
    s.set_str(
        p,
        IMAGE_EFFECT_PROP_SUPPORTED_CONTEXTS,
        1,
        IMAGE_EFFECT_CONTEXT_GENERAL,
    );
    s.set_str(
        p,
        IMAGE_EFFECT_PROP_SUPPORTED_PIXEL_DEPTHS,
        0,
        BIT_DEPTH_FLOAT,
    );
    s.set_int(p, IMAGE_EFFECT_PROP_SUPPORTS_TILES, 0, 0);
    s.set_int(p, IMAGE_EFFECT_PROP_SUPPORTS_MULTI_RESOLUTION, 0, 0);
    let temporal = temporal(effect);
    s.set_int(
        p,
        IMAGE_EFFECT_PROP_TEMPORAL_CLIP_ACCESS,
        0,
        temporal as c_int,
    );
    // Temporal effects are correct in any order, and fastest played forwards.
    s.set_int(
        p,
        IMAGE_EFFECT_INSTANCE_PROP_SEQUENTIAL_RENDER,
        0,
        if temporal { 2 } else { 0 },
    );
    s.set_int(p, IMAGE_EFFECT_PLUGIN_PROP_HOST_FRAME_THREADING, 0, 0);
    s.set_str(
        p,
        IMAGE_EFFECT_PLUGIN_RENDER_THREAD_SAFETY,
        0,
        IMAGE_EFFECT_RENDER_FULLY_SAFE,
    );
    STAT_OK
}

fn describe_in_context(s: &Suites, effect: &dyn Effect, handle: OfxImageEffectHandle) -> OfxStatus {
    for clip in [SOURCE_CLIP, OUTPUT_CLIP] {
        let mut p = null_mut();
        // SAFETY: `handle` is the descriptor the host passed with this action.
        if unsafe { (s.fx.clip_define)(handle, clip.as_ptr(), &mut p) } != STAT_OK {
            return STAT_FAILED;
        }
        s.set_str(
            p,
            IMAGE_EFFECT_PROP_SUPPORTED_COMPONENTS,
            0,
            IMAGE_COMPONENT_RGBA,
        );
        s.set_str(
            p,
            IMAGE_EFFECT_PROP_SUPPORTED_COMPONENTS,
            1,
            IMAGE_COMPONENT_RGB,
        );
        s.set_int(p, IMAGE_EFFECT_PROP_SUPPORTS_TILES, 0, 0);
        if clip == SOURCE_CLIP && temporal(effect) {
            s.set_int(p, IMAGE_EFFECT_PROP_TEMPORAL_CLIP_ACCESS, 0, 1);
        }
    }
    let mut set = null_mut();
    // SAFETY: as above.
    if unsafe { (s.fx.get_param_set)(handle, &mut set) } != STAT_OK {
        return STAT_FAILED;
    }
    let mut groups: Vec<&str> = Vec::new();
    for d in effect.all_params() {
        let parent = if d.group.is_empty() {
            None
        } else {
            if !groups.contains(&d.group) {
                groups.push(d.group);
                let name = group_name(d.group);
                if let Some(g) = define(s, set, PARAM_TYPE_GROUP, &name) {
                    s.set_text(g, PROP_LABEL, d.group);
                    s.set_int(g, PARAM_PROP_GROUP_OPEN, 0, 1);
                }
            }
            Some(group_name(d.group))
        };
        if define_param(s, set, d, parent.as_deref()).is_none() {
            return STAT_FAILED;
        }
    }
    STAT_OK
}

fn group_name(label: &str) -> String {
    format!(
        "group_{}",
        label
            .to_ascii_lowercase()
            .replace(|c: char| !c.is_ascii_alphanumeric(), "_")
    )
}

fn define(
    s: &Suites,
    set: OfxParamSetHandle,
    kind: &CStr,
    name: &str,
) -> Option<OfxPropertySetHandle> {
    let mut p = null_mut();
    let name = cstring(name);
    // SAFETY: `set` is the descriptor's parameter set; strings are NUL-terminated.
    (unsafe { (s.param.param_define)(set, kind.as_ptr(), name.as_ptr(), &mut p) } == STAT_OK
        && !p.is_null())
    .then_some(p)
}

fn define_param(
    s: &Suites,
    set: OfxParamSetHandle,
    d: &ParamDesc,
    parent: Option<&str>,
) -> Option<()> {
    let kind = match d.kind {
        Kind::Double { .. } => PARAM_TYPE_DOUBLE,
        Kind::Int { .. } => PARAM_TYPE_INTEGER,
        Kind::Choice { .. } => PARAM_TYPE_CHOICE,
        Kind::Rgb { .. } => PARAM_TYPE_RGB,
    };
    let p = define(s, set, kind, d.id)?;
    s.set_text(p, PROP_LABEL, d.label);
    s.set_text(p, PARAM_PROP_HINT, d.hint);
    s.set_int(p, PARAM_PROP_ANIMATES, 0, 1);
    if let Some(parent) = parent {
        s.set_text(p, PARAM_PROP_PARENT, parent);
    }
    match d.kind {
        Kind::Double {
            default,
            min,
            max,
            display,
        } => {
            s.set_str(p, PARAM_PROP_DOUBLE_TYPE, 0, PARAM_DOUBLE_TYPE_PLAIN);
            s.set_double(p, PARAM_PROP_DEFAULT, 0, default);
            s.set_double(p, PARAM_PROP_MIN, 0, min);
            s.set_double(p, PARAM_PROP_MAX, 0, max);
            s.set_double(p, PARAM_PROP_DISPLAY_MIN, 0, display.0);
            s.set_double(p, PARAM_PROP_DISPLAY_MAX, 0, display.1);
            s.set_double(
                p,
                PARAM_PROP_INCREMENT,
                0,
                ((display.1 - display.0) / 100.0).max(1e-3),
            );
            s.set_int(p, PARAM_PROP_DIGITS, 0, 2);
        }
        Kind::Int { default, min, max } => {
            s.set_int(p, PARAM_PROP_DEFAULT, 0, default);
            s.set_int(p, PARAM_PROP_MIN, 0, min);
            s.set_int(p, PARAM_PROP_MAX, 0, max);
            s.set_int(p, PARAM_PROP_DISPLAY_MIN, 0, min);
            s.set_int(p, PARAM_PROP_DISPLAY_MAX, 0, max.min(1000));
        }
        Kind::Choice { options, default } => {
            for (i, o) in options.iter().enumerate() {
                s.set_str(p, PARAM_PROP_CHOICE_OPTION, i as c_int, &cstring(o));
            }
            s.set_int(p, PARAM_PROP_DEFAULT, 0, default as c_int);
            // Choices are discrete settings, not animated.
            s.set_int(p, PARAM_PROP_ANIMATES, 0, 0);
        }
        Kind::Rgb { default } => {
            for (i, c) in default.iter().enumerate() {
                s.set_double(p, PARAM_PROP_DEFAULT, i as c_int, *c);
            }
        }
    }
    Some(())
}

// ---------------------------------------------------------------------------------------------
// Render.

/// An image fetched from a clip, released when dropped.
struct Image<'a> {
    s: &'a Suites,
    props: OfxPropertySetHandle,
    data: *mut u8,
    bounds: [c_int; 4],
    row_bytes: isize,
    channels: usize,
}

impl Drop for Image<'_> {
    fn drop(&mut self) {
        // SAFETY: `props` came from clipGetImage and is released exactly once.
        unsafe { (self.s.fx.clip_release_image)(self.props) };
    }
}

impl<'a> Image<'a> {
    fn fetch(
        s: &'a Suites,
        effect: OfxImageEffectHandle,
        clip: &CStr,
        time: f64,
    ) -> Result<Self, OfxStatus> {
        let (mut c, mut cp) = (null_mut(), null_mut());
        // SAFETY: `effect` is the instance the host passed with the render action.
        if unsafe { (s.fx.clip_get_handle)(effect, clip.as_ptr(), &mut c, &mut cp) } != STAT_OK {
            return Err(STAT_FAILED);
        }
        let mut props = null_mut();
        // SAFETY: `c` is a valid clip handle; a null region asks for the whole image.
        if unsafe { (s.fx.clip_get_image)(c, time, null(), &mut props) } != STAT_OK
            || props.is_null()
        {
            return Err(STAT_FAILED);
        }
        // From here `props` is owned by the guard, so every early return releases it.
        let mut img = Image {
            s,
            props,
            data: null_mut(),
            bounds: [0; 4],
            row_bytes: 0,
            channels: 0,
        };
        if s.get_string(props, IMAGE_EFFECT_PROP_PIXEL_DEPTH) != Some(BIT_DEPTH_FLOAT) {
            return Err(STAT_ERR_UNSUPPORTED);
        }
        img.channels = match s.get_string(props, IMAGE_EFFECT_PROP_COMPONENTS) {
            Some(c) if c == IMAGE_COMPONENT_RGBA => 4,
            Some(c) if c == IMAGE_COMPONENT_RGB => 3,
            _ => return Err(STAT_ERR_UNSUPPORTED),
        };
        img.data = s.get_ptr(props, IMAGE_PROP_DATA).ok_or(STAT_FAILED)? as *mut u8;
        img.bounds = s.get_rect(props, IMAGE_PROP_BOUNDS).ok_or(STAT_FAILED)?;
        img.row_bytes = s
            .get_int(props, IMAGE_PROP_ROW_BYTES, 0)
            .ok_or(STAT_FAILED)? as isize;
        let [x1, y1, x2, y2] = img.bounds;
        if x2 < x1
            || y2 < y1
            || (img.row_bytes.unsigned_abs()) < (x2 - x1) as usize * img.channels * 4
        {
            return Err(STAT_FAILED);
        }
        Ok(img)
    }

    /// The pixels as a frame (RGB images get opaque alpha).
    fn to_frame(&self) -> Frame {
        let (w, h) = (self.width(), self.height());
        let mut px = Vec::with_capacity(w * h);
        for y in self.bounds[1]..self.bounds[3] {
            px.extend(self.row(y).chunks_exact(self.channels).map(|p| {
                [
                    p[0],
                    p[1],
                    p[2],
                    if self.channels == 4 { p[3] } else { 1.0 },
                ]
            }));
        }
        Frame { w, h, px }
    }

    fn width(&self) -> usize {
        (self.bounds[2] - self.bounds[0]) as usize
    }

    fn height(&self) -> usize {
        (self.bounds[3] - self.bounds[1]) as usize
    }

    /// Row `y` (in image coordinates, `bounds[1]..bounds[3]`) as floats.
    fn row(&self, y: c_int) -> &[f32] {
        let off = (y - self.bounds[1]) as isize * self.row_bytes;
        // SAFETY: `y` is inside the bounds, so the row lies inside the host's buffer, which holds
        // `width * channels` aligned floats per row and stays alive until the image is released.
        unsafe {
            std::slice::from_raw_parts(
                self.data.offset(off) as *const f32,
                self.width() * self.channels,
            )
        }
    }

    #[allow(clippy::mut_from_ref)]
    fn row_mut(&self, y: c_int) -> &mut [f32] {
        let off = (y - self.bounds[1]) as isize * self.row_bytes;
        // SAFETY: as in `row`; only the output image is written, one row at a time, and it is a
        // different buffer from the source.
        unsafe {
            std::slice::from_raw_parts_mut(
                self.data.offset(off) as *mut f32,
                self.width() * self.channels,
            )
        }
    }
}

fn read_values(s: &Suites, effect: &dyn Effect, handle: OfxImageEffectHandle, time: f64) -> Values {
    let params = effect.all_params();
    let mut values = Values::new(params.iter());
    let mut set = null_mut();
    // SAFETY: `handle` is the live instance.
    if unsafe { (s.fx.get_param_set)(handle, &mut set) } != STAT_OK {
        return values;
    }
    for d in params {
        let (mut h, mut hp) = (null_mut(), null_mut());
        let name = cstring(d.id);
        // SAFETY: `set` is the instance's parameter set.
        if unsafe { (s.param.param_get_handle)(set, name.as_ptr(), &mut h, &mut hp) } != STAT_OK {
            continue;
        }
        let get = s.param.param_get_value_at_time;
        // SAFETY: each call passes the out-pointers the parameter's type expects (double: one
        // double*, integer and choice: one int*, RGB: three double*), as the OpenFX spec says.
        let v = unsafe {
            match d.kind {
                Kind::Double { .. } => {
                    let mut x = 0.0f64;
                    (get(h, time, &mut x as *mut f64) == STAT_OK).then_some(Value::Double(x))
                }
                Kind::Int { .. } => {
                    let mut x: c_int = 0;
                    (get(h, time, &mut x as *mut c_int) == STAT_OK).then_some(Value::Int(x))
                }
                Kind::Choice { .. } => {
                    let mut x: c_int = 0;
                    (get(h, time, &mut x as *mut c_int) == STAT_OK)
                        .then_some(Value::Choice(x.max(0) as usize))
                }
                Kind::Rgb { .. } => {
                    let (mut r, mut g, mut b) = (0.0f64, 0.0f64, 0.0f64);
                    (get(
                        h,
                        time,
                        &mut r as *mut f64,
                        &mut g as *mut f64,
                        &mut b as *mut f64,
                    ) == STAT_OK)
                        .then_some(Value::Rgb([r, g, b]))
                }
            }
        };
        if let Some(v) = v {
            values.set(d.id, v);
        }
    }
    values
}

/// The effect's frame rate, as the host reports it (24 if it does not).
fn frame_rate(s: &Suites, handle: OfxImageEffectHandle) -> f64 {
    let mut p = null_mut();
    // SAFETY: `handle` is the live instance.
    if unsafe { (s.fx.get_property_set)(handle, &mut p) } != STAT_OK {
        return 24.0;
    }
    s.get_double(p, IMAGE_EFFECT_PROP_FRAME_RATE, 0)
        .filter(|f| f.is_finite() && *f > 0.0)
        .unwrap_or(24.0)
}

/// When the user picks a look, write every control the look sets, as one undoable edit.
fn instance_changed(
    s: &Suites,
    effect: &dyn Effect,
    handle: OfxImageEffectHandle,
    in_args: OfxPropertySetHandle,
) -> OfxStatus {
    if s.get_string(in_args, PROP_TYPE) != Some(TYPE_PARAMETER)
        || s.get_string(in_args, PROP_NAME)
            .and_then(|n| n.to_str().ok())
            != Some(LOOK_PARAM)
        || s.get_string(in_args, PROP_CHANGE_REASON) == Some(CHANGE_PLUGIN_EDITED)
    {
        return STAT_REPLY_DEFAULT;
    }
    let time = s.get_double(in_args, PROP_TIME, 0).unwrap_or(0.0);
    let mut set = null_mut();
    // SAFETY: `handle` is the live instance.
    if unsafe { (s.fx.get_param_set)(handle, &mut set) } != STAT_OK {
        return STAT_FAILED;
    }
    let param = |id: &str| {
        let (mut h, mut hp) = (null_mut(), null_mut());
        let name = cstring(id);
        // SAFETY: `set` is the instance's parameter set.
        (unsafe { (s.param.param_get_handle)(set, name.as_ptr(), &mut h, &mut hp) } == STAT_OK)
            .then_some(h)
    };
    let Some(look) = param(LOOK_PARAM) else {
        return STAT_FAILED;
    };
    let mut k: c_int = 0;
    // SAFETY: a choice parameter's value is read through one int*.
    if unsafe { (s.param.param_get_value_at_time)(look, time, &mut k as *mut c_int) } != STAT_OK {
        return STAT_FAILED;
    }
    let Some(preset) = (k as usize)
        .checked_sub(1)
        .and_then(|i| effect.presets().get(i))
    else {
        return STAT_OK;
    };
    let label = cstring(preset.name);
    // SAFETY: `set` is valid; the label is NUL-terminated and outlives the edit.
    unsafe { (s.param.param_edit_begin)(set, label.as_ptr()) };
    for (id, v) in effect.preset_values(preset) {
        let Some(h) = param(id) else { continue };
        let set_value = s.param.param_set_value;
        // SAFETY: each call passes the values the parameter's type expects (double: one double,
        // integer and choice: one int, RGB: three doubles), as the OpenFX spec says.
        unsafe {
            match v {
                Value::Double(x) => set_value(h, x),
                Value::Int(x) => set_value(h, x as c_int),
                Value::Choice(x) => set_value(h, x as c_int),
                Value::Rgb([r, g, b]) => set_value(h, r, g, b),
            };
        }
    }
    // SAFETY: closes the edit opened above.
    unsafe { (s.param.param_edit_end)(set) };
    STAT_OK
}

/// The source frames a render at `time` reads: from `frames_back` before it up to it.
fn frames_needed(
    s: &Suites,
    effect: &dyn Effect,
    handle: OfxImageEffectHandle,
    in_args: OfxPropertySetHandle,
    out_args: OfxPropertySetHandle,
) -> OfxStatus {
    if !temporal(effect) {
        return STAT_REPLY_DEFAULT;
    }
    let time = s.get_double(in_args, PROP_TIME, 0).unwrap_or(0.0);
    let back = effect.frames_back(&read_values(s, effect, handle, time)) as f64;
    s.set_double(out_args, FRAME_RANGE_SOURCE, 0, time - back);
    s.set_double(out_args, FRAME_RANGE_SOURCE, 1, time);
    STAT_OK
}

/// Other frames of the source clip, fetched from the host on request.
struct HostFrames<'a> {
    s: &'a Suites,
    handle: OfxImageEffectHandle,
    time: f64,
    index: i64,
    bounds: [c_int; 4],
}

impl FrameSource for HostFrames<'_> {
    fn frame(&self, index: i64) -> Option<Frame> {
        let img = Image::fetch(
            self.s,
            self.handle,
            SOURCE_CLIP,
            self.time + (index - self.index) as f64,
        )
        .ok()?;
        // Frames of another size or placement cannot line up with this one.
        (img.bounds == self.bounds).then(|| img.to_frame())
    }
}

fn render(
    s: &Suites,
    effect: &dyn Effect,
    handle: OfxImageEffectHandle,
    in_args: OfxPropertySetHandle,
) -> OfxStatus {
    let time = s.get_double(in_args, PROP_TIME, 0).unwrap_or(0.0);
    let Some(window) = s.get_rect(in_args, IMAGE_EFFECT_PROP_RENDER_WINDOW) else {
        return STAT_FAILED;
    };
    let src = match Image::fetch(s, handle, SOURCE_CLIP, time) {
        Ok(i) => i,
        Err(e) => return e,
    };
    let dst = match Image::fetch(s, handle, OUTPUT_CLIP, time) {
        Ok(i) => i,
        Err(e) => return e,
    };
    let values = read_values(s, effect, handle, time);

    let w = src.width();
    let mut frame = src.to_frame();
    // SAFETY: `handle` is the live instance.
    if unsafe { (s.fx.abort)(handle) } != 0 {
        return STAT_OK;
    }
    let index = time.round() as i64;
    let others = HostFrames {
        s,
        handle,
        time,
        index,
        bounds: src.bounds,
    };
    effect.process_with(
        &mut frame,
        &values,
        &RenderCx {
            frame_index: index,
            fps: frame_rate(s, handle),
            bottom_up: true,
        },
        &others,
    );

    // Write the render window, clipped to the output; pixels outside the source are transparent.
    let [wx1, wy1, wx2, wy2] = window;
    let (x1, x2) = (wx1.max(dst.bounds[0]), wx2.min(dst.bounds[2]));
    let (y1, y2) = (wy1.max(dst.bounds[1]), wy2.min(dst.bounds[3]));
    let ch = dst.channels;
    for y in y1..y2 {
        let out = dst.row_mut(y);
        for x in x1..x2 {
            let o = &mut out[(x - dst.bounds[0]) as usize * ch..][..ch];
            let inside =
                x >= src.bounds[0] && x < src.bounds[2] && y >= src.bounds[1] && y < src.bounds[3];
            let p = if inside {
                frame.px[(y - src.bounds[1]) as usize * w + (x - src.bounds[0]) as usize]
            } else {
                [0.0; 4]
            };
            o.copy_from_slice(&p[..ch]);
        }
    }
    STAT_OK
}

#[cfg(test)]
mod tests {
    #[test]
    fn one_plugin_per_effect() {
        assert_eq!(super::PLUGINS.len(), filmlook_core::effects().len());
    }
}
