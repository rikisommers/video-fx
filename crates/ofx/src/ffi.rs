//! The subset of the OpenFX C API this plugin uses, transcribed from the OpenFX headers
//! (BSD-3-Clause, Academy Software Foundation). `tests/check_ffi.sh` checks every string constant
//! here against the headers.

#![allow(non_camel_case_types, dead_code)]

use std::ffi::{c_char, c_double, c_int, c_uint, c_void};

pub type OfxStatus = c_int;
pub type OfxTime = c_double;
pub type OfxPropertySetHandle = *mut c_void;
pub type OfxImageEffectHandle = *mut c_void;
pub type OfxImageClipHandle = *mut c_void;
pub type OfxParamSetHandle = *mut c_void;
pub type OfxParamHandle = *mut c_void;

pub const STAT_OK: OfxStatus = 0;
pub const STAT_FAILED: OfxStatus = 1;
pub const STAT_ERR_FATAL: OfxStatus = 2;
pub const STAT_ERR_UNKNOWN: OfxStatus = 3;
pub const STAT_ERR_MISSING_HOST_FEATURE: OfxStatus = 4;
pub const STAT_ERR_UNSUPPORTED: OfxStatus = 5;
pub const STAT_ERR_BAD_HANDLE: OfxStatus = 9;
pub const STAT_REPLY_DEFAULT: OfxStatus = 14;

#[repr(C)]
pub struct OfxHost {
    pub host: OfxPropertySetHandle,
    pub fetch_suite: unsafe extern "C" fn(
        host: OfxPropertySetHandle,
        name: *const c_char,
        version: c_int,
    ) -> *const c_void,
}

pub type OfxPluginEntryPoint = unsafe extern "C" fn(
    action: *const c_char,
    handle: *const c_void,
    in_args: OfxPropertySetHandle,
    out_args: OfxPropertySetHandle,
) -> OfxStatus;

#[repr(C)]
pub struct OfxPlugin {
    pub plugin_api: *const c_char,
    pub api_version: c_int,
    pub plugin_identifier: *const c_char,
    pub plugin_version_major: c_uint,
    pub plugin_version_minor: c_uint,
    pub set_host: unsafe extern "C" fn(host: *mut OfxHost),
    pub main_entry: OfxPluginEntryPoint,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct OfxRectD {
    pub x1: c_double,
    pub y1: c_double,
    pub x2: c_double,
    pub y2: c_double,
}

type P = OfxPropertySetHandle;
type S = *const c_char;

#[repr(C)]
pub struct OfxPropertySuiteV1 {
    pub prop_set_pointer: unsafe extern "C" fn(P, S, c_int, *mut c_void) -> OfxStatus,
    pub prop_set_string: unsafe extern "C" fn(P, S, c_int, S) -> OfxStatus,
    pub prop_set_double: unsafe extern "C" fn(P, S, c_int, c_double) -> OfxStatus,
    pub prop_set_int: unsafe extern "C" fn(P, S, c_int, c_int) -> OfxStatus,
    pub prop_set_pointer_n: unsafe extern "C" fn(P, S, c_int, *const *mut c_void) -> OfxStatus,
    pub prop_set_string_n: unsafe extern "C" fn(P, S, c_int, *const S) -> OfxStatus,
    pub prop_set_double_n: unsafe extern "C" fn(P, S, c_int, *const c_double) -> OfxStatus,
    pub prop_set_int_n: unsafe extern "C" fn(P, S, c_int, *const c_int) -> OfxStatus,
    pub prop_get_pointer: unsafe extern "C" fn(P, S, c_int, *mut *mut c_void) -> OfxStatus,
    pub prop_get_string: unsafe extern "C" fn(P, S, c_int, *mut *mut c_char) -> OfxStatus,
    pub prop_get_double: unsafe extern "C" fn(P, S, c_int, *mut c_double) -> OfxStatus,
    pub prop_get_int: unsafe extern "C" fn(P, S, c_int, *mut c_int) -> OfxStatus,
    pub prop_get_pointer_n: unsafe extern "C" fn(P, S, c_int, *mut *mut c_void) -> OfxStatus,
    pub prop_get_string_n: unsafe extern "C" fn(P, S, c_int, *mut *mut c_char) -> OfxStatus,
    pub prop_get_double_n: unsafe extern "C" fn(P, S, c_int, *mut c_double) -> OfxStatus,
    pub prop_get_int_n: unsafe extern "C" fn(P, S, c_int, *mut c_int) -> OfxStatus,
    pub prop_reset: unsafe extern "C" fn(P, S) -> OfxStatus,
    pub prop_get_dimension: unsafe extern "C" fn(P, S, *mut c_int) -> OfxStatus,
}

/// Only the leading members this plugin calls; the host's table is longer.
#[repr(C)]
pub struct OfxImageEffectSuiteV1 {
    pub get_property_set: unsafe extern "C" fn(OfxImageEffectHandle, *mut P) -> OfxStatus,
    pub get_param_set:
        unsafe extern "C" fn(OfxImageEffectHandle, *mut OfxParamSetHandle) -> OfxStatus,
    pub clip_define: unsafe extern "C" fn(OfxImageEffectHandle, S, *mut P) -> OfxStatus,
    pub clip_get_handle:
        unsafe extern "C" fn(OfxImageEffectHandle, S, *mut OfxImageClipHandle, *mut P) -> OfxStatus,
    pub clip_get_property_set: unsafe extern "C" fn(OfxImageClipHandle, *mut P) -> OfxStatus,
    pub clip_get_image:
        unsafe extern "C" fn(OfxImageClipHandle, OfxTime, *const OfxRectD, *mut P) -> OfxStatus,
    pub clip_release_image: unsafe extern "C" fn(P) -> OfxStatus,
    pub clip_get_region_of_definition:
        unsafe extern "C" fn(OfxImageClipHandle, OfxTime, *mut OfxRectD) -> OfxStatus,
    pub abort: unsafe extern "C" fn(OfxImageEffectHandle) -> c_int,
}

/// Only the leading members this plugin calls; the host's table is longer.
#[repr(C)]
pub struct OfxParameterSuiteV1 {
    pub param_define: unsafe extern "C" fn(OfxParamSetHandle, S, S, *mut P) -> OfxStatus,
    pub param_get_handle:
        unsafe extern "C" fn(OfxParamSetHandle, S, *mut OfxParamHandle, *mut P) -> OfxStatus,
    pub param_set_get_property_set: unsafe extern "C" fn(OfxParamSetHandle, *mut P) -> OfxStatus,
    pub param_get_property_set: unsafe extern "C" fn(OfxParamHandle, *mut P) -> OfxStatus,
    pub param_get_value: unsafe extern "C" fn(OfxParamHandle, ...) -> OfxStatus,
    pub param_get_value_at_time: unsafe extern "C" fn(OfxParamHandle, OfxTime, ...) -> OfxStatus,
    pub param_get_derivative: unsafe extern "C" fn(OfxParamHandle, OfxTime, ...) -> OfxStatus,
    pub param_get_integral:
        unsafe extern "C" fn(OfxParamHandle, OfxTime, OfxTime, ...) -> OfxStatus,
    pub param_set_value: unsafe extern "C" fn(OfxParamHandle, ...) -> OfxStatus,
    pub param_set_value_at_time: unsafe extern "C" fn(OfxParamHandle, OfxTime, ...) -> OfxStatus,
    pub param_get_num_keys: unsafe extern "C" fn(OfxParamHandle, *mut c_uint) -> OfxStatus,
    pub param_get_key_time: unsafe extern "C" fn(OfxParamHandle, c_uint, *mut OfxTime) -> OfxStatus,
    pub param_get_key_index:
        unsafe extern "C" fn(OfxParamHandle, OfxTime, c_int, *mut c_int) -> OfxStatus,
    pub param_delete_key: unsafe extern "C" fn(OfxParamHandle, OfxTime) -> OfxStatus,
    pub param_delete_all_keys: unsafe extern "C" fn(OfxParamHandle) -> OfxStatus,
    pub param_copy:
        unsafe extern "C" fn(OfxParamHandle, OfxParamHandle, OfxTime, *const c_void) -> OfxStatus,
    pub param_edit_begin: unsafe extern "C" fn(OfxParamSetHandle, S) -> OfxStatus,
    pub param_edit_end: unsafe extern "C" fn(OfxParamSetHandle) -> OfxStatus,
}

macro_rules! cstrs {
    ($($name:ident = $val:literal;)*) => { $(pub const $name: &std::ffi::CStr = $val;)* };
}

cstrs! {
    // Suites and API.
    PROPERTY_SUITE = c"OfxPropertySuite";
    IMAGE_EFFECT_SUITE = c"OfxImageEffectSuite";
    PARAMETER_SUITE = c"OfxParameterSuite";
    IMAGE_EFFECT_PLUGIN_API = c"OfxImageEffectPluginAPI";

    // Actions.
    ACTION_LOAD = c"OfxActionLoad";
    ACTION_UNLOAD = c"OfxActionUnload";
    ACTION_DESCRIBE = c"OfxActionDescribe";
    ACTION_CREATE_INSTANCE = c"OfxActionCreateInstance";
    ACTION_DESTROY_INSTANCE = c"OfxActionDestroyInstance";
    IMAGE_EFFECT_ACTION_DESCRIBE_IN_CONTEXT = c"OfxImageEffectActionDescribeInContext";
    IMAGE_EFFECT_ACTION_RENDER = c"OfxImageEffectActionRender";

    // Effect properties.
    PROP_LABEL = c"OfxPropLabel";
    PROP_SHORT_LABEL = c"OfxPropShortLabel";
    PROP_LONG_LABEL = c"OfxPropLongLabel";
    PROP_PLUGIN_DESCRIPTION = c"OfxPropPluginDescription";
    PROP_TIME = c"OfxPropTime";
    IMAGE_EFFECT_PLUGIN_PROP_GROUPING = c"OfxImageEffectPluginPropGrouping";
    IMAGE_EFFECT_PROP_SUPPORTED_CONTEXTS = c"OfxImageEffectPropSupportedContexts";
    IMAGE_EFFECT_PROP_SUPPORTED_PIXEL_DEPTHS = c"OfxImageEffectPropSupportedPixelDepths";
    IMAGE_EFFECT_PROP_SUPPORTED_COMPONENTS = c"OfxImageEffectPropSupportedComponents";
    IMAGE_EFFECT_PROP_SUPPORTS_TILES = c"OfxImageEffectPropSupportsTiles";
    IMAGE_EFFECT_PROP_SUPPORTS_MULTI_RESOLUTION = c"OfxImageEffectPropSupportsMultiResolution";
    IMAGE_EFFECT_PROP_TEMPORAL_CLIP_ACCESS = c"OfxImageEffectPropTemporalClipAccess";
    IMAGE_EFFECT_PLUGIN_PROP_HOST_FRAME_THREADING = c"OfxImageEffectPluginPropHostFrameThreading";
    IMAGE_EFFECT_PLUGIN_RENDER_THREAD_SAFETY = c"OfxImageEffectPluginRenderThreadSafety";
    IMAGE_EFFECT_RENDER_FULLY_SAFE = c"OfxImageEffectRenderFullySafe";
    IMAGE_EFFECT_PROP_RENDER_WINDOW = c"OfxImageEffectPropRenderWindow";
    IMAGE_EFFECT_PROP_PIXEL_DEPTH = c"OfxImageEffectPropPixelDepth";
    IMAGE_EFFECT_PROP_COMPONENTS = c"OfxImageEffectPropComponents";

    // Contexts, depths, components.
    IMAGE_EFFECT_CONTEXT_FILTER = c"OfxImageEffectContextFilter";
    IMAGE_EFFECT_CONTEXT_GENERAL = c"OfxImageEffectContextGeneral";
    BIT_DEPTH_FLOAT = c"OfxBitDepthFloat";
    IMAGE_COMPONENT_RGBA = c"OfxImageComponentRGBA";
    IMAGE_COMPONENT_RGB = c"OfxImageComponentRGB";

    // Clips and images.
    SOURCE_CLIP = c"Source";
    OUTPUT_CLIP = c"Output";
    IMAGE_PROP_DATA = c"OfxImagePropData";
    IMAGE_PROP_BOUNDS = c"OfxImagePropBounds";
    IMAGE_PROP_ROW_BYTES = c"OfxImagePropRowBytes";

    // Parameters.
    PARAM_TYPE_DOUBLE = c"OfxParamTypeDouble";
    PARAM_TYPE_INTEGER = c"OfxParamTypeInteger";
    PARAM_TYPE_CHOICE = c"OfxParamTypeChoice";
    PARAM_TYPE_RGB = c"OfxParamTypeRGB";
    PARAM_TYPE_GROUP = c"OfxParamTypeGroup";
    PARAM_PROP_DEFAULT = c"OfxParamPropDefault";
    PARAM_PROP_MIN = c"OfxParamPropMin";
    PARAM_PROP_MAX = c"OfxParamPropMax";
    PARAM_PROP_DISPLAY_MIN = c"OfxParamPropDisplayMin";
    PARAM_PROP_DISPLAY_MAX = c"OfxParamPropDisplayMax";
    PARAM_PROP_HINT = c"OfxParamPropHint";
    PARAM_PROP_PARENT = c"OfxParamPropParent";
    PARAM_PROP_CHOICE_OPTION = c"OfxParamPropChoiceOption";
    PARAM_PROP_DOUBLE_TYPE = c"OfxParamPropDoubleType";
    PARAM_DOUBLE_TYPE_PLAIN = c"OfxParamDoubleTypePlain";
    PARAM_PROP_INCREMENT = c"OfxParamPropIncrement";
    PARAM_PROP_DIGITS = c"OfxParamPropDigits";
    PARAM_PROP_ANIMATES = c"OfxParamPropAnimates";
    PARAM_PROP_GROUP_OPEN = c"OfxParamPropGroupOpen";

    // Instance changes.
    ACTION_INSTANCE_CHANGED = c"OfxActionInstanceChanged";
    PROP_NAME = c"OfxPropName";
    PROP_TYPE = c"OfxPropType";
    TYPE_PARAMETER = c"OfxTypeParameter";
    PROP_CHANGE_REASON = c"OfxPropChangeReason";
    CHANGE_PLUGIN_EDITED = c"OfxChangePluginEdited";
    IMAGE_EFFECT_PROP_FRAME_RATE = c"OfxImageEffectPropFrameRate";

    // Effects that read other frames.
    IMAGE_EFFECT_ACTION_GET_FRAMES_NEEDED = c"OfxImageEffectActionGetFramesNeeded";
    IMAGE_EFFECT_INSTANCE_PROP_SEQUENTIAL_RENDER = c"OfxImageEffectInstancePropSequentialRender";
}
