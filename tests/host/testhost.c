/*
 * A minimal OpenFX host for testing the filmlook plugin without a full application.
 *
 * Compiled against the official OpenFX headers, it loads the plugin binary with dlopen and drives
 * every plugin in it through Load, Describe, DescribeInContext (Filter), CreateInstance, Render,
 * DestroyInstance and Unload, the way an editing host does. It then checks the rendered pixels:
 *
 *   - every output pixel is finite;
 *   - a mid-grey patch comes back close to mid-grey (the effect keeps grey balance);
 *   - for Film Print, pixels next to a bright highlight are redder than the background (halation);
 *   - pixels outside the render window are left untouched (the plugin honours the window);
 *   - RGBA and RGB images, image bounds that do not start at 0, and padded rows all work;
 *   - picking each Look (InstanceChanged) sets the controls in one edit and renders cleanly.
 *
 * usage: testhost <plugin.ofx> [out.ppm]
 */
#include <dlfcn.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ofxCore.h"
#include "ofxImageEffect.h"
#include "ofxParam.h"
#include "ofxProperty.h"

/* ---------------------------------------------------------------- property sets */

#define MAXV 32
typedef struct {
  char name[96];
  int count;
  double d[MAXV];
  int i[MAXV];
  void *p[MAXV];
  char *s[MAXV];
} Prop;

typedef struct {
  Prop props[128];
  int n;
} PropSet;

static Prop *find(PropSet *ps, const char *name, int create) {
  for (int k = 0; k < ps->n; k++)
    if (!strcmp(ps->props[k].name, name)) return &ps->props[k];
  if (!create || ps->n >= 128) return NULL;
  Prop *p = &ps->props[ps->n++];
  memset(p, 0, sizeof *p);
  snprintf(p->name, sizeof p->name, "%s", name);
  return p;
}

#define PS(h) ((PropSet *)(h))
#define SETTER(fn, field, T, conv)                                                         \
  static OfxStatus fn(OfxPropertySetHandle h, const char *name, int idx, T v) {            \
    if (!h || idx < 0 || idx >= MAXV) return kOfxStatErrBadIndex;                          \
    Prop *p = find(PS(h), name, 1);                                                        \
    if (!p) return kOfxStatErrMemory;                                                      \
    p->field[idx] = conv;                                                                  \
    if (idx + 1 > p->count) p->count = idx + 1;                                            \
    return kOfxStatOK;                                                                     \
  }
SETTER(setPointer, p, void *, v)
SETTER(setString, s, const char *, strdup(v ? v : ""))
SETTER(setDouble, d, double, v)
SETTER(setInt, i, int, v)

#define GETTER(fn, field, T)                                                               \
  static OfxStatus fn(OfxPropertySetHandle h, const char *name, int idx, T *v) {           \
    Prop *p = h ? find(PS(h), name, 0) : NULL;                                             \
    if (!p) return kOfxStatErrUnknown;                                                     \
    if (idx < 0 || idx >= p->count) return kOfxStatErrBadIndex;                            \
    *v = p->field[idx];                                                                    \
    return kOfxStatOK;                                                                     \
  }
GETTER(getPointer, p, void *)
GETTER(getString, s, char *)
GETTER(getDouble, d, double)
GETTER(getInt, i, int)

#define SETTER_N(fn, single, T)                                                            \
  static OfxStatus fn(OfxPropertySetHandle h, const char *name, int count, T v) {          \
    for (int k = 0; k < count; k++) {                                                      \
      OfxStatus st = single(h, name, k, v[k]);                                             \
      if (st) return st;                                                                   \
    }                                                                                      \
    return kOfxStatOK;                                                                     \
  }
SETTER_N(setPointerN, setPointer, void *const *)
SETTER_N(setStringN, setString, const char *const *)
SETTER_N(setDoubleN, setDouble, const double *)
SETTER_N(setIntN, setInt, const int *)

#define GETTER_N(fn, single, T)                                                            \
  static OfxStatus fn(OfxPropertySetHandle h, const char *name, int count, T *v) {         \
    for (int k = 0; k < count; k++) {                                                      \
      OfxStatus st = single(h, name, k, &v[k]);                                            \
      if (st) return st;                                                                   \
    }                                                                                      \
    return kOfxStatOK;                                                                     \
  }
GETTER_N(getPointerN, getPointer, void *)
GETTER_N(getStringN, getString, char *)
GETTER_N(getDoubleN, getDouble, double)
GETTER_N(getIntN, getInt, int)

static OfxStatus propReset(OfxPropertySetHandle h, const char *name) { return kOfxStatOK; }
static OfxStatus propGetDimension(OfxPropertySetHandle h, const char *name, int *count) {
  Prop *p = h ? find(PS(h), name, 0) : NULL;
  if (!p) return kOfxStatErrUnknown;
  *count = p->count;
  return kOfxStatOK;
}

static OfxPropertySuiteV1 propSuite = {
    setPointer,  setString,  setDouble,  setInt,  setPointerN, setStringN, setDoubleN, setIntN,  getPointer,
    getString,   getDouble,  getInt,     getPointerN, getStringN, getDoubleN, getIntN, propReset, propGetDimension,
};

/* ---------------------------------------------------------------- effect, clips, params */

typedef struct {
  char name[64];
  char type[64];
  PropSet props;
} Param;

typedef struct {
  Param params[96];
  int n;
  PropSet props;
} ParamSet;

typedef struct {
  char name[32];
  PropSet props;
  /* Image served for this clip. */
  PropSet image;
  float *buffer;
} Clip;

typedef struct {
  PropSet props;
  ParamSet params;
  Clip clips[4];
  int nclips;
} Effect;

static OfxStatus getPropertySet(OfxImageEffectHandle e, OfxPropertySetHandle *p) {
  *p = (OfxPropertySetHandle) & ((Effect *)e)->props;
  return kOfxStatOK;
}
static OfxStatus getParamSet(OfxImageEffectHandle e, OfxParamSetHandle *p) {
  *p = (OfxParamSetHandle) & ((Effect *)e)->params;
  return kOfxStatOK;
}
static Clip *findClip(Effect *e, const char *name) {
  for (int k = 0; k < e->nclips; k++)
    if (!strcmp(e->clips[k].name, name)) return &e->clips[k];
  return NULL;
}
static OfxStatus clipDefine(OfxImageEffectHandle eh, const char *name, OfxPropertySetHandle *p) {
  Effect *e = (Effect *)eh;
  if (findClip(e, name)) return kOfxStatErrExists;
  Clip *c = &e->clips[e->nclips++];
  memset(c, 0, sizeof *c);
  snprintf(c->name, sizeof c->name, "%s", name);
  *p = (OfxPropertySetHandle)&c->props;
  return kOfxStatOK;
}
static OfxStatus clipGetHandle(OfxImageEffectHandle eh, const char *name, OfxImageClipHandle *clip, OfxPropertySetHandle *p) {
  Clip *c = findClip((Effect *)eh, name);
  if (!c) return kOfxStatErrUnknown;
  *clip = (OfxImageClipHandle)c;
  if (p) *p = (OfxPropertySetHandle)&c->props;
  return kOfxStatOK;
}
static OfxStatus clipGetPropertySet(OfxImageClipHandle c, OfxPropertySetHandle *p) {
  *p = (OfxPropertySetHandle) & ((Clip *)c)->props;
  return kOfxStatOK;
}
static int imagesOut = 0;
/* Earliest time any image was asked for, and how many distinct fetches, since the last reset. */
static double earliestFetch = 1e9;
static int fetches = 0;
static OfxStatus clipGetImage(OfxImageClipHandle c, OfxTime t, const OfxRectD *region, OfxPropertySetHandle *img) {
  Clip *clip = (Clip *)c;
  if (!clip->buffer) return kOfxStatFailed;
  if (t < earliestFetch) earliestFetch = t;
  fetches++;
  imagesOut++;
  *img = (OfxPropertySetHandle)&clip->image;
  return kOfxStatOK;
}
static OfxStatus clipReleaseImage(OfxPropertySetHandle img) {
  imagesOut--;
  return kOfxStatOK;
}
static OfxStatus clipGetRegionOfDefinition(OfxImageClipHandle c, OfxTime t, OfxRectD *r) { return kOfxStatErrUnsupported; }
static int abortFn(OfxImageEffectHandle e) { return 0; }

static OfxImageEffectSuiteV1 fxSuite = {getPropertySet, getParamSet,  clipDefine, clipGetHandle,
                                        clipGetPropertySet, clipGetImage, clipReleaseImage,
                                        clipGetRegionOfDefinition, abortFn};

static OfxStatus paramDefine(OfxParamSetHandle sh, const char *type, const char *name, OfxPropertySetHandle *p) {
  ParamSet *s = (ParamSet *)sh;
  for (int k = 0; k < s->n; k++)
    if (!strcmp(s->params[k].name, name)) return kOfxStatErrExists;
  Param *q = &s->params[s->n++];
  memset(q, 0, sizeof *q);
  snprintf(q->name, sizeof q->name, "%s", name);
  snprintf(q->type, sizeof q->type, "%s", type);
  *p = (OfxPropertySetHandle)&q->props;
  return kOfxStatOK;
}
static OfxStatus paramGetHandle(OfxParamSetHandle sh, const char *name, OfxParamHandle *h, OfxPropertySetHandle *p) {
  ParamSet *s = (ParamSet *)sh;
  for (int k = 0; k < s->n; k++)
    if (!strcmp(s->params[k].name, name)) {
      *h = (OfxParamHandle)&s->params[k];
      if (p) *p = (OfxPropertySetHandle)&s->params[k].props;
      return kOfxStatOK;
    }
  return kOfxStatErrUnknown;
}
static OfxStatus paramSetGetPropertySet(OfxParamSetHandle s, OfxPropertySetHandle *p) { return kOfxStatErrUnsupported; }
static OfxStatus paramGetPropertySet(OfxParamHandle h, OfxPropertySetHandle *p) {
  *p = (OfxPropertySetHandle) & ((Param *)h)->props;
  return kOfxStatOK;
}
/* Values are the declared defaults; a test can override one by setting "testValue" on the param. */
static OfxStatus valueOf(Param *q, va_list ap) {
  Prop *def = find(&q->props, kOfxParamPropDefault, 0);
  Prop *ovr = find(&q->props, "testValue", 0);
  Prop *src = ovr ? ovr : def;
  if (!src) return kOfxStatErrUnknown;
  if (!strcmp(q->type, kOfxParamTypeDouble)) {
    *va_arg(ap, double *) = src->d[0];
  } else if (!strcmp(q->type, kOfxParamTypeInteger) || !strcmp(q->type, kOfxParamTypeChoice)) {
    *va_arg(ap, int *) = src->i[0];
  } else if (!strcmp(q->type, kOfxParamTypeRGB)) {
    for (int k = 0; k < 3; k++) *va_arg(ap, double *) = src->d[k];
  } else {
    return kOfxStatErrUnsupported;
  }
  return kOfxStatOK;
}
static OfxStatus paramGetValue(OfxParamHandle h, ...) {
  va_list ap;
  va_start(ap, h);
  OfxStatus st = valueOf((Param *)h, ap);
  va_end(ap);
  return st;
}
static OfxStatus paramGetValueAtTime(OfxParamHandle h, OfxTime t, ...) {
  va_list ap;
  va_start(ap, t);
  OfxStatus st = valueOf((Param *)h, ap);
  va_end(ap);
  return st;
}
/* Values a plugin sets are stored as "testValue", which later reads return. */
static int valuesSet = 0;
static OfxStatus paramSetValue(OfxParamHandle h, ...) {
  Param *q = (Param *)h;
  OfxPropertySetHandle ps = (OfxPropertySetHandle)&q->props;
  va_list ap;
  va_start(ap, h);
  if (!strcmp(q->type, kOfxParamTypeDouble)) {
    setDouble(ps, "testValue", 0, va_arg(ap, double));
  } else if (!strcmp(q->type, kOfxParamTypeInteger) || !strcmp(q->type, kOfxParamTypeChoice)) {
    setInt(ps, "testValue", 0, va_arg(ap, int));
  } else if (!strcmp(q->type, kOfxParamTypeRGB)) {
    for (int k = 0; k < 3; k++) setDouble(ps, "testValue", k, va_arg(ap, double));
  } else {
    va_end(ap);
    return kOfxStatErrUnsupported;
  }
  va_end(ap);
  valuesSet++;
  return kOfxStatOK;
}
static int editDepth = 0;
static OfxStatus paramEditBegin(OfxParamSetHandle s, const char *name) {
  editDepth++;
  return kOfxStatOK;
}
static OfxStatus paramEditEnd(OfxParamSetHandle s) {
  editDepth--;
  return kOfxStatOK;
}
static OfxParameterSuiteV1 paramSuite = {
    .paramDefine = paramDefine,
    .paramGetHandle = paramGetHandle,
    .paramSetGetPropertySet = paramSetGetPropertySet,
    .paramGetPropertySet = paramGetPropertySet,
    .paramGetValue = paramGetValue,
    .paramGetValueAtTime = paramGetValueAtTime,
    .paramSetValue = paramSetValue,
    .paramEditBegin = paramEditBegin,
    .paramEditEnd = paramEditEnd,
};

/* ---------------------------------------------------------------- host */

static PropSet hostProps;
static const void *fetchSuite(OfxPropertySetHandle host, const char *name, int version) {
  if (version != 1) return NULL;
  if (!strcmp(name, kOfxPropertySuite)) return &propSuite;
  if (!strcmp(name, kOfxImageEffectSuite)) return &fxSuite;
  if (!strcmp(name, kOfxParameterSuite)) return &paramSuite;
  return NULL;
}
static OfxHost host = {(OfxPropertySetHandle)&hostProps, fetchSuite};

static int failures = 0;
#define CHECK(cond, ...)                                                                   \
  do {                                                                                     \
    if (!(cond)) {                                                                         \
      fprintf(stderr, "FAIL: " __VA_ARGS__);                                               \
      fputc('\n', stderr);                                                                 \
      failures++;                                                                          \
    }                                                                                      \
  } while (0)

static const char *str(PropSet *ps, const char *name, int idx) {
  Prop *p = find(ps, name, 0);
  return p && idx < p->count ? p->s[idx] : NULL;
}

/* Image layout for one render case. */
typedef struct {
  int x1, y1, x2, y2; /* bounds */
  int channels;       /* 3 or 4 */
  int pad;            /* extra floats per row */
} Layout;

static void serveImage(Clip *c, Layout L, float *buf) {
  PropSet *img = &c->image;
  memset(img, 0, sizeof *img);
  c->buffer = buf;
  int w = L.x2 - L.x1;
  setPointer((OfxPropertySetHandle)img, kOfxImagePropData, 0, buf);
  int b[4] = {L.x1, L.y1, L.x2, L.y2};
  setIntN((OfxPropertySetHandle)img, kOfxImagePropBounds, 4, b);
  setInt((OfxPropertySetHandle)img, kOfxImagePropRowBytes, 0, (int)((w * L.channels + L.pad) * sizeof(float)));
  setString((OfxPropertySetHandle)img, kOfxImageEffectPropPixelDepth, 0, kOfxBitDepthFloat);
  setString((OfxPropertySetHandle)img, kOfxImageEffectPropComponents, 0,
            L.channels == 4 ? kOfxImageComponentRGBA : kOfxImageComponentRGB);
}

static float *px(float *buf, Layout L, int x, int y) {
  int stride = (L.x2 - L.x1) * L.channels + L.pad;
  return buf + (size_t)(y - L.y1) * stride + (size_t)(x - L.x1) * L.channels;
}

/* Rec.709 gamma 2.4 encoding, the plugin's default input encoding. */
static float enc(float v) { return powf(v, 1.0f / 2.4f); }

static void runCase(OfxPlugin *pl, Effect *fx, Layout L, int windowInset, const char *ppm, int expectHalation, int expectGrey) {
  int w = L.x2 - L.x1, h = L.y2 - L.y1;
  size_t n = (size_t)h * (w * L.channels + L.pad);
  float *src = calloc(n, sizeof(float)), *dst = malloc(n * sizeof(float));
  for (size_t k = 0; k < n; k++) dst[k] = -12345.0f; /* sentinel: must stay outside the window */
  /* Left half mid grey, right half dark with a bright square near its centre. */
  int hx = L.x1 + 3 * w / 4, hy = L.y1 + h / 2, hs = h / 20 + 1;
  for (int y = L.y1; y < L.y2; y++)
    for (int x = L.x1; x < L.x2; x++) {
      float *p = px(src, L, x, y);
      float v = x < L.x1 + w / 2 ? enc(0.18f) : enc(0.02f);
      if (abs(x - hx) <= hs && abs(y - hy) <= hs) v = 1.0f;
      p[0] = p[1] = p[2] = v;
      if (L.channels == 4) p[3] = 1.0f;
    }
  serveImage(findClip(fx, kOfxImageEffectSimpleSourceClipName), L, src);
  serveImage(findClip(fx, kOfxImageEffectOutputClipName), L, dst);

  PropSet in;
  memset(&in, 0, sizeof in);
  setDouble((OfxPropertySetHandle)&in, kOfxPropTime, 0, 12.0);
  double scale[2] = {1, 1};
  setDoubleN((OfxPropertySetHandle)&in, kOfxImageEffectPropRenderScale, 2, scale);
  int win[4] = {L.x1 + windowInset, L.y1 + windowInset, L.x2 - windowInset, L.y2 - windowInset};
  setIntN((OfxPropertySetHandle)&in, kOfxImageEffectPropRenderWindow, 4, win);
  setString((OfxPropertySetHandle)&in, kOfxImageEffectPropFieldToRender, 0, kOfxImageFieldNone);

  OfxStatus st = pl->mainEntry(kOfxImageEffectActionRender, fx, (OfxPropertySetHandle)&in, NULL);
  CHECK(st == kOfxStatOK, "render returned %d (%dx%d, %d channels)", st, w, h, L.channels);
  CHECK(imagesOut == 0, "%d images not released", imagesOut);

  int nonfinite = 0, untouched_inside = 0, touched_outside = 0;
  double grey[3] = {0}, ring[3] = {0}, bg[3] = {0};
  int ng = 0, nr = 0, nb = 0;
  for (int y = L.y1; y < L.y2; y++)
    for (int x = L.x1; x < L.x2; x++) {
      float *p = px(dst, L, x, y);
      int inside = x >= win[0] && x < win[2] && y >= win[1] && y < win[3];
      if (!inside) {
        if (p[0] != -12345.0f) touched_outside++;
        continue;
      }
      if (p[0] == -12345.0f) untouched_inside++;
      for (int c = 0; c < L.channels; c++)
        if (!isfinite(p[c])) nonfinite++;
      /* Mid-grey sample: a block in the left half, away from edges. */
      if (x > L.x1 + w / 8 && x < L.x1 + 3 * w / 8 && y > L.y1 + h / 4 && y < L.y1 + 3 * h / 4) {
        for (int c = 0; c < 3; c++) grey[c] += powf(p[c], 2.4f);
        ng++;
      }
      /* Ring just outside the highlight, and far background. */
      int dx = abs(x - hx), dy = abs(y - hy);
      if (dx > hs + 1 && dx <= hs + 4 && dy <= hs) {
        for (int c = 0; c < 3; c++) ring[c] += powf(p[c], 2.4f);
        nr++;
      }
      if (x > L.x1 + w / 2 + 2 && x < L.x1 + w / 2 + 2 + w / 16 && y < L.y1 + h / 8 + 3 && y > L.y1 + 2) {
        for (int c = 0; c < 3; c++) bg[c] += powf(p[c], 2.4f);
        nb++;
      }
    }
  CHECK(nonfinite == 0, "%d non-finite output values", nonfinite);
  CHECK(untouched_inside == 0, "%d pixels inside the render window not written", untouched_inside);
  CHECK(touched_outside == 0, "%d pixels outside the render window written", touched_outside);
  if (expectGrey && ng) {
    for (int c = 0; c < 3; c++) grey[c] /= ng;
    printf("    grey in 0.180 -> out %.3f %.3f %.3f (linear)\n", grey[0], grey[1], grey[2]);
    for (int c = 0; c < 3; c++) CHECK(fabs(grey[c] - 0.18) < 0.02, "grey channel %d drifted to %.4f", c, grey[c]);
  }
  if (expectHalation && nr && nb) {
    for (int c = 0; c < 3; c++) {
      ring[c] /= nr;
      bg[c] /= nb;
    }
    printf("    next to highlight %.4f %.4f %.4f | background %.4f %.4f %.4f\n", ring[0], ring[1], ring[2], bg[0], bg[1], bg[2]);
    CHECK(ring[0] > bg[0] * 1.2 && ring[0] > ring[2], "no red halation next to the highlight");
  }
  if (ppm) {
    FILE *f = fopen(ppm, "wb");
    if (f) {
      fprintf(f, "P6 %d %d 255\n", w, h);
      for (int y = L.y2 - 1; y >= L.y1; y--) /* OpenFX rows go bottom-up */
        for (int x = L.x1; x < L.x2; x++) {
          float *p = px(dst, L, x, y);
          for (int c = 0; c < 3; c++) {
            float v = p[0] == -12345.0f ? 0 : p[c];
            fputc((int)(fminf(fmaxf(v, 0), 1) * 255 + 0.5f), f);
          }
        }
      fclose(f);
      printf("    wrote %s\n", ppm);
    }
  }
  free(src);
  free(dst);
}

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s <plugin.ofx> [out.ppm]\n", argv[0]);
    return 2;
  }
  void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!lib) {
    fprintf(stderr, "dlopen: %s\n", dlerror());
    return 1;
  }
  int (*count)(void) = (int (*)(void))dlsym(lib, "OfxGetNumberOfPlugins");
  OfxPlugin *(*get)(int) = (OfxPlugin * (*)(int)) dlsym(lib, "OfxGetPlugin");
  CHECK(count && get, "missing OfxGetNumberOfPlugins / OfxGetPlugin");
  if (!count || !get) return 1;
  int np = count();
  printf("%d plugin(s)\n", np);
  CHECK(np > 0, "no plugins");
  CHECK(get(np) == NULL, "OfxGetPlugin(%d) should be NULL", np);

  for (int i = 0; i < np; i++) {
    OfxPlugin *pl = get(i);
    printf("[%d] %s (api %s v%d, plugin v%u.%u)\n", i, pl->pluginIdentifier, pl->pluginApi, pl->apiVersion,
           pl->pluginVersionMajor, pl->pluginVersionMinor);
    CHECK(!strcmp(pl->pluginApi, kOfxImageEffectPluginApi), "wrong plugin API");
    pl->setHost(&host);
    CHECK(pl->mainEntry(kOfxActionLoad, NULL, NULL, NULL) == kOfxStatOK, "load failed");

    Effect *desc = calloc(1, sizeof(Effect));
    CHECK(pl->mainEntry(kOfxActionDescribe, desc, NULL, NULL) == kOfxStatOK, "describe failed");
    printf("    label \"%s\", group \"%s\", contexts %s %s, depth %s\n", str(&desc->props, kOfxPropLabel, 0),
           str(&desc->props, kOfxImageEffectPluginPropGrouping, 0),
           str(&desc->props, kOfxImageEffectPropSupportedContexts, 0),
           str(&desc->props, kOfxImageEffectPropSupportedContexts, 1),
           str(&desc->props, kOfxImageEffectPropSupportedPixelDepths, 0));

    PropSet ctxArgs;
    memset(&ctxArgs, 0, sizeof ctxArgs);
    setString((OfxPropertySetHandle)&ctxArgs, kOfxImageEffectPropContext, 0, kOfxImageEffectContextFilter);
    CHECK(pl->mainEntry(kOfxImageEffectActionDescribeInContext, desc, (OfxPropertySetHandle)&ctxArgs, NULL) == kOfxStatOK,
          "describe in context failed");
    CHECK(findClip(desc, kOfxImageEffectSimpleSourceClipName) && findClip(desc, kOfxImageEffectOutputClipName),
          "Source/Output clips not defined");
    printf("    %d parameters:", desc->params.n);
    for (int k = 0; k < desc->params.n; k++) {
      Param *q = &desc->params.params[k];
      const char *parent = str(&q->props, kOfxParamPropParent, 0);
      CHECK(str(&q->props, kOfxPropLabel, 0) != NULL, "param %s has no label", q->name);
      if (parent) {
        OfxParamHandle ph;
        CHECK(paramGetHandle((OfxParamSetHandle)&desc->params, parent, &ph, NULL) == kOfxStatOK,
              "param %s has unknown parent %s", q->name, parent);
      }
      printf(" %s", q->name);
    }
    printf("\n");

    /* The instance starts from the descriptor's definitions, as hosts do. */
    Effect *inst = desc;
    CHECK(pl->mainEntry(kOfxActionCreateInstance, inst, NULL, NULL) == kOfxStatOK, "create instance failed");

    Layout cases[] = {
        {0, 0, 320, 180, 4, 0},       /* RGBA, plain */
        {-40, 16, 280, 196, 3, 5},    /* RGB, offset bounds, padded rows */
    };
    for (int c = 0; c < 2; c++) {
      printf("  case %d: %dx%d %s%s\n", c, cases[c].x2 - cases[c].x1, cases[c].y2 - cases[c].y1,
             cases[c].channels == 4 ? "RGBA" : "RGB", cases[c].pad ? ", padded rows, offset bounds" : "");
      runCase(pl, inst, cases[c], c == 1 ? 7 : 0, c == 0 && argc > 2 && i == 0 ? argv[2] : NULL,
              strstr(pl->pluginIdentifier, "FilmPrint") != NULL,
              /* A palette effect recolours grey by design. */
              strstr(pl->pluginIdentifier, "ChromaMap") == NULL);
    }

    /* Effects that read other frames: they must say so, ask for a range ending at the current
       frame, and release every earlier frame they fetch. */
    Prop *temporalProp = find(&desc->props, kOfxImageEffectPropTemporalClipAccess, 0);
    int temporal = temporalProp && temporalProp->i[0];
    if (temporal) {
      PropSet in, out;
      memset(&in, 0, sizeof in);
      memset(&out, 0, sizeof out);
      setDouble((OfxPropertySetHandle)&in, kOfxPropTime, 0, 100.0);
      OfxStatus st = pl->mainEntry(kOfxImageEffectActionGetFramesNeeded, inst, (OfxPropertySetHandle)&in,
                                   (OfxPropertySetHandle)&out);
      Prop *range = find(&out, "OfxImageClipPropFrameRange_Source", 0);
      CHECK(st == kOfxStatOK && range && range->count >= 2, "frames needed not answered (%d)", st);
      if (range) {
        CHECK(range->d[0] < 100.0 && range->d[1] == 100.0, "frames needed %g..%g", range->d[0], range->d[1]);
        printf("  frames needed at 100: %g..%g\n", range->d[0], range->d[1]);
      }
      /* Interval 2 from frame 0: a render at 12 starts at 12, whose reference is 11. */
      Param *trig = NULL;
      OfxParamHandle h;
      if (paramGetHandle((OfxParamSetHandle)&inst->params, "trigger", &h, NULL) == kOfxStatOK) trig = (Param *)h;
      OfxParamHandle iv;
      if (trig && paramGetHandle((OfxParamSetHandle)&inst->params, "interval", &iv, NULL) == kOfxStatOK) {
        setInt((OfxPropertySetHandle)&trig->props, "testValue", 0, 1);
        setInt((OfxPropertySetHandle) & ((Param *)iv)->props, "testValue", 0, 5);
        earliestFetch = 1e9;
        fetches = 0;
        Layout small = {0, 0, 96, 54, 4, 0};
        runCase(pl, inst, small, 0, NULL, 0, 0);
        CHECK(earliestFetch < 12.0, "temporal render read no earlier frame (earliest %g)", earliestFetch);
        printf("  temporal render: %d fetches, earliest t=%g, all released\n", fetches, earliestFetch);
      }
    } else {
      CHECK(find(&desc->props, kOfxImageEffectPropTemporalClipAccess, 0) != NULL, "temporal access not stated");
    }

    /* Looks: picking each one must write controls (as one edit) and render cleanly. */
    OfxParamHandle look;
    if (paramGetHandle((OfxParamSetHandle)&inst->params, "look", &look, NULL) == kOfxStatOK) {
      Prop *opts = find(&((Param *)look)->props, kOfxParamPropChoiceOption, 0);
      int nlooks = opts ? opts->count : 0;
      printf("  %d looks:", nlooks - 1);
      for (int k = 1; k < nlooks; k++) {
        setInt((OfxPropertySetHandle) & ((Param *)look)->props, "testValue", 0, k);
        PropSet ch;
        memset(&ch, 0, sizeof ch);
        setString((OfxPropertySetHandle)&ch, kOfxPropType, 0, kOfxTypeParameter);
        setString((OfxPropertySetHandle)&ch, kOfxPropName, 0, "look");
        setString((OfxPropertySetHandle)&ch, kOfxPropChangeReason, 0, kOfxChangeUserEdited);
        setDouble((OfxPropertySetHandle)&ch, kOfxPropTime, 0, 0.0);
        valuesSet = 0;
        OfxStatus st = pl->mainEntry(kOfxActionInstanceChanged, inst, (OfxPropertySetHandle)&ch, NULL);
        CHECK(st == kOfxStatOK, "instance changed for look %d returned %d", k, st);
        CHECK(valuesSet > 10, "look %d set only %d controls", k, valuesSet);
        CHECK(editDepth == 0, "look %d left an edit open", k);
        printf(" %s", opts->s[k]);
        fflush(stdout);
        Layout small = {0, 0, 192, 108, 4, 0};
        runCase(pl, inst, small, 0, NULL, 0, 0);
      }
      printf("\n");
      /* A change the plugin made itself must not re-apply the look. */
      PropSet ch;
      memset(&ch, 0, sizeof ch);
      setString((OfxPropertySetHandle)&ch, kOfxPropType, 0, kOfxTypeParameter);
      setString((OfxPropertySetHandle)&ch, kOfxPropName, 0, "look");
      setString((OfxPropertySetHandle)&ch, kOfxPropChangeReason, 0, kOfxChangePluginEdited);
      valuesSet = 0;
      pl->mainEntry(kOfxActionInstanceChanged, inst, (OfxPropertySetHandle)&ch, NULL);
      CHECK(valuesSet == 0, "plugin-edited change re-applied the look");
    }

    CHECK(pl->mainEntry(kOfxActionDestroyInstance, inst, NULL, NULL) == kOfxStatOK, "destroy instance failed");
    CHECK(pl->mainEntry(kOfxActionUnload, NULL, NULL, NULL) == kOfxStatOK, "unload failed");
    CHECK(pl->mainEntry("NoSuchAction", inst, NULL, NULL) == kOfxStatReplyDefault, "unknown action not defaulted");
    free(desc);
  }
  dlclose(lib);
  if (failures) {
    fprintf(stderr, "%d check(s) failed\n", failures);
    return 1;
  }
  printf("all checks passed\n");
  return 0;
}
