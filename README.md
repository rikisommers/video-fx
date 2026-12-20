# filmlook

Film and video looks as an OpenFX plugin and a command-line tool, from one Rust core.

| Effect | Status |
|---|---|
| **Film Print**: a digital picture through a colour negative onto print stock | working (CPU) |
| **Analog Video**: VHS tape, composite encode/decode, CRT screen | working (CPU) |
| **Digital Meld**: missing-keyframe smearing, echo motion, block errors | working (CPU) |
| **Chroma Map**: switcher-era palette colour effects, banding and colour cycling | working (CPU) |
| **Zoom Echo**: video feedback and echoes pouring out of a focus point | working (CPU) |

## Layout

```
crates/core   host-independent processing, no unsafe; every effect + its control table
crates/ofx    OpenFX plugin (cdylib), generated from the core's control table
crates/cli    `filmlook`: runs an effect over stills/video through ffmpeg
tests/host    a minimal C OpenFX host, built against the official headers, that loads and checks the plugin
tests/check_ffi.sh  checks every OpenFX string constant against the official headers
scripts/bundle.sh   builds dist/FilmLook.ofx.bundle and runs both checks on it
```

Each effect describes its controls once (`ParamDesc`), and the OpenFX plugin and CLI are built
from that table, so a look made in one matches the other. Sizes are in pixels of a 1080-line
frame and scale with resolution, so proxies and UHD match HD.

## Build

```sh
cargo test                       # core tests
git clone --depth 1 https://github.com/AcademySoftwareFoundation/openfx.git third_party/openfx
scripts/bundle.sh                # plugin bundle + test host + header check
```

Install the plugin for DaVinci Resolve, Nuke, Natron, or any other OpenFX host:

```sh
sudo cp -R dist/FilmLook.ofx.bundle /Library/OFX/Plugins/
```

In Resolve it appears under **OpenFX ▸ filmlook ▸ Film Print**. Set **Input Encoding** to match
the timeline: Gamma 2.4 for a Rec.709 timeline (default), Linear for scene-linear/ACES.

## CLI

```sh
filmlook list
filmlook help film_print
filmlook film_print -i in.mov -o out.mov --stock "vivid slide" --grain-amount 1.5
filmlook film_print -i in.mov -o frame.png --ss 4.2 --compare   # original | processed
```

`.mov` is written as ProRes 422 HQ, `.mp4` as H.264, `.png`/`.tif`/`.jpg` as one still. Audio is
copied. Existing files are never overwritten.

## Film Print

Written from the physics of the photochemical chain, not from any other implementation:

1. **Exposure**: the picture is the light reaching the negative.
2. **Optics**: slight Gaussian softness.
3. **Halation**: highlight light above a threshold, blurred at two scales, added back tinted
   red-orange (light reflecting off the film base re-exposes the red layer).
4. **Negative**: per-layer density curves (toe, straight line γ≈0.6, shoulder). Slightly
   different γ per layer gives the colour crossover of real stock.
5. **Grain**: correlated noise in negative density, part shared by the layers and part per
   layer, strongest in the mid-tones. It is seeded by frame number, so it is new every frame and
   identical on re-render.
6. **Interimage effect**: layers suppress their neighbours, pushing colours apart.
7. **Printing**: printer lights are solved so mid grey prints neutral at 0.18. Warmth and Tint
   are in printer points.
8. **Print**: S-shaped density curve, plus optional silver retention (bleach bypass).
9. **Projection**: transmitted light, `10^-density`.

Stocks: Standard Negative, Fine Grain Daylight, High Speed 500, Pastel Portrait, Vivid Slide,
Bleach Bypass. The names describe the look and are not any manufacturer's product names.

## Analog Video

Written from the published signal specs (NTSC timing, Y'IQ, public VHS figures), not from any
other implementation. Work happens on scan lines: 480 lines × 754 samples (4 × fsc) in SD, 960 in
Fine, or the source's own lines at a whole multiple of 754 samples. Bandwidths are in MHz, times
in µs, sizes in pixels of a 1080-line frame, so a look survives a change of raster or resolution.

1. **Signal**: gain, luma and chroma bandwidth (VHS "colour-under"), chroma delay, peaking,
   hue drift, saturation and hue, post sharpening, RGB split, signal glow, halation.
2. **Circuit Bend**: the composite signal through a resonant band-pass (frequency, Q, motion with
   brightness), overdriven into a soft clip between two IRE levels, with delayed feedback.
3. **Damage**: shake, tears, vertical roll with blanking bar, exposure flashes, dropouts (white
   streak, black, line hold, colour loss, torn), hum bar, echo, head switching, top-line
   disturbance, mistracking.
4. **Noise**: tape noise, grain, RF specks.
5. **Waves**: moving bands (count, speed, orientation, RGB phase, reaction to brightness, blend).
6. **Composite**: 3.579545 MHz subcarrier, phase flipping per line and frame; notch decoder
   (rainbows on fine detail) or comb.
7. **Screen** (optional CRT): five phosphor masks (aperture grille, slot, shadow-mask dots, fine
   slot, square grid), scanlines, beam softness, phosphor bloom, flicker, overscan.
   **Capture**: the scan bands a camera records filming a refreshing screen (refresh rate,
   shutter, band angle, persistence), moiré, rainbow interference. **Convergence** and **Glass**:
   misconvergence with an angle, glow, spectral bloom, curvature, line stretch, fisheye,
   vignette; outside the screen is black, transparent or extended.
8. **Global**: brightness, contrast and mix.

Formats: Broadcast, VHS (SP), VHS (EP).

**Looks.** The first control, *Look*, loads one of 17 presets (Camcorder Tape, Home Recording,
Shutter Scan, Tube Close-up, Phosphor Haze, Arcade Monitor, Late Night Ad, Iridescent, Flicker TV,
Resonance, Loose Cable, Burnt Signal, Feedback Spiral, Sync Slip, Chroma Sweep, Cooked Circuits,
Spectrum Edge). In a host it sets every control as one undoable edit, and every control stays
adjustable afterwards. In the CLI, `--look "<name>"` applies first and any other flag overrides it:

    filmlook analog_video -i in.mov -o out.mov --look "phosphor haze" --curvature 0.1

## Digital Meld

What a decoder shows when a keyframe goes missing, modelled directly instead of by corrupting a
real stream. Block-matching motion estimation between consecutive frames (a coarse search at
quarter size, refined at full size, with a small preference for short vectors) gives a vector per
block. From a start frame on, the melded picture is the previous *melded* picture moved by the new
footage's vectors, plus a controllable share of the residual (the new frame minus its own
prediction).

- **Start**: at scene cuts (the old shot is dragged around by the new shot's motion), every N
  frames, or from one frame. **Duration** brings the clean picture back.
- **Motion**: block size, search range, motion scale, **Echo Motion** (repeat the start frame's vectors
  so the picture keeps pouring the same way), **Drift X/Y** (push the old picture a set distance
  each frame), **Colour Smear** (colour travels further than brightness).
- **Detail**: residual, blockiness (residual as flat colour per block), recovery, **Refresh Still
  Areas** (blocks that do not move come through clean, so only motion smears).
- **Glitch**: block errors (blocks taking wrong vectors), **Crush** (residual rounded to coarse
  steps, as a starved quantiser sends it), **Stuck Blocks** (blocks frozen for the whole meld).
- **Look**: Clean Break, Pour, Sink, Ghost Trails, Sideways Drift, Colour Bleed, Pulse, Block
  Storm, Frozen Tiles, Slow Heal, Overdrive. A look leaves the Start and Duration controls as they
  are (they depend on the footage), except Pulse, which is a rhythm of short melds.

```sh
filmlook digital_meld -i in.mov -o out.mov --look sink --trigger "From Frame" --start-frame 216
```

It reads earlier frames: the plugin declares temporal clip access and answers the host's
frames-needed request with up to 241 frames back. Played forwards, a cache of the last state makes
each frame one step (about 18–25 fps at 1080p on an M1 Max); a cold render rebuilds from the start
frame. The CLI decodes the lead-in before `--ss` so a clip cut part-way into a meld still matches.

In Resolve, an effect on a timeline clip only sees that clip's own media, so to meld across a cut
between two clips, make them a compound clip and apply Digital Meld to that.

## Chroma Map

The colour effects of early desktop video switchers, which recoloured the picture with a lookup
table from brightness to colour and cycled through it for movement. Works on display-encoded
values, where those tables worked.

1. **Tone**: posterize (levels per channel), solarize (tones above a threshold fold back down),
   negative.
2. **Palette**: brightness mapped through a gradient (Sepia, Cyanotype, Thermal, Fire, Ice, Gold,
   Neon, Rainbow, Acid, Ultraviolet, or a Custom tritone). **Bands** wraps it several times across
   the range for contours; **Offset** slides it; **Cycle Speed** moves it over time, smoothly or in
   **Cycle Steps** for the jumping colour cycling of old palette hardware.
3. **Colour**: hue (still or cycling) and saturation, then **Mix**.

Looks: Sepia Tone, Cyanotype, Thermal Camera, Solar Flare, Neon Cycle, Rainbow Melt, Palette
Cycle, Poster Pop, Negative, X-Ray, Gold Leaf, Acid Bands, Ultraviolet.

```sh
filmlook chroma_map -i in.mov -o out.mov --look "palette cycle" --cycle-speed 2
```

## Zoom Echo

Echoes of the picture pouring out of (or into) a focus point: a delay line for pictures.

- **Feedback** (default): the output is fed back in. Every frame, the output from **Delay** frames
  ago is zoomed by **Zoom** about the **Focus** point (turned by **Rotation**, shifted by
  **Offset**), faded by **Feedback**, and combined with the live picture, so whatever moves leaves
  echoes that keep travelling outwards and fade, as with a camera pointed at its own monitor or a
  feedback delay in audio. A small zoom (1.02–1.1) gives a continuous stream; a longer delay gives
  separate, stepped echoes; a zoom below 1 pulls them into a tunnel.
- **Echo**: a set number of **Repeats**, each the input from Delay frames further back, a Zoom
  step larger (or smaller), fainter by the Feedback each time. Delay 0 repeats the current frame,
  for nested copies without lag.

**Composite**: Blend (Lighten: bright things leave trails; Screen, Add; Over; Average: everything
smears), which is in front (live picture or echoes), Key Dark Areas, Picture Size (shrink the live
picture to leave room for its echoes), background (black, transparent, original), border, Hue Step
(each echo's colours turned further round the wheel).

**Looks**: Feedback Bloom, Feedback Spiral, Feedback Tunnel, Melting Trails, Rainbow Feedback,
Light Burst, Monitor Loop, Slow Echo, Echo Ripple, Ghost Echo, DVE Ripple, Box Trails, Infinite
Mirror, Zoom Burst. A look leaves the focus point where it is.

In Feedback mode a frame depends on everything before it. A render goes back until the echoes have
faded below 1/512 (Feedback is capped at 0.97, at most 180 frames); played forwards, a cached state
makes each frame one step. Echo mode reads Repeats × Delay frames back, which the CLI keeps in
memory as 16-bit RGB.

```sh
filmlook zoom_echo -i in.mov -o out.mov --look "feedback spiral" --focus-x 0.3 --focus-y 0.4
```

## Next

- Analog: interlaced fields and phosphor persistence (need neighbouring frames).
- Digital Meld: optical-flow vectors as an alternative to blocks; masks (meld only part of the frame).
- GPU path (Metal / wgpu) for real-time playback; the CPU path stays as the reference.
- Windows and Linux bundles; a universal macOS binary.
- A FilmCraft adapter (native effect) once its effect API settles, or OpenFX hosting lands there.

## Licence

MIT OR Apache-2.0. The OpenFX headers in `third_party/` (fetched, not committed) are BSD-3-Clause.
