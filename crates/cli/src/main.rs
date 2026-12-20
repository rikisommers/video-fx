//! `filmlook`: run an effect over a still or a video through ffmpeg.
//!
//! ```text
//! filmlook list
//! filmlook help film_print
//! filmlook film_print -i in.mov -o out.mov --stock "vivid slide" --grain-amount 1.5
//! filmlook film_print -i in.mov -o frame.png --ss 4.2 --compare
//! ```
//!
//! Frames travel as 16-bit RGB through pipes; ffmpeg does the decoding, scaling to RGB and encoding.
//! Output codec follows the extension: `.mov` ProRes 422 HQ, `.mp4` H.264, `.png`/`.tif`/`.jpg` a
//! single still.

use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::process::{Command, ExitCode, Stdio};
use std::time::Instant;

use filmlook_core::{Effect, Frame, FrameSource, Kind, RenderCx, Values, effect, effects};

/// The last few input frames, for effects that read earlier frames. Effects keep their own state
/// between consecutive frames, so two are enough when frames arrive in order.
#[derive(Default)]
/// The last few decoded frames, kept as the decoder's 16-bit RGB to save memory.
struct History {
    keep: usize,
    w: usize,
    h: usize,
    frames: std::collections::VecDeque<(i64, Vec<u8>)>,
}

impl History {
    fn new(keep: usize, w: usize, h: usize) -> Self {
        Self {
            keep: keep.max(1),
            w,
            h,
            frames: Default::default(),
        }
    }

    fn push(&mut self, index: i64, raw: &[u8]) {
        let buf = if self.frames.len() >= self.keep {
            let (_, mut b) = self.frames.pop_front().unwrap_or_default();
            b.clear();
            b.extend_from_slice(raw);
            b
        } else {
            raw.to_vec()
        };
        self.frames.push_back((index, buf));
    }
}

impl FrameSource for History {
    fn frame(&self, index: i64) -> Option<Frame> {
        self.frames
            .iter()
            .find(|(i, _)| *i == index)
            .map(|(_, raw)| Frame {
                w: self.w,
                h: self.h,
                px: raw
                    .as_chunks::<6>()
                    .0
                    .iter()
                    .map(|c| rgb48_to_px(c))
                    .collect(),
            })
    }
}

fn main() -> ExitCode {
    match run(std::env::args().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("filmlook: {e}");
            ExitCode::FAILURE
        }
    }
}

fn usage() -> String {
    let ids: Vec<_> = effects().iter().map(|e| e.id()).collect();
    format!(
        "usage:\n  filmlook list\n  filmlook help <effect>\n  filmlook <effect> -i <input> -o <output> [--ss <sec>] [--t <sec>] [--compare] [--<param> <value>]...\n\neffects: {}",
        ids.join(", ")
    )
}

fn run(args: Vec<String>) -> Result<(), String> {
    let Some(cmd) = args.first() else {
        return Err(usage());
    };
    match cmd.as_str() {
        "list" => {
            for e in effects() {
                println!("{:<14} {}", e.id(), e.description());
            }
            Ok(())
        }
        "help" | "-h" | "--help" => match args.get(1).and_then(|id| effect(id)) {
            Some(e) => {
                print_help(e);
                Ok(())
            }
            None => {
                println!("{}", usage());
                Ok(())
            }
        },
        id => {
            let e = effect(id).ok_or_else(|| format!("unknown effect {id:?}\n{}", usage()))?;
            let job = Job::parse(e, &args[1..])?;
            job.run()
        }
    }
}

fn flag(id: &str) -> String {
    format!("--{}", id.replace('_', "-"))
}

fn print_help(e: &dyn Effect) {
    println!("{} ({})\n{}\n", e.label(), e.id(), e.description());
    let mut group = "";
    for p in e.all_params() {
        if p.group != group {
            group = p.group;
            println!("\n  {group}");
        }
        let range = match p.kind {
            Kind::Double {
                default, min, max, ..
            } => format!("{min} .. {max}, default {default}"),
            Kind::Int { default, min, max } => format!("{min} .. {max}, default {default}"),
            Kind::Choice { options, default } => {
                format!("{} (default {})", options.join(" | "), options[default])
            }
            Kind::Rgb { default } => format!(
                "r,g,b (default {},{},{})",
                default[0], default[1], default[2]
            ),
        };
        println!("  {:<22} {}  [{range}]", flag(p.id), p.hint);
    }
}

struct Job {
    effect: &'static dyn Effect,
    values: Values,
    input: String,
    output: String,
    ss: Option<String>,
    t: Option<String>,
    compare: bool,
}

impl Job {
    fn parse(effect: &'static dyn Effect, args: &[String]) -> Result<Self, String> {
        let params = effect.all_params();
        let mut values = Values::new(params.iter());
        let (mut input, mut output, mut ss, mut t, mut compare) = (None, None, None, None, false);
        let mut explicit = Vec::new();
        let mut it = args.iter();
        while let Some(a) = it.next() {
            let mut val = || {
                it.next()
                    .cloned()
                    .ok_or_else(|| format!("{a} needs a value"))
            };
            match a.as_str() {
                "-i" => input = Some(val()?),
                "-o" => output = Some(val()?),
                "--ss" => ss = Some(val()?),
                "--t" => t = Some(val()?),
                "--compare" => compare = true,
                f if f.starts_with("--") => {
                    let id = f[2..].replace('-', "_");
                    let p = params.iter().find(|p| p.id == id).ok_or_else(|| {
                        format!("unknown option {f}; see `filmlook help {}`", effect.id())
                    })?;
                    let v = p.parse(&val()?)?;
                    explicit.push((p.id, v));
                }
                other => return Err(format!("unexpected argument {other:?}\n{}", usage())),
            }
        }
        // A look sets every control first; flags given alongside it then override.
        if let Some((_, filmlook_core::Value::Choice(k))) = explicit
            .iter()
            .find(|(id, _)| *id == filmlook_core::LOOK_PARAM)
            && let Some(preset) = k.checked_sub(1).and_then(|i| effect.presets().get(i))
        {
            for (id, v) in effect.preset_values(preset) {
                values.set(id, v);
            }
        }
        for (id, v) in explicit {
            values.set(id, v);
        }
        Ok(Self {
            effect,
            values,
            input: input.ok_or("missing -i <input>")?,
            output: output.ok_or("missing -o <output>")?,
            ss,
            t,
            compare,
        })
    }

    fn still_output(&self) -> bool {
        let ext = Path::new(&self.output)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        matches!(ext.as_str(), "png" | "tif" | "tiff" | "jpg" | "jpeg")
    }

    fn run(&self) -> Result<(), String> {
        if Path::new(&self.output).exists() {
            return Err(format!("{} exists; not overwriting", self.output));
        }
        let probe = probe(&self.input)?;
        let (w, h) = (probe.w, probe.h);
        let still = self.still_output();
        let first = self
            .ss
            .as_deref()
            .and_then(|s| s.parse::<f64>().ok())
            .map(|s| (s * probe.fps).round() as i64)
            .unwrap_or(0);
        // An effect that reads earlier frames gets them decoded too (up to the clip's start), so
        // a render starting part-way in matches one that played up to it.
        let lead = (self.effect.frames_back(&self.values) as i64).min(first.max(0));
        let secs = |frames: i64| format!("{:.6}", frames as f64 / probe.fps);

        let mut dec = Command::new("ffmpeg");
        dec.args(["-v", "error", "-nostdin"]);
        if lead > 0 {
            dec.args(["-ss", &secs(first - lead)]);
        } else if let Some(ss) = &self.ss {
            dec.args(["-ss", ss]);
        }
        if let Some(t) = &self.t {
            match t.parse::<f64>() {
                Ok(t) if lead > 0 => {
                    dec.args(["-t", &format!("{:.6}", t + lead as f64 / probe.fps)])
                }
                _ => dec.args(["-t", t]),
            };
        }
        dec.args(["-i", &self.input]);
        if still {
            dec.args(["-frames:v", &(lead + 1).to_string()]);
        }
        dec.args([
            "-map",
            "0:v:0",
            "-sws_flags",
            "accurate_rnd+full_chroma_int",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb48le",
            "-",
        ]);
        let mut dec = dec
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| format!("cannot start ffmpeg: {e}"))?;

        let out_w = if self.compare { w * 2 } else { w };
        let mut enc = Command::new("ffmpeg");
        enc.args([
            "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb48le",
        ]);
        enc.args(["-s", &format!("{out_w}x{h}"), "-r", &probe.rate, "-i", "-"]);
        if !still {
            if let Some(ss) = &self.ss {
                enc.args(["-ss", ss]);
            }
            if let Some(t) = &self.t {
                enc.args(["-t", t]);
            }
            enc.args([
                "-i",
                &self.input,
                "-map",
                "0:v",
                "-map",
                "1:a?",
                "-c:a",
                "aac",
                "-b:a",
                "256k",
                "-shortest",
            ]);
        }
        let ext = Path::new(&self.output)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            "mov" => enc.args([
                "-c:v",
                "prores_ks",
                "-profile:v",
                "3",
                "-pix_fmt",
                "yuv422p10le",
            ]),
            "mp4" | "m4v" => enc.args([
                "-c:v", "libx264", "-crf", "12", "-preset", "medium", "-pix_fmt", "yuv420p",
            ]),
            "png" => enc.args(["-frames:v", "1", "-pix_fmt", "rgb48be"]),
            "tif" | "tiff" => enc.args(["-frames:v", "1", "-pix_fmt", "rgb48le"]),
            "jpg" | "jpeg" => enc.args(["-frames:v", "1", "-q:v", "2"]),
            _ => {
                return Err(format!(
                    "unsupported output extension {ext:?} (use mov, mp4, png, tif or jpg)"
                ));
            }
        };
        if !still {
            enc.args([
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-colorspace",
                "bt709",
            ]);
        }
        enc.arg(&self.output);
        let mut enc = enc
            .stdin(Stdio::piped())
            .spawn()
            .map_err(|e| format!("cannot start ffmpeg: {e}"))?;

        let mut reader =
            BufReader::with_capacity(1 << 22, dec.stdout.take().ok_or("no decoder output")?);
        let mut writer =
            BufWriter::with_capacity(1 << 22, enc.stdin.take().ok_or("no encoder input")?);
        let frame_bytes = w * h * 6;
        let mut raw = vec![0u8; frame_bytes];
        let mut out_raw = vec![0u8; out_w * h * 6];
        let started = Instant::now();
        let mut n = 0i64;
        let mut index = first - lead;
        let keep = self.effect.frames_kept_playing(&self.values) as usize;
        let mut history = History::new(keep, w, h);
        loop {
            if read_full(&mut reader, &mut raw)? == 0 {
                break;
            }
            let mut frame = Frame {
                w,
                h,
                px: raw
                    .as_chunks::<6>()
                    .0
                    .iter()
                    .map(|c| rgb48_to_px(c))
                    .collect(),
            };
            self.effect.process_with(
                &mut frame,
                &self.values,
                &RenderCx {
                    frame_index: index,
                    fps: probe.fps,
                    bottom_up: false,
                },
                &history,
            );
            history.push(index, &raw);
            index += 1;
            if index <= first {
                continue;
            }
            for y in 0..h {
                let row = &mut out_raw[y * out_w * 6..(y + 1) * out_w * 6];
                let (left, right) = row.split_at_mut(if self.compare { w * 6 } else { 0 });
                if self.compare {
                    left.copy_from_slice(&raw[y * w * 6..(y + 1) * w * 6]);
                }
                for (x, dst) in right.as_chunks_mut::<6>().0.iter_mut().enumerate() {
                    px_to_rgb48(frame.px[y * w + x], dst);
                }
            }
            writer
                .write_all(&out_raw)
                .map_err(|e| format!("encoder stopped: {e}"))?;
            n += 1;
            if n % 24 == 0 {
                eprint!(
                    "\r{n} frames, {:.1} fps",
                    n as f64 / started.elapsed().as_secs_f64()
                );
            }
            if still {
                break;
            }
        }
        drop(writer);
        let _ = dec.kill();
        let _ = dec.wait();
        let status = enc.wait().map_err(|e| e.to_string())?;
        eprintln!(
            "\r{n} frames in {:.1}s -> {}",
            started.elapsed().as_secs_f64(),
            self.output
        );
        if n == 0 {
            return Err("no frames decoded".into());
        }
        status
            .success()
            .then_some(())
            .ok_or_else(|| "ffmpeg encoder failed".to_string())
    }
}

fn read_full(r: &mut impl Read, buf: &mut [u8]) -> Result<usize, String> {
    let mut got = 0;
    while got < buf.len() {
        match r.read(&mut buf[got..]) {
            Ok(0) => break,
            Ok(k) => got += k,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e.to_string()),
        }
    }
    if got != 0 && got != buf.len() {
        return Err("truncated frame from decoder".into());
    }
    Ok(got)
}

fn rgb48_to_px(b: &[u8]) -> [f32; 4] {
    let c = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]) as f32 / 65535.0;
    [c(0), c(2), c(4), 1.0]
}

fn px_to_rgb48(p: [f32; 4], out: &mut [u8]) {
    for c in 0..3 {
        let v = (p[c].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
        out[c * 2..c * 2 + 2].copy_from_slice(&v.to_le_bytes());
    }
}

struct Probe {
    w: usize,
    h: usize,
    rate: String,
    fps: f64,
}

fn probe(input: &str) -> Result<Probe, String> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate",
            "-of",
            "csv=p=0",
            input,
        ])
        .output()
        .map_err(|e| format!("cannot start ffprobe: {e}"))?;
    let text = String::from_utf8_lossy(&out.stdout);
    let f: Vec<&str> = text.trim().split(',').collect();
    let [w, h, rate] = f[..] else {
        return Err(format!(
            "cannot read video size of {input}: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    };
    let w = w.parse().map_err(|_| "bad width")?;
    let h = h.parse().map_err(|_| "bad height")?;
    let fps = match rate.split_once('/') {
        Some((a, b)) => a.parse::<f64>().unwrap_or(25.0) / b.parse::<f64>().unwrap_or(1.0).max(1.0),
        None => rate.parse().unwrap_or(25.0),
    };
    let rate = if fps.is_finite() && fps > 0.0 {
        rate.to_string()
    } else {
        "25".into()
    };
    Ok(Probe {
        w,
        h,
        rate,
        fps: if fps.is_finite() && fps > 0.0 {
            fps
        } else {
            25.0
        },
    })
}
