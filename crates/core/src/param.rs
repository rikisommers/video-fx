//! Control descriptions shared by every host, and the values a host collects for them.

use std::collections::HashMap;

/// The type and range of one control.
#[derive(Clone, Copy, Debug)]
pub enum Kind {
    /// A slider. `min..max` is the hard range, `display` the slider's usual range.
    Double {
        default: f64,
        min: f64,
        max: f64,
        display: (f64, f64),
    },
    /// A whole number.
    Int { default: i32, min: i32, max: i32 },
    /// A pop-up menu; the value is the option's index.
    Choice {
        options: &'static [&'static str],
        default: usize,
    },
    /// A colour, linear RGB.
    Rgb { default: [f64; 3] },
}

/// One control: stable id, label, help text, the group it is shown in, and its type.
#[derive(Clone, Copy, Debug)]
pub struct ParamDesc {
    pub id: &'static str,
    pub label: &'static str,
    pub hint: &'static str,
    /// Group label; empty for top-level controls.
    pub group: &'static str,
    pub kind: Kind,
}

impl ParamDesc {
    pub fn default_value(&self) -> Value {
        match self.kind {
            Kind::Double { default, .. } => Value::Double(default),
            Kind::Int { default, .. } => Value::Int(default),
            Kind::Choice { default, .. } => Value::Choice(default),
            Kind::Rgb { default } => Value::Rgb(default),
        }
    }

    /// `v` brought inside this control's range, or `None` if it is the wrong type.
    pub fn clamp(&self, v: Value) -> Option<Value> {
        Some(match (self.kind, v) {
            (
                Kind::Double {
                    min, max, default, ..
                },
                Value::Double(x),
            ) => Value::Double(if x.is_finite() {
                x.clamp(min, max)
            } else {
                default
            }),
            (Kind::Int { min, max, .. }, Value::Int(x)) => Value::Int(x.clamp(min, max)),
            (Kind::Choice { options, default }, Value::Choice(i)) => {
                Value::Choice(if i < options.len() { i } else { default })
            }
            (Kind::Rgb { default }, Value::Rgb(c)) => {
                let mut out = [0.0; 3];
                for i in 0..3 {
                    out[i] = if c[i].is_finite() {
                        c[i].clamp(0.0, 16.0)
                    } else {
                        default[i]
                    };
                }
                Value::Rgb(out)
            }
            _ => return None,
        })
    }

    /// Parse a value from text, as typed on a command line: a number, an option name or index, or
    /// a colour as `r,g,b`.
    pub fn parse(&self, s: &str) -> Result<Value, String> {
        let s = s.trim();
        let bad = || format!("bad value {s:?} for --{}", self.id.replace('_', "-"));
        let v = match self.kind {
            Kind::Double { .. } => Value::Double(s.parse().map_err(|_| bad())?),
            Kind::Int { .. } => Value::Int(s.parse().map_err(|_| bad())?),
            Kind::Choice { options, .. } => {
                let norm = |t: &str| {
                    t.to_ascii_lowercase()
                        .replace([' ', '-', '_', '.', '(', ')'], "")
                };
                match options.iter().position(|o| norm(o) == norm(s)) {
                    Some(i) => Value::Choice(i),
                    None => match s.parse::<usize>() {
                        Ok(i) if i < options.len() => Value::Choice(i),
                        _ => return Err(format!("{}; options: {}", bad(), options.join(", "))),
                    },
                }
            }
            Kind::Rgb { .. } => {
                let parts: Vec<f64> = s
                    .split(',')
                    .map(|p| p.trim().parse())
                    .collect::<Result<_, _>>()
                    .map_err(|_| bad())?;
                match parts[..] {
                    [r, g, b] => Value::Rgb([r, g, b]),
                    _ => return Err(bad()),
                }
            }
        };
        self.clamp(v).ok_or_else(bad)
    }
}

/// A control's value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Value {
    Double(f64),
    Int(i32),
    Choice(usize),
    Rgb([f64; 3]),
}

/// The values of one effect's controls. Anything not set reads as its default.
#[derive(Clone, Debug, Default)]
pub struct Values {
    descs: HashMap<&'static str, &'static ParamDesc>,
    set: HashMap<&'static str, Value>,
}

impl Values {
    /// Every control at its default.
    pub fn new<'a>(descs: impl IntoIterator<Item = &'a &'static ParamDesc>) -> Self {
        Self {
            descs: descs.into_iter().map(|d| (d.id, *d)).collect(),
            set: HashMap::new(),
        }
    }

    /// Set a control, clamped to its range. Unknown ids and wrong types are ignored and reported.
    pub fn set(&mut self, id: &str, v: Value) -> bool {
        match self
            .descs
            .get(id)
            .and_then(|d| d.clamp(v).map(|v| (d.id, v)))
        {
            Some((id, v)) => {
                self.set.insert(id, v);
                true
            }
            None => false,
        }
    }

    fn get(&self, id: &str) -> Option<Value> {
        self.set
            .get(id)
            .copied()
            .or_else(|| self.descs.get(id).map(|d| d.default_value()))
    }

    pub fn f(&self, id: &str) -> f32 {
        match self.get(id) {
            Some(Value::Double(x)) => x as f32,
            Some(Value::Int(x)) => x as f32,
            _ => 0.0,
        }
    }

    pub fn int(&self, id: &str) -> i32 {
        match self.get(id) {
            Some(Value::Int(x)) => x,
            Some(Value::Double(x)) => x as i32,
            _ => 0,
        }
    }

    pub fn choice(&self, id: &str) -> usize {
        match self.get(id) {
            Some(Value::Choice(i)) => i,
            _ => 0,
        }
    }

    pub fn rgb(&self, id: &str) -> [f32; 3] {
        match self.get(id) {
            Some(Value::Rgb(c)) => [c[0] as f32, c[1] as f32, c[2] as f32],
            _ => [0.0; 3],
        }
    }
}
