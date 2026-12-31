//! Python-compatible float formatting (`g`, `.3g`, `.4g`, `+.3g`, `+.1f`, `+.2f`)
//! so `crates/lam-scorecard` reproduces `validation/SCORECARD.md` and `validation/scorecard.json`
//! identically to `scripts/scorecard.py`.

/// Formats `x` matching Python's `format(x, f".{sig}g")` (default `g` uses `sig = 6`).
pub fn fmt_g(x: f64, sig: usize) -> String {
    if !x.is_finite() {
        return if x.is_nan() {
            "nan".to_string()
        } else if x.is_sign_negative() {
            "-inf".to_string()
        } else {
            "inf".to_string()
        };
    }
    let sign = if x < 0.0 { "-" } else { "" };
    let ax = x.abs();
    if ax == 0.0 {
        return format!("{sign}0");
    }
    let p = sig.max(1);
    let sci = format!("{ax:.*e}", p - 1);
    let (mant, exp_str) = sci.split_once('e').unwrap();
    let exp: i32 = exp_str.parse().unwrap();

    if (-4..p as i32).contains(&exp) {
        let decimals = (p as i32 - 1 - exp).max(0) as usize;
        let mut s = format!("{ax:.decimals$}");
        if s.contains('.') {
            while s.ends_with('0') {
                s.pop();
            }
            if s.ends_with('.') {
                s.pop();
            }
        }
        format!("{sign}{s}")
    } else {
        let mut m = mant.to_string();
        if m.contains('.') {
            while m.ends_with('0') {
                m.pop();
            }
            if m.ends_with('.') {
                m.pop();
            }
        }
        let exp_sign = if exp < 0 { '-' } else { '+' };
        let exp_abs = exp.unsigned_abs();
        format!("{sign}{m}e{exp_sign}{exp_abs:02}")
    }
}

/// Formats `x` matching Python's `f"{x:+.{sig}g}"`.
pub fn fmt_signed_g(x: f64, sig: usize) -> String {
    let s = fmt_g(x, sig);
    if s.starts_with('-') {
        s
    } else {
        format!("+{s}")
    }
}

/// Python `round(x, 5 - int(math.floor(math.log10(abs(x)))))` (6 significant figures),
/// overflow-safe for tiny/subnormal values.
pub fn round6(x: f64) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    format!("{x:.5e}").parse::<f64>().unwrap_or(x)
}

/// Python `json.dumps(val, indent=1, ensure_ascii=False)` equivalent using 1-space indentation.
pub fn to_json_indent1(val: &serde_json::Value) -> Result<String, String> {
    use serde::Serialize;
    let mut buf = Vec::new();
    let fmt = serde_json::ser::PrettyFormatter::with_indent(b" ");
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, fmt);
    val.serialize(&mut ser).map_err(|e| e.to_string())?;
    String::from_utf8(buf).map_err(|e| e.to_string())
}

/// Python `json.dumps(val, sort_keys=True)` (standard `", "` and `": "` separators) for digest parity.
pub fn to_json_py_sorted(val: &serde_json::Value) -> String {
    match val {
        serde_json::Value::Null => "null".to_string(),
        serde_json::Value::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        serde_json::Value::Number(n) => n.to_string(),
        serde_json::Value::String(s) => serde_json::to_string(s).unwrap(),
        serde_json::Value::Array(arr) => {
            let parts: Vec<String> = arr.iter().map(to_json_py_sorted).collect();
            format!("[{}]", parts.join(", "))
        }
        serde_json::Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let parts: Vec<String> = keys
                .into_iter()
                .map(|k| format!("{}: {}", serde_json::to_string(k).unwrap(), to_json_py_sorted(&map[k])))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}
