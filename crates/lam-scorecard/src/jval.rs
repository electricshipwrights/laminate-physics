//! Order-preserving JSON value (`JVal`) deserialized via `serde_json` without requiring
//! `serde_json/preserve_order`, ensuring exact key-order parity with Python's `json.load`
//! when extractors iterate over JSON objects.

use std::fmt;

use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize, Serializer};
use serde_json::Value;

#[derive(Clone, Debug)]
pub enum JVal {
    Null,
    Bool(bool),
    Int(i64),
    Uint(u64),
    Float(f64),
    Str(String),
    Array(Vec<JVal>),
    Object(Vec<(String, JVal)>),
}

impl JVal {
    pub fn parse(s: &str) -> Result<Self, String> {
        serde_json::from_str(s).map_err(|e| e.to_string())
    }

    pub fn get(&self, key: &str) -> Option<&JVal> {
        match self {
            JVal::Object(entries) => entries.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn contains_key(&self, key: &str) -> bool {
        self.get(key).is_some()
    }

    pub fn is_null(&self) -> bool {
        matches!(self, JVal::Null)
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JVal::Int(i) => Some(*i as f64),
            JVal::Uint(u) => Some(*u as f64),
            JVal::Float(f) => Some(*f),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            JVal::Int(i) => Some(*i),
            JVal::Uint(u) => i64::try_from(*u).ok(),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            JVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JVal]> {
        match self {
            JVal::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&[(String, JVal)]> {
        match self {
            JVal::Object(m) => Some(m.as_slice()),
            _ => None,
        }
    }

    pub fn req(&self, key: &str) -> Result<&JVal, String> {
        self.get(key).ok_or_else(|| format!("KeyError: '{key}'"))
    }

    pub fn req_f64(&self, key: &str) -> Result<f64, String> {
        self.req(key)?
            .as_f64()
            .ok_or_else(|| format!("TypeError: '{key}' is not numeric"))
    }

    pub fn opt_f64(&self, key: &str) -> Option<f64> {
        self.get(key).and_then(|v| v.as_f64())
    }

    pub fn req_str(&self, key: &str) -> Result<&str, String> {
        self.req(key)?
            .as_str()
            .ok_or_else(|| format!("TypeError: '{key}' is not a string"))
    }

    pub fn req_arr(&self, key: &str) -> Result<&[JVal], String> {
        self.req(key)?
            .as_array()
            .ok_or_else(|| format!("TypeError: '{key}' is not an array"))
    }

    pub fn req_obj(&self, key: &str) -> Result<&[(String, JVal)], String> {
        self.req(key)?
            .as_object()
            .ok_or_else(|| format!("TypeError: '{key}' is not an object"))
    }

    /// Formats a `JVal` using Python's `str()` for error strings.
    pub fn to_display_str(&self) -> String {
        match self {
            JVal::Str(s) => s.clone(),
            JVal::Int(i) => i.to_string(),
            JVal::Uint(u) => u.to_string(),
            JVal::Float(f) => format!("{f}"),
            JVal::Bool(b) => if *b { "True" } else { "False" }.to_string(),
            JVal::Null => "None".to_string(),
            _ => serde_json::to_string(self).unwrap_or_default(),
        }
    }

    pub fn to_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

impl<'de> Deserialize<'de> for JVal {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct JValVisitor;

        impl<'de> Visitor<'de> for JValVisitor {
            type Value = JVal;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("any valid JSON value")
            }

            fn visit_bool<E>(self, v: bool) -> Result<JVal, E> {
                Ok(JVal::Bool(v))
            }
            fn visit_i64<E>(self, v: i64) -> Result<JVal, E> {
                Ok(JVal::Int(v))
            }
            fn visit_u64<E>(self, v: u64) -> Result<JVal, E> {
                Ok(JVal::Uint(v))
            }
            fn visit_f64<E>(self, v: f64) -> Result<JVal, E> {
                Ok(JVal::Float(v))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<JVal, E> {
                Ok(JVal::Str(v.to_string()))
            }
            fn visit_string<E>(self, v: String) -> Result<JVal, E> {
                Ok(JVal::Str(v))
            }
            fn visit_none<E>(self) -> Result<JVal, E> {
                Ok(JVal::Null)
            }
            fn visit_unit<E>(self) -> Result<JVal, E> {
                Ok(JVal::Null)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<JVal, A::Error> {
                let mut out = Vec::new();
                while let Some(elem) = seq.next_element()? {
                    out.push(elem);
                }
                Ok(JVal::Array(out))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<JVal, A::Error> {
                let mut out: Vec<(String, JVal)> = Vec::new();
                while let Some((k, v)) = map.next_entry::<String, JVal>()? {
                    if let Some((_, existing)) = out.iter_mut().find(|(ek, _)| ek == &k) {
                        *existing = v;
                    } else {
                        out.push((k, v));
                    }
                }
                Ok(JVal::Object(out))
            }
        }

        deserializer.deserialize_any(JValVisitor)
    }
}

impl Serialize for JVal {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::{SerializeMap, SerializeSeq};
        match self {
            JVal::Null => serializer.serialize_unit(),
            JVal::Bool(b) => serializer.serialize_bool(*b),
            JVal::Int(i) => serializer.serialize_i64(*i),
            JVal::Uint(u) => serializer.serialize_u64(*u),
            JVal::Float(f) => serializer.serialize_f64(*f),
            JVal::Str(s) => serializer.serialize_str(s),
            JVal::Array(a) => {
                let mut seq = serializer.serialize_seq(Some(a.len()))?;
                for elem in a {
                    seq.serialize_element(elem)?;
                }
                seq.end()
            }
            JVal::Object(m) => {
                let mut map = serializer.serialize_map(Some(m.len()))?;
                for (k, v) in m {
                    map.serialize_entry(k, v)?;
                }
                map.end()
            }
        }
    }
}
