//! JSON text, read without losing anything.
//!
//! `serde_json` keeps the last of two equal keys, turns an integer too large for 64 bits into a
//! float and, unless its `float_roundtrip` feature is on, may read a float one step off. All three
//! are silent. [`value`] refuses the first two and reads every float to the nearest `f64`.
//!
//! The exactness is here, not in a feature of `serde_json`: Cargo would turn such a feature on for
//! every crate built with this one, and change how they read numbers.

use serde::de::{DeserializeOwned, IgnoredAny};
use serde_json::{Map, Number, Value};

/// [`value`], then the usual deserialization.
pub fn from_str<T: DeserializeOwned>(text: &str) -> Result<T, String> {
    serde_json::from_value(value(text)?).map_err(|e| e.to_string())
}

/// [`value`], when only the verdict matters.
pub fn check(text: &str) -> Result<(), String> {
    value(text).map(drop)
}

/// Refuse a key repeated in one object, whatever its escapes, an integer that does not fit in 64
/// bits, and a float that overflows or vanishes. Every other number is exact.
pub fn value(text: &str) -> Result<Value, String> {
    // Syntax is settled here: the reader below relies on well-formed text.
    serde_json::from_str::<IgnoredAny>(text).map_err(|e| e.to_string())?;
    Reader { text, at: 0 }.value(DEPTH)
}

/// As deep as `serde_json` reads a `Value`. Deeper text could exhaust the stack.
const DEPTH: usize = 127;

struct Reader<'a> {
    text: &'a str,
    at: usize,
}

impl<'a> Reader<'a> {
    /// The next byte that is not white space.
    fn peek(&mut self) -> u8 {
        let b = self.text.as_bytes();
        while matches!(b.get(self.at), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
        b.get(self.at).copied().unwrap_or(0)
    }

    fn value(&mut self, depth: usize) -> Result<Value, String> {
        match self.peek() {
            b'{' | b'[' if depth == 0 => Err(format!("too deep at byte {}", self.at)),
            b'{' => {
                self.at += 1;
                let mut map = Map::new();
                while self.peek() != b'}' {
                    let start = self.at;
                    let key = self.string()?;
                    self.peek();
                    self.at += 1; // the colon
                    if map.contains_key(&key) {
                        return Err(format!("key {key:?} repeated at byte {start}"));
                    }
                    let value = self.value(depth - 1)?;
                    map.insert(key, value);
                    self.comma();
                }
                self.at += 1;
                Ok(Value::Object(map))
            }
            b'[' => {
                self.at += 1;
                let mut items = Vec::new();
                while self.peek() != b']' {
                    items.push(self.value(depth - 1)?);
                    self.comma();
                }
                self.at += 1;
                Ok(Value::Array(items))
            }
            b'"' => self.string().map(Value::String),
            b'-' | b'0'..=b'9' => {
                let start = self.at;
                let token =
                    self.take(|b| matches!(b, b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9'));
                number(token)
                    .map(Value::Number)
                    .map_err(|m| format!("{m} at byte {start}"))
            }
            _ => match self.take(|b| b.is_ascii_lowercase()) {
                "true" => Ok(true.into()),
                "false" => Ok(false.into()),
                "null" => Ok(Value::Null),
                other => Err(format!("unexpected {other:?} at byte {}", self.at)),
            },
        }
    }

    fn comma(&mut self) {
        if self.peek() == b',' {
            self.at += 1;
        }
    }

    fn take(&mut self, keep: impl Fn(u8) -> bool) -> &'a str {
        let rest = &self.text[self.at..];
        let end = rest.bytes().position(|b| !keep(b)).unwrap_or(rest.len());
        self.at += end;
        &rest[..end]
    }

    fn string(&mut self) -> Result<String, String> {
        let b = self.text.as_bytes();
        self.peek();
        let start = self.at;
        self.at += 1;
        while b[self.at] != b'"' {
            self.at += if b[self.at] == b'\\' { 2 } else { 1 };
        }
        self.at += 1;
        serde_json::from_str(&self.text[start..self.at]).map_err(|e| e.to_string())
    }
}

fn number(s: &str) -> Result<Number, String> {
    if !s.contains(['.', 'e', 'E']) {
        // `-0` is a float for serde_json as well: an integer would lose its sign.
        if s == "-0" {
            return Number::from_f64(-0.0).ok_or_else(|| s.to_string());
        }
        return (s.parse::<u64>().map(Number::from))
            .or_else(|_| s.parse::<i64>().map(Number::from))
            .map_err(|_| format!("integer {s} does not fit in 64 bits"));
    }
    // The standard library rounds correctly.
    let x: f64 = s.parse().map_err(|_| format!("number {s} unreadable"))?;
    let digits = s.split(['e', 'E']).next().unwrap_or(s);
    let vanished = x == 0.0 && digits.bytes().any(|b| matches!(b, b'1'..=b'9'));
    match Number::from_f64(x) {
        Some(n) if !vanished => Ok(n),
        _ => Err(format!("number {s} would not be read exactly")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_repeated_key_is_refused_wherever_it_is() {
        for bad in [
            r#"{"a":1,"a":1}"#,
            r#"{"a":1,"\u0061":2}"#,
            r#"{"x":[{"b":{"c":1,"d":2,"c":3}}]}"#,
            r#"[{},{"":0,"":0}]"#,
            r#"{"k":{"k":1},"k":2}"#,
            r#"{"\"":1,"\u0022":2}"#,
        ] {
            assert!(check(bad).unwrap_err().contains("repeated"), "{bad}");
            assert!(
                serde_json::from_str::<Value>(bad).is_ok(),
                "serde_json accepts it: {bad}"
            );
        }
        for good in [
            r#"{"a":{"a":{"a":["a","a",{"a":1}]}},"b":"a","A":1}"#,
            r#"[{"a":1},{"a":1}]"#,
            r#"{"a":"\\","b":"\"a\":1,\"a\":","c":"{[,"}"#,
            "3",
            " [ ] ",
        ] {
            assert_eq!(check(good), Ok(()), "{good}");
        }
    }

    #[test]
    fn numbers_are_exact_or_refused() {
        for bad in [
            "18446744073709551616",
            "-9223372036854775809",
            "[1e400]",
            "1e-400",
            r#"{"a":0.0000001e-330}"#,
        ] {
            assert!(from_str::<Value>(bad).is_err(), "{bad}");
        }
        assert_eq!(from_str("18446744073709551615"), Ok(json!(u64::MAX)));
        assert_eq!(from_str("-9223372036854775808"), Ok(json!(i64::MIN)));
        assert_eq!(
            from_str("[0.0,-0.0,0e5,0.1,5e-324]"),
            Ok(json!([0.0, -0.0, 0.0, 0.1, 5e-324]))
        );
        // Whatever the features of serde_json. By default it misreads about one in three of these.
        let mut seed = 20261229u64;
        for _ in 0..20_000 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let x = f64::from_bits(seed);
            if x.is_finite() {
                let back: f64 = from_str(&json!(x).to_string()).unwrap();
                assert_eq!(back.to_bits(), x.to_bits());
            }
        }
    }

    /// Apart from what is refused, the same value as `serde_json`, which is right on this text.
    #[test]
    fn the_value_is_the_one_serde_json_reads() {
        for text in [
            r#" { "b" : [ 1 , -2 , 0.5 , -0 , 1e3 ] , "a" : { } , "c" : [ ] , "é\\\"\u00e9\ud83d\ude00" : "\n\\" } "#,
            "\t[true,false,null,\"\",{\"x\":[[]]}]\r\n",
            "-0",
            "0",
            "\"}],:\"",
        ] {
            assert_eq!(
                value(text),
                Ok(serde_json::from_str(text).unwrap()),
                "{text}"
            );
        }
        for depth in [1, 126, 127, 128, 129, 100_000] {
            for text in [
                "[".repeat(depth) + &"]".repeat(depth),
                "{\"a\":".repeat(depth) + "0" + &"}".repeat(depth),
            ] {
                let theirs = serde_json::from_str::<Value>(&text);
                assert_eq!(value(&text).ok(), theirs.ok(), "depth {depth}");
            }
        }
    }

    #[test]
    fn malformed_text_is_an_error_not_a_panic() {
        let text = r#"{"a":[1,-2.5e3,"\u00e9\\"],"b":{"c":null}}"#;
        for i in 0..text.len() {
            if text.is_char_boundary(i) {
                assert!(check(&text[..i]).is_err());
            }
        }
        for bad in [
            "", "{", "\"", "\"\\", "{\"a\"}", "01", "-", "1.", "nul", "[1,]", "{}{}",
        ] {
            assert!(check(bad).is_err(), "{bad}");
        }
    }
}
