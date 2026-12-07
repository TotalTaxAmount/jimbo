//! JSON-lines external-policy protocol shared by `jimbo-env` and `jimbo-live`.

use std::io::{BufRead, Write};

use jimbo_types::BlindIntent;
use serde::Deserialize;
use serde_json::Value as JsonValue;

/// One external-policy response line: either the chosen action or a probe
/// request over legal-action indices.
#[derive(Debug, Deserialize)]
struct ClientResponse {
    #[serde(default)]
    action_index: Option<usize>,
    #[serde(default)]
    probe: Option<Vec<usize>>,
    #[serde(default)]
    intent: Option<BlindIntent>,
}

/// A validated client response.
#[derive(Debug, Clone, PartialEq)]
pub enum Request {
    Action {
        index: usize,
        intent: Option<BlindIntent>,
    },
    Probe(Vec<usize>),
}

/// Write one JSON object as a newline-terminated, flushed line.
pub fn write_json<W: Write>(writer: &mut W, value: &JsonValue) -> Result<(), String> {
    serde_json::to_writer(&mut *writer, value).map_err(|error| format!("write JSON: {error}"))?;
    writer
        .write_all(b"\n")
        .map_err(|error| format!("write newline: {error}"))?;
    writer
        .flush()
        .map_err(|error| format!("flush stdout: {error}"))
}

/// Parse one response line.
pub fn parse_request(line: &str) -> Result<Request, String> {
    let text = line.trim();
    let response: ClientResponse = serde_json::from_str(text)
        .map_err(|error| format!("invalid action response {text:?}: {error}"))?;
    match (response.action_index, response.probe) {
        (Some(index), None) => Ok(Request::Action {
            index,
            intent: response.intent,
        }),
        (None, Some(indices)) if response.intent.is_none() => {
            Ok(Request::Probe(indices))
        }
        (None, Some(_)) => Err(format!(
            "invalid action response {text:?}: intent is only valid with action_index"
        )),
        (Some(_), Some(_)) => Err(format!(
            "invalid action response {text:?}: include either action_index or probe, not both"
        )),
        (None, None) => Err(format!(
            "invalid action response {text:?}: include action_index or probe"
        )),
    }
}

/// Read one response line from `reader`.
pub fn read_request<R: BufRead>(reader: &mut R) -> Result<Request, String> {
    let mut line = String::new();
    let read = reader
        .read_line(&mut line)
        .map_err(|error| format!("read action response: {error}"))?;
    if read == 0 {
        return Err("unexpected end of stdin while waiting for an action response".to_string());
    }
    parse_request(&line)
}

/// Read one response line, ignoring blank lines first.
pub fn read_request_skipping_blank<R: BufRead>(reader: &mut R) -> Result<Request, String> {
    loop {
        let mut line = String::new();
        let read = reader
            .read_line(&mut line)
            .map_err(|error| format!("read action response: {error}"))?;
        if read == 0 {
            return Err("unexpected end of stdin while waiting for an action response".to_string());
        }
        if line.trim().is_empty() {
            continue;
        }
        return parse_request(&line);
    }
}
