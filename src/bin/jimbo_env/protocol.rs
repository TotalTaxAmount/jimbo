//! JSON-lines protocol helpers for `jimbo-env`.

use std::io::{BufRead, Write};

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
}

/// A validated client response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Request {
    Action(usize),
    Probe(Vec<usize>),
}

pub(crate) fn write_json<W: Write>(writer: &mut W, value: &JsonValue) -> Result<(), String> {
    serde_json::to_writer(&mut *writer, value).map_err(|error| format!("write JSON: {error}"))?;
    writer
        .write_all(b"\n")
        .map_err(|error| format!("write newline: {error}"))?;
    writer
        .flush()
        .map_err(|error| format!("flush stdout: {error}"))
}

pub(crate) fn read_request<R: BufRead>(reader: &mut R) -> Result<Request, String> {
    let mut line = String::new();
    let read = reader
        .read_line(&mut line)
        .map_err(|error| format!("read action response: {error}"))?;
    if read == 0 {
        return Err("unexpected end of stdin while waiting for an action response".to_string());
    }
    let response: ClientResponse = serde_json::from_str(line.trim())
        .map_err(|error| format!("invalid action response {:?}: {error}", line.trim()))?;
    match (response.action_index, response.probe) {
        (Some(index), None) => Ok(Request::Action(index)),
        (None, Some(indices)) => Ok(Request::Probe(indices)),
        (Some(_), Some(_)) => Err(format!(
            "invalid action response {:?}: include either action_index or probe, not both",
            line.trim()
        )),
        (None, None) => Err(format!(
            "invalid action response {:?}: include action_index or probe",
            line.trim()
        )),
    }
}
