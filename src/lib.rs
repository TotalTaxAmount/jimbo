//! Root Jimbo application: live orchestration, run/search, and binaries.

pub use jimbo_client as balatrobot;
pub mod config;
pub mod engine;
pub mod protocol;
#[cfg(test)]
mod test_support;
