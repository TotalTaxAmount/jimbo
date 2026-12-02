//! Root Jimbo application: live orchestration, run/search, and binaries.

pub use jimbo_client as balatrobot;
pub mod config;
pub mod engine;
#[cfg(test)]
mod test_support;
