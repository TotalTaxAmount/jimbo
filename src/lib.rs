use std::io::{self, Write};

pub mod balatrobot;
pub mod config;
pub mod engine;

pub fn get_input() -> String {
    print!("> ");
    let _ = io::stdout().flush();
    let mut input = String::new();
    let _ = io::stdin().read_line(&mut input);
    input.trim().to_string()
}
