use std::fs;
use std::path::Path;
use std::process::Command;

fn git(args: &[&str], dir: &Path) -> String {
    Command::new("git")
        .args(args)
        .current_dir(dir)
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

fn dirty(dir: &Path) -> &'static str {
    if git(&["status", "--porcelain"], dir).is_empty() {
        "clean"
    } else {
        "dirty"
    }
}

/// Tell Cargo to rerun when the current branch/ref moves, not just when
/// `.git/HEAD` itself changes. Watching only `.git/HEAD` leaves the embedded
/// revision stale after the next commit.
fn watch_git_ref(root: &Path) {
    let head_path = root.join(".git").join("HEAD");
    let head = fs::read_to_string(&head_path).unwrap_or_default();
    if let Some(reference) = head.strip_prefix("ref: ") {
        let reference = reference.trim();
        println!("cargo:rerun-if-changed=.git/{reference}");
    }
    println!("cargo:rerun-if-changed=.git/index");
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=.git/HEAD");

    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let sim = root.join("third_party").join("balatro-rs");

    watch_git_ref(root);

    let rev = git(&["rev-parse", "--short", "HEAD"], root);
    let sim_rev = git(&["rev-parse", "--short", "HEAD"], &sim);

    println!("cargo:rustc-env=JIMBO_GIT_REV={rev}");
    println!("cargo:rustc-env=JIMBO_GIT_DIRTY={}", dirty(root));
    println!("cargo:rustc-env=JIMBO_SIM_REV={sim_rev}");
    println!("cargo:rustc-env=JIMBO_SIM_DIRTY={}", dirty(&sim));
}
