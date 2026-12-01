//! Line-oriented stepping environment for closed-loop macro-policy evaluation.
//!
//! The binary is intentionally small: it owns the simulated run loop, emits
//! one compact JSON object per line on stdout, and logs on stderr. At every
//! non-blind macro decision an external policy is asked for one legal-action
//! index. Blind stages stay with Micro, exactly like the heuristic run loop in
//! `engine::run`.
//!
//! Protocol:
//!
//! ```text
//! {"type":"start","seed":123,"ante_cap":8,"policy":"external","fixture":null}
//! {"type":"decision","step":12,"stage":"shop",...,"legal_actions":[...]}
//! {"probe":[0,1]}
//! {"type":"probes","probes":[{"action_index":0,"done":false,...},...]}
//! {"action_index":3}
//! {"type":"done","win":true,"final_ante":8,"end_reason":"win","steps":42}
//! ```
//!
//! `--policy heuristic` runs the existing `Macro`/`Micro` policies to
//! termination without reading stdin. `--policy external` blocks for one
//! response per non-blind decision.
//!
//! A response may instead be a probe request: a list of legal-action indices
//! from the current decision. For each index the env clones the game and Micro
//! context, applies the action to the clone, and (when the clone enters a
//! blind) advances the clone through the same Macro consumable/Micro loop the
//! main env uses until it reaches another macro decision stage or a terminal.
//! Probing never mutates the main game or advances the main run's step count;
//! after the `probes` response the client still sends the normal
//! `{"action_index":N}` for the main run.
//!
//! A malformed, out-of-range, or otherwise invalid response emits a final
//! `{"type":"error"}` line and exits nonzero.

use std::{
    fs,
    io::{self, BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
};

use balatro_rs::{
    game::Game,
    stage::{Blind, End, Stage},
};
use jimbo::{
    config::MicroConfig,
    engine::{
        Macro, MacroAction,
        fixture::RunFixture,
        macros::{
            LastBlindFeedback, MacroObservation, MicroContext, MicroEstimate, legal_action_records,
            legal_macro_actions, legal_mask,
        },
        micro::{Micro, Plan},
        run::{AppliedMicroPlan, RunConfig, RunEnd, apply_micro_plan, new_run},
    },
};
use serde::Deserialize;
use serde_json::{Value as JsonValue, json};

const DEFAULT_DATASET_CONFIG: &str = "datasets/stage3/bench.yaml";
const DEFAULT_BENCH_CONFIG: &str = "bench.yaml";
const DEFAULT_ANTE_CAP: usize = 8;

const USAGE: &str = "\
jimbo-env [options]

  --seed <n>                 run seed (decimal or 0x hex); required unless
                             --fixture is given
  --ante-cap <n>             highest ante the run plays (default: 8); the
                             fixture cap wins when --fixture is given
  --config <path>            YAML file whose `micro` block configures the
                             planner (default: datasets/stage3/bench.yaml,
                             then bench.yaml)
  --policy heuristic|external
                             decision policy (default: heuristic)
  --max-steps <n>            harness step cap; reaching it ends the run with
                             end_reason \"step_cap\" (default: RunConfig::new)
  --fixture <path>           start from a saved RunFixture instead of ante 1
  --help                     show this help
";

/// How non-blind macro decisions are made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Policy {
    Heuristic,
    External,
}

impl Policy {
    fn as_str(self) -> &'static str {
        match self {
            Self::Heuristic => "heuristic",
            Self::External => "external",
        }
    }
}

/// Parsed command line.
#[derive(Debug, Default)]
struct Cli {
    seed: Option<u64>,
    ante_cap: Option<usize>,
    config: Option<PathBuf>,
    policy: Option<Policy>,
    max_steps: Option<usize>,
    fixture: Option<PathBuf>,
}

/// The YAML surface we consume. Unknown top-level keys are ignored, while the
/// `micro` block is parsed by `MicroConfig`'s own (strict) serde rules.
#[derive(Debug, Default, Deserialize)]
struct DatasetConfig {
    #[serde(default)]
    micro: Option<MicroConfig>,
}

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
enum Request {
    Action(usize),
    Probe(Vec<usize>),
}

fn main() {
    let _ = pretty_env_logger::try_init();

    let stdout = io::stdout();
    let mut writer = BufWriter::new(stdout.lock());
    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin.lock());

    if let Err(message) = run_env(&mut reader, &mut writer) {
        eprintln!("jimbo-env: {message}");
        let _ = write_json(&mut writer, &json!({"type": "error", "message": message}));
        let _ = writer.flush();
        std::process::exit(1);
    }
}

fn run_env<R: BufRead, W: Write>(reader: &mut R, writer: &mut W) -> Result<(), String> {
    let cli = parse_cli()?;
    let config_path = resolve_config_path(&cli)?;
    let micro_config = load_micro_config(&config_path)?;
    let policy = cli.policy.unwrap_or(Policy::Heuristic);

    let (mut game, seed, ante_cap, fixture) = match &cli.fixture {
        Some(path) => {
            let fixture = RunFixture::load(path)?;
            (fixture.game, fixture.seed, fixture.cap, Some(path.clone()))
        }
        None => {
            let seed = cli
                .seed
                .ok_or_else(|| "--seed is required unless --fixture is given".to_string())?;
            let ante_cap = cli.ante_cap.unwrap_or(DEFAULT_ANTE_CAP);
            if ante_cap == 0 {
                return Err("--ante-cap must be at least 1".to_string());
            }
            (new_run(seed, ante_cap), seed, ante_cap, None)
        }
    };
    if ante_cap == 0 {
        return Err("ante cap must be at least 1".to_string());
    }

    write_json(
        writer,
        &json!({
            "type": "start",
            "seed": seed,
            "ante_cap": ante_cap,
            "policy": policy.as_str(),
            "fixture": fixture.as_ref().map(|path| path.display().to_string()),
        }),
    )?;

    let mut run_config = RunConfig::new(ante_cap);
    if let Some(max_steps) = cli.max_steps {
        run_config.max_steps = max_steps;
    }
    let micro = Micro::with_config(micro_config);
    let macros = Macro::default();

    let (end, final_ante, steps) = {
        let mut env = Env {
            game: &mut game,
            policy,
            run_config: &run_config,
            ante_cap,
            micro: &micro,
            macros: &macros,
            reader,
            writer,
            steps: 0,
            micro_context: MicroContext::default(),
        };
        let end = env.run()?;
        (end, env.game.ante_current.as_usize(), env.steps)
    };

    write_json(
        writer,
        &json!({
            "type": "done",
            "win": end == RunEnd::Win,
            "final_ante": final_ante,
            "end_reason": end_reason(end),
            "steps": steps,
        }),
    )?;
    Ok(())
}

/// State for one stepped run.
struct Env<'a, R: BufRead, W: Write> {
    game: &'a mut Game,
    policy: Policy,
    run_config: &'a RunConfig,
    ante_cap: usize,
    micro: &'a Micro,
    macros: &'a Macro,
    reader: &'a mut R,
    writer: &'a mut W,
    /// Completed macro decisions plus blind Micro plans. Probes never
    /// increment it.
    steps: usize,
    micro_context: MicroContext,
}

impl<R: BufRead, W: Write> Env<'_, R, W> {
    fn run(&mut self) -> Result<RunEnd, String> {
        loop {
            // The current-blind estimate is only meaningful while a blind is
            // in progress. Any other stage clears it; last-blind feedback
            // persists.
            if !matches!(self.game.stage, Stage::Blind(_)) {
                self.micro_context.current_blind = None;
            }

            // A terminal game wins over a step cap that happened to land on
            // the same action.
            if let Some(end) = terminal_end(self.game) {
                return Ok(end);
            }
            if self.steps >= self.run_config.max_steps {
                return Ok(RunEnd::StepCap);
            }

            match self.game.stage {
                Stage::Blind(_) => {
                    // Micro owns every step of a blind; the helper also
                    // enforces the blind and harness step caps.
                    if let Some(end) = advance_blind_until_macro(
                        self.game,
                        &mut self.micro_context,
                        self.micro,
                        self.macros,
                        self.run_config,
                        self.ante_cap,
                        &mut self.steps,
                    )? {
                        return Ok(end);
                    }
                }
                Stage::End(End::Win) => return Ok(RunEnd::Win),
                Stage::End(End::Lose) => return Ok(RunEnd::Lose),
                Stage::PreBlind() | Stage::PostBlind() | Stage::Shop() | Stage::PackOpen() => {
                    self.macro_step()?;
                }
                Stage::TarotHand(_) | Stage::SpectralHand(_) => {
                    return Err(format!(
                        "no macro policy for stage {:?}; the simulator should apply \
                         pack Tarots/Spectrals immediately",
                        self.game.stage
                    ));
                }
            }

            if self.game.ante_current.as_usize() > self.ante_cap {
                // Defensive: a cap mismatch must not walk into endless antes.
                return Ok(if matches!(self.game.stage, Stage::End(End::Win)) {
                    RunEnd::Win
                } else {
                    RunEnd::Lose
                });
            }
        }
    }

    /// Macro owns every non-blind stage.
    fn macro_step(&mut self) -> Result<(), String> {
        let legal = legal_macro_actions(self.game);
        let action = match self.policy {
            Policy::Heuristic => self
                .macros
                .run_action(self.game)
                .ok_or_else(|| format!("no heuristic macro action for {:?}", self.game.stage))?,
            Policy::External => {
                let observation =
                    MacroObservation::from_game_with_context(self.game, Some(&self.micro_context));
                let records = legal_action_records(&legal);
                let mask = legal_mask(&legal);
                let step = self.steps;
                let stage = observation.stage.clone();
                let ante = observation.ante;
                let micro_context = serde_json::to_value(&observation.micro_context)
                    .map_err(|error| format!("encode micro_context: {error}"))?;
                write_json(
                    self.writer,
                    &json!({
                        "type": "decision",
                        "step": step,
                        "stage": stage,
                        "ante": ante,
                        "observation": observation,
                        "legal_actions": records,
                        "legal_mask": mask,
                        "micro_context": micro_context,
                    }),
                )?;

                loop {
                    match read_request(self.reader)? {
                        Request::Action(index) => {
                            break legal.get(index).cloned().ok_or_else(|| {
                                format!(
                                    "action_index {index} is out of range: {} legal action(s) \
                                     at step {step}",
                                    legal.len()
                                )
                            })?;
                        }
                        Request::Probe(indices) => {
                            if indices.len() > legal.len() {
                                return Err(format!(
                                    "probe requests {} actions but only {} are legal at step \
                                     {step}",
                                    indices.len(),
                                    legal.len()
                                ));
                            }
                            let mut probes = Vec::with_capacity(indices.len());
                            for index in indices {
                                let action = legal.get(index).ok_or_else(|| {
                                    format!(
                                        "probe action index {index} is out of range: {} legal \
                                         action(s) at step {step}",
                                        legal.len()
                                    )
                                })?;
                                probes.push(probe_action(
                                    self.game,
                                    &self.micro_context,
                                    index,
                                    action,
                                    self.micro,
                                    self.macros,
                                    self.run_config,
                                    self.ante_cap,
                                    self.steps,
                                )?);
                            }
                            write_json(self.writer, &json!({"type": "probes", "probes": probes}))?;
                        }
                    }
                }
            }
        };

        let step = self.steps;
        action
            .execute_sim(self.game)
            .map_err(|error| format!("macro action {action:?} failed at step {step}: {error}"))?;
        self.steps += 1;
        Ok(())
    }
}

/// Run Micro (and Macro's in-hand consumable) until the stage is no longer
/// `Blind`, the run ends, or the harness step cap fires.
///
/// This is the single blind-advancement path shared by the main env loop and
/// speculative probes, so a probe predicts exactly what the main run would do.
/// `steps` is the caller's main-run step count; a probe passes its speculative
/// counter.
#[allow(clippy::too_many_arguments)]
fn advance_blind_until_macro(
    game: &mut Game,
    micro_context: &mut MicroContext,
    micro: &Micro,
    macros: &Macro,
    run_config: &RunConfig,
    ante_cap: usize,
    steps: &mut usize,
) -> Result<Option<RunEnd>, String> {
    let mut blind_steps = 0usize;
    loop {
        if let Some(end) = terminal_end(game) {
            micro_context.current_blind = None;
            return Ok(Some(end));
        }
        if !matches!(game.stage, Stage::Blind(_)) {
            // The current-blind estimate only applies while a blind is in
            // progress; the main loop applies the same clear at this point.
            micro_context.current_blind = None;
            return Ok(None);
        }
        if *steps >= run_config.max_steps {
            return Ok(Some(RunEnd::StepCap));
        }

        blind_steps += 1;
        if blind_steps > run_config.max_blind_steps {
            return Err(format!(
                "blind {:?} did not terminate within {} decisions",
                game.blind, run_config.max_blind_steps
            ));
        }
        blind_step(game, micro_context, micro, macros, *steps)?;
        *steps += 1;

        if game.ante_current.as_usize() > ante_cap {
            // Defensive: a cap mismatch must not walk into endless antes.
            return Ok(Some(if matches!(game.stage, Stage::End(End::Win)) {
                RunEnd::Win
            } else {
                RunEnd::Lose
            }));
        }
    }
}

/// Macro may spend an in-hand consumable, then Micro owns the blind.
fn blind_step(
    game: &mut Game,
    micro_context: &mut MicroContext,
    micro: &Micro,
    macros: &Macro,
    step: usize,
) -> Result<(), String> {
    if let Some(action) = macros.blind_consumable(game) {
        action.execute_sim(game).map_err(|error| {
            format!("blind consumable {action:?} failed at step {step}: {error}")
        })?;
        return Ok(());
    }

    let blind_ante = game.ante_current.as_usize();
    let blind_name = game.blind.map(blind_name);
    let score_before = game.score;
    let required_score = game.required_score();
    let intent = macros.blind_intent(game);
    let plan = match intent {
        Some(intent) => micro.decide_with_intent(game, intent),
        None => micro.decide(game),
    };
    let applied = apply_micro_plan(game, &plan)
        .map_err(|error| format!("apply micro plan at step {step}: {error}"))?;

    let margin = if applied.cleared {
        plan.predicted
            .as_ref()
            .map(|prediction| (score_before + prediction.score - required_score).max(0.0))
    } else {
        None
    };
    update_micro_context(
        micro_context,
        &plan,
        &applied,
        margin,
        blind_ante,
        blind_name,
    );

    *game = applied.game;
    Ok(())
}

/// Speculatively apply one legal action on a clone and encode the next macro
/// decision or terminal state.
///
/// The clone uses the main run's current `steps` as its step-counter baseline,
/// so a probe that reaches the harness cap reports the same `step_cap` end the
/// main loop would. The main game and context are never mutated.
#[allow(clippy::too_many_arguments)]
fn probe_action(
    game: &Game,
    micro_context: &MicroContext,
    action_index: usize,
    action: &MacroAction,
    micro: &Micro,
    macros: &Macro,
    run_config: &RunConfig,
    ante_cap: usize,
    steps: usize,
) -> Result<JsonValue, String> {
    let mut simulated = game.clone();
    let mut context = micro_context.clone();
    action.execute_sim(&mut simulated).map_err(|error| {
        format!("probe action {action_index} ({action:?}) failed at step {steps}: {error}")
    })?;

    let mut probe_steps = steps.saturating_add(1);
    let mut end = terminal_end(&simulated);
    if end.is_none() && matches!(simulated.stage, Stage::Blind(_)) {
        end = advance_blind_until_macro(
            &mut simulated,
            &mut context,
            micro,
            macros,
            run_config,
            ante_cap,
            &mut probe_steps,
        )?;
    }

    // Match the main loop's end-of-iteration ante guard before its step-cap
    // check.
    if end.is_none() && simulated.ante_current.as_usize() > ante_cap {
        end = Some(if matches!(simulated.stage, Stage::End(End::Win)) {
            RunEnd::Win
        } else {
            RunEnd::Lose
        });
    }
    if end.is_none() && probe_steps >= run_config.max_steps {
        end = Some(RunEnd::StepCap);
    }
    if end.is_none()
        && matches!(
            simulated.stage,
            Stage::TarotHand(_) | Stage::SpectralHand(_)
        )
    {
        return Err(format!(
            "probe action {action_index} reached unsupported stage {:?}",
            simulated.stage
        ));
    }

    let observation = MacroObservation::from_game_with_context(&simulated, Some(&context));
    let stage = observation.stage.clone();
    let ante = observation.ante;
    let micro_context = serde_json::to_value(&observation.micro_context)
        .map_err(|error| format!("encode probe micro_context: {error}"))?;

    Ok(match end {
        Some(end) => json!({
            "action_index": action_index,
            "done": true,
            "stage": stage,
            "ante": ante,
            "observation": JsonValue::Null,
            "micro_context": JsonValue::Null,
            "win": end == RunEnd::Win,
            "final_ante": simulated.ante_current.as_usize(),
            "end_reason": end_reason(end),
        }),
        None => json!({
            "action_index": action_index,
            "done": false,
            "stage": stage,
            "ante": ante,
            "observation": observation,
            "micro_context": micro_context,
            "win": JsonValue::Null,
            "final_ante": JsonValue::Null,
            "end_reason": JsonValue::Null,
        }),
    })
}

fn update_micro_context(
    context: &mut MicroContext,
    plan: &Plan,
    applied: &AppliedMicroPlan,
    margin: Option<f64>,
    ante: usize,
    blind: Option<&'static str>,
) {
    if applied.cleared || applied.lost {
        context.last_blind = Some(LastBlindFeedback {
            p_clear: plan.p_clear,
            expected_cash: plan.expected_cash,
            margin,
            cleared: applied.cleared,
            ante,
            blind: blind.map(str::to_string),
        });
        context.current_blind = None;
    } else {
        context.current_blind = Some(MicroEstimate {
            p_clear: plan.p_clear,
            expected_cash: plan.expected_cash,
        });
    }
}

fn terminal_end(game: &Game) -> Option<RunEnd> {
    match game.stage {
        Stage::End(End::Win) => Some(RunEnd::Win),
        Stage::End(End::Lose) => Some(RunEnd::Lose),
        _ => None,
    }
}

fn end_reason(end: RunEnd) -> &'static str {
    match end {
        RunEnd::Win => "win",
        RunEnd::Lose => "lose",
        RunEnd::StepCap => "step_cap",
    }
}

fn blind_name(blind: Blind) -> &'static str {
    match blind {
        Blind::Small => "small",
        Blind::Big => "big",
        Blind::Boss => "boss",
    }
}

fn write_json<W: Write>(writer: &mut W, value: &JsonValue) -> Result<(), String> {
    serde_json::to_writer(&mut *writer, value).map_err(|error| format!("write JSON: {error}"))?;
    writer
        .write_all(b"\n")
        .map_err(|error| format!("write newline: {error}"))?;
    writer
        .flush()
        .map_err(|error| format!("flush stdout: {error}"))
}

fn read_request<R: BufRead>(reader: &mut R) -> Result<Request, String> {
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

// ---------------------------------------------------------------------------
// CLI and configuration
// ---------------------------------------------------------------------------

fn parse_cli() -> Result<Cli, String> {
    parse_cli_from(std::env::args().skip(1))
}

fn parse_cli_from<I>(args: I) -> Result<Cli, String>
where
    I: IntoIterator<Item = String>,
{
    let mut cli = Cli::default();
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--seed" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--seed needs a value".to_string())?;
                cli.seed = Some(parse_u64(&value)?);
            }
            "--ante-cap" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--ante-cap needs a value".to_string())?;
                cli.ante_cap = Some(parse_number("--ante-cap", &value)?);
            }
            "--config" => {
                cli.config = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| "--config needs a path".to_string())?,
                ));
            }
            "--policy" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--policy needs a value".to_string())?;
                cli.policy = Some(match value.as_str() {
                    "heuristic" => Policy::Heuristic,
                    "external" => Policy::External,
                    other => {
                        return Err(format!(
                            "unknown policy {other:?}; expected heuristic or external"
                        ));
                    }
                });
            }
            "--max-steps" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--max-steps needs a value".to_string())?;
                cli.max_steps = Some(parse_number("--max-steps", &value)?);
            }
            "--fixture" => {
                cli.fixture = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| "--fixture needs a path".to_string())?,
                ));
            }
            "--help" | "-h" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}\n\n{USAGE}")),
        }
    }
    Ok(cli)
}

fn parse_u64(value: &str) -> Result<u64, String> {
    let trimmed = value.trim();
    let parsed = match trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        Some(hex) => u64::from_str_radix(hex, 16),
        None => trimmed.parse(),
    };
    parsed.map_err(|_| format!("--seed must be a number, got {value:?}"))
}

fn parse_number(name: &str, value: &str) -> Result<usize, String> {
    value
        .parse()
        .map_err(|_| format!("{name} must be a non-negative number, got {value:?}"))
}

fn resolve_config_path(cli: &Cli) -> Result<PathBuf, String> {
    if let Some(path) = &cli.config {
        return Ok(path.clone());
    }
    let dataset = Path::new(DEFAULT_DATASET_CONFIG);
    if dataset.is_file() {
        return Ok(dataset.to_path_buf());
    }
    Ok(PathBuf::from(DEFAULT_BENCH_CONFIG))
}

fn load_micro_config(path: &Path) -> Result<MicroConfig, String> {
    let source = fs::read_to_string(path)
        .map_err(|error| format!("read config {}: {error}", path.display()))?;
    let config: DatasetConfig = serde_yaml_ng::from_str(&source)
        .map_err(|error| format!("parse config {}: {error}", path.display()))?;
    Ok(config.micro.unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use jimbo::engine::MacroAction;

    use super::*;

    #[test]
    fn parses_hex_and_decimal_seeds() {
        assert_eq!(parse_u64("123").unwrap(), 123);
        assert_eq!(parse_u64("0x5EED").unwrap(), 0x5EED);
        assert!(parse_u64("nope").is_err());
    }

    #[test]
    fn parses_the_documented_cli() {
        let cli = parse_cli_from(
            [
                "--seed",
                "1",
                "--ante-cap",
                "3",
                "--config",
                "custom.yaml",
                "--policy",
                "external",
                "--max-steps",
                "9",
                "--fixture",
                "fixture.json",
            ]
            .into_iter()
            .map(str::to_string),
        )
        .expect("cli");
        assert_eq!(cli.seed, Some(1));
        assert_eq!(cli.ante_cap, Some(3));
        assert_eq!(cli.config, Some(PathBuf::from("custom.yaml")));
        assert_eq!(cli.policy, Some(Policy::External));
        assert_eq!(cli.max_steps, Some(9));
        assert_eq!(cli.fixture, Some(PathBuf::from("fixture.json")));
    }

    #[test]
    fn unknown_top_level_yaml_keys_are_ignored() {
        let config: DatasetConfig = serde_yaml_ng::from_str(
            "cases: 10\nmode: run\nmicro:\n  worlds: 1\n  search_budget_ms: 0\n",
        )
        .expect("config");
        assert_eq!(config.micro.expect("micro").worlds, 1);
    }

    #[test]
    fn end_reasons_are_stable() {
        assert_eq!(end_reason(RunEnd::Win), "win");
        assert_eq!(end_reason(RunEnd::Lose), "lose");
        assert_eq!(end_reason(RunEnd::StepCap), "step_cap");
    }

    #[test]
    fn blind_names_match_the_observation_vocabulary() {
        assert_eq!(blind_name(Blind::Small), "small");
        assert_eq!(blind_name(Blind::Big), "big");
        assert_eq!(blind_name(Blind::Boss), "boss");
    }

    #[test]
    fn serialized_action_records_use_the_macro_serde_shape() {
        let action = MacroAction::BuyJoker(2);
        let value = serde_json::to_value(&action).expect("serialize");
        assert_eq!(value, json!({"BuyJoker": 2}));
        assert_eq!(action.key(), "buy_joker:2");
    }
}
