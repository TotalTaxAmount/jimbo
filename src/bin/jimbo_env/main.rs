//! Line-oriented stepping environment for closed-loop macro-policy evaluation.
//!
//! The binary is intentionally small: it owns the simulated run loop, emits
//! one compact JSON object per line on stdout, and logs on stderr. At every
//! macro decision an external policy is asked for one legal-action index.
//! Blinds offer Joker/consumable sales, consumable uses, or `ContinueBlind`
//! before every Micro play/discard. A non-continue action keeps the blind
//! open; `ContinueBlind` runs exactly one Micro step, then the policy is asked
//! again. This matches the heuristic run loop in `engine::run`.
//!
//! Protocol:
//!
//! ```text
//! {"type":"start","seed":123,"ante_cap":8,"policy":"external","fixture":null,"deck":"Red","stake":"White"}
//! {"type":"decision","step":12,"stage":"shop",...,"legal_actions":[...]}
//! {"probe":[0,1]}
//! {"type":"probes","probes":[{"action_index":0,"done":false,...},...]}
//! {"action_index":3}
//! {"type":"done","win":true,"final_ante":8,"end_reason":"win","steps":42}
//! ```
//!
//! `--policy heuristic` runs the existing `Macro`/`Micro` policies to
//! termination without reading stdin. `--policy external` blocks for one
//! response per macro decision, including blind decisions.
//!
//! A response may instead be a probe request: a list of legal-action indices
//! from the current decision. For each index the env clones the game and Micro
//! context, applies the action to the clone, and reports the next macro
//! decision. A non-continue blind action leaves the next state as another
//! blind decision; `ContinueBlind` runs exactly one Micro play/discard first.
//! Probing never mutates the main game or advances the main run's step count;
//! after the `probes` response the client still sends the normal
//! `{"action_index":N}` for the main run.
//!
//! A malformed, out-of-range, or otherwise invalid response emits a final
//! `{"type":"error"}` line and exits nonzero.

use std::io::{self, BufRead, BufReader, BufWriter, Write};

use balatro_rs::{
    game::Game,
    stage::{End, Stage},
};
use balatro_types::{DeckVariant, Stake};
use jimbo::engine::{
    Macro, MacroAction,
    fixture::RunFixture,
    macros::{
        MacroObservation, MicroContext, POLICY_ID, legal_action_records, legal_macro_actions,
        legal_mask, policy_config_hash,
    },
    micro::{BlindIntent, Micro},
    run::{RunConfig, RunEnd, new_run_with_setup},
};
use serde_json::json;

mod blind;
mod cli;
mod probe;
mod protocol;

pub(crate) use blind::{advance_blind_once, end_reason, terminal_end};
pub(crate) use cli::{DEFAULT_ANTE_CAP, Policy, load_micro_config, parse_cli, resolve_config_path};
pub(crate) use probe::probe_action;
pub(crate) use protocol::{Request, read_request, write_json};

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

    let (mut game, seed, ante_cap, fixture, deck, stake) = match &cli.fixture {
        Some(path) => {
            let fixture = RunFixture::load(path)?;
            let deck = fixture.game.deck_variant;
            let stake = fixture.game.stake;
            (
                fixture.game,
                fixture.seed,
                fixture.cap,
                Some(path.clone()),
                deck,
                stake,
            )
        }
        None => {
            let seed = cli
                .seed
                .ok_or_else(|| "--seed is required unless --fixture is given".to_string())?;
            let ante_cap = cli.ante_cap.unwrap_or(DEFAULT_ANTE_CAP);
            if ante_cap == 0 {
                return Err("--ante-cap must be at least 1".to_string());
            }
            let deck = cli.deck.unwrap_or(DeckVariant::Red);
            let stake = cli.stake.unwrap_or(Stake::White);
            let game = new_run_with_setup(seed, ante_cap, deck, stake)?;
            (game, seed, ante_cap, None, deck, stake)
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
            "teacher": POLICY_ID,
            "teacher_config_hash": format!("0x{:016x}", policy_config_hash()),
            "fixture": fixture.as_ref().map(|path| path.display().to_string()),
            "deck": format!("{deck:?}"),
            "stake": format!("{stake:?}"),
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
            blind_steps: 0,
            blind_intent: None,
            micro_context: MicroContext::default(),
        };
        let end = env.run()?;
        (end, env.game.ante_current.as_usize(), env.steps)
    };

    let (final_score, final_target) = if end == RunEnd::Win {
        (
            game.last_score,
            game.last_clear_target.unwrap_or_else(|| game.required_score()),
        )
    } else {
        (game.score, game.required_score())
    };
    write_json(
        writer,
        &json!({
            "type": "done",
            "win": end == RunEnd::Win,
            "final_ante": final_ante,
            "end_reason": end_reason(end),
            "steps": steps,
            "final_score": final_score,
            "final_target": final_target,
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
    /// Completed actions in the current blind. Reset when the run leaves
    /// `Stage::Blind`.
    blind_steps: usize,
    /// Macro-selected hint for the current blind. External mode never reads
    /// the hand-written teacher intent.
    blind_intent: Option<BlindIntent>,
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
                self.blind_steps = 0;
                self.blind_intent = None;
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
                    if self.blind_steps >= self.run_config.max_blind_steps {
                        return Err(format!(
                            "blind {:?} did not terminate within {} decisions",
                            self.game.blind, self.run_config.max_blind_steps
                        ));
                    }

                    let mut legal = legal_macro_actions(self.game);
                    if legal.is_empty() && self.policy == Policy::External {
                        // External policies still need a blind decision so they
                        // can hand off to Micro and attach a Macro hint.
                        legal.push(MacroAction::ContinueBlind);
                    }
                    if !legal.is_empty() {
                        let action = match self.policy {
                            Policy::Heuristic => self
                                .macros
                                .blind_action(self.game)
                                .unwrap_or(MacroAction::ContinueBlind),
                            Policy::External => self.external_action(&legal)?,
                        };
                        if !matches!(action, MacroAction::ContinueBlind) {
                            let step = self.steps;
                            action.execute_sim(self.game).map_err(|error| {
                                format!(
                                    "blind macro action {action:?} failed at step {step}: \
                                     {error}"
                                )
                            })?;
                            self.steps += 1;
                            self.blind_steps += 1;
                            continue;
                        }
                    }

                    // Exactly one Micro play/discard, then the loop asks Macro
                    // again if the blind is still in progress.
                    let intent = match self.policy {
                        Policy::Heuristic => self.macros.blind_intent(self.game),
                        Policy::External => self.blind_intent,
                    };
                    if let Some(end) = advance_blind_once(
                        self.game,
                        &mut self.micro_context,
                        self.micro,
                        intent,
                        self.run_config,
                        self.ante_cap,
                        &mut self.steps,
                    )? {
                        return Ok(end);
                    }
                    self.blind_steps += 1;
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
            Policy::External => self.external_action(&legal)?,
        };

        let step = self.steps;
        action
            .execute_sim(self.game)
            .map_err(|error| format!("macro action {action:?} failed at step {step}: {error}"))?;
        self.steps += 1;
        Ok(())
    }

    /// Emit one decision and block for a legal action index or probe request.
    fn external_action(&mut self, legal: &[MacroAction]) -> Result<MacroAction, String> {
        let observation =
            MacroObservation::from_game_with_context(self.game, Some(&self.micro_context));
        let records = legal_action_records(legal);
        let mask = legal_mask(legal);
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
                Request::Action { index, intent } => {
                    self.blind_intent = intent;
                    return legal.get(index).cloned().ok_or_else(|| {
                        format!(
                            "action_index {index} is out of range: {} legal action(s) at step \
                             {step}",
                            legal.len()
                        )
                    });
                }
                Request::Probe(indices) => {
                    if indices.len() > legal.len() {
                        return Err(format!(
                            "probe requests {} actions but only {} are legal at step {step}",
                            indices.len(),
                            legal.len()
                        ));
                    }
                    let mut probes = Vec::with_capacity(indices.len());
                    for index in indices {
                        let action = legal.get(index).ok_or_else(|| {
                            format!(
                                "probe action index {index} is out of range: {} legal action(s) \
                                 at step {step}",
                                legal.len()
                            )
                        })?;
                        probes.push(probe_action(
                            self.game,
                            &self.micro_context,
                            index,
                            action,
                            self.micro,
                            self.blind_intent,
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
}

#[cfg(test)]
mod tests;
