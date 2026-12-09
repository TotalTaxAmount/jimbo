//! Attach-only live bridge between BalatroBot and Jimbo's policies.
//!
//! `jimbo-live` never starts, restores, or forces a run. It imports the
//! currently running game, lets the Rust T5 macro/Micro teachers play by
//! default, and can instead ask an external policy (the Python entity Q model)
//! for one legal macro action at every macro decision, including blinds.
//!
//! For T5, Macro may take any number of in-blind Joker/consumable sales or
//! consumable uses before Micro plays one hand. `ContinueBlind` hands that one
//! hand to Micro. For `--policy external`, blind decisions expose the same
//! legal actions and the same probe protocol as non-blind decisions; a
//! non-continue action keeps the blind open, and `ContinueBlind` runs exactly
//! one Micro play/discard before the next decision. Non-blind stages use
//! `Macro::run_action` for `--policy t5`, or emit the same JSON-lines decision
//! shape as `jimbo-env` and block for `{"action_index": N}` for `--policy
//! external`. External value policies may also ask the bridge to clone live
//! states with `{"probe":[indices]}`; the bridge answers with the same
//! speculative probe records used by `jimbo-env`. Q policies score the
//! decision's existing legal actions directly.
//!
//! Every executed action is logged to stderr. A malformed response, an
//! out-of-range action, an invalid Micro plan, or a Tarot/Spectral hand stage
//! stops the bridge with an `{"type":"error"}` line instead of guessing.

use std::{
    future::Future,
    io::{self, BufRead, BufReader, BufWriter, Write},
    path::PathBuf,
    time::Duration,
};

mod probe;

use balatro_rs::{
    game::Game,
    stage::{End, Stage},
};
use jimbo::{
    balatrobot::{BalatroBot, DEFAULT_HOST},
    engine::{
        Macro, MacroAction,
        live::ExecuteLive,
        macros::{
            LastBlindFeedback, MacroObservation, MicroContext, MicroEstimate, POLICY_ID,
            legal_action_records, legal_macro_actions, legal_mask, observation::blind_key,
            policy_config_hash,
        },
        micro::{Action as MicroAction, BlindIntent, Micro, Plan},
        run::RunConfig,
    },
    protocol::{Request, read_request_skipping_blank, write_json},
};
use serde_json::json;

const DEFAULT_PORT: u16 = 12346;
const DEFAULT_MAX_STEPS: usize = 1000;
const RPC_TIMEOUT: Duration = Duration::from_secs(30);
const USAGE: &str = "\
jimbo-live [options]

  --policy t5|external        macro policy (default: t5); external emits
                              JSON decisions on stdout and reads
                              {\"action_index\":N} on stdin
  --host <ip>                 BalatroBot host (default: 127.0.0.1)
  --port <n>                  BalatroBot port (default: 12346)
  --max-steps <n>             stop after this many live actions (default: 1000)
  --config <path>             YAML file whose `micro` block configures Micro
                              (default: datasets/stage3/bench.yaml, then
                              bench.yaml)
  --help                      show this help
";

/// How macro decisions are made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Policy {
    T5,
    External,
}

impl Policy {
    fn as_str(self) -> &'static str {
        match self {
            Self::T5 => "t5",
            Self::External => "external",
        }
    }
}

/// Parsed command line.
#[derive(Debug, Clone, PartialEq)]
struct Cli {
    policy: Policy,
    host: String,
    port: u16,
    max_steps: usize,
    config: Option<PathBuf>,
}

impl Default for Cli {
    fn default() -> Self {
        Self {
            policy: Policy::T5,
            host: DEFAULT_HOST.to_string(),
            port: DEFAULT_PORT,
            max_steps: DEFAULT_MAX_STEPS,
            config: None,
        }
    }
}

#[tokio::main]
async fn main() {
    let _ = pretty_env_logger::try_init();

    let stdout = io::stdout();
    let mut writer = BufWriter::new(stdout.lock());
    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin.lock());

    if let Err(message) = run_bridge(&mut reader, &mut writer).await {
        eprintln!("jimbo-live: {message}");
        let _ = write_json(&mut writer, &json!({"type": "error", "message": message}));
        let _ = writer.flush();
        std::process::exit(1);
    }
}

async fn run_bridge<R: BufRead, W: Write>(reader: &mut R, writer: &mut W) -> Result<(), String> {
    let cli = parse_cli()?;
    let config_path = resolve_config_path(&cli);
    let micro_config = jimbo::config::load_micro_config(&config_path)?;
    let micro = Micro::with_config(micro_config);
    let macros = Macro::default();

    let bot = BalatroBot::new(&cli.host, cli.port);
    match tokio::time::timeout(RPC_TIMEOUT, bot.health()).await {
        Ok(Ok(_)) => {}
        Ok(Err(error)) => {
            return Err(format!(
                "live client unavailable at {}:{}: {error}",
                cli.host, cli.port
            ));
        }
        Err(_) => {
            return Err(format!(
                "health check timed out after {}s at {}:{}",
                RPC_TIMEOUT.as_secs(),
                cli.host,
                cli.port
            ));
        }
    }

    let mut game = fetch_game(&bot).await?;
    write_json(
        writer,
        &json!({
            "type": "start",
            "policy": cli.policy.as_str(),
            "teacher": POLICY_ID,
            "teacher_config_hash": format!("0x{:016x}", policy_config_hash()),
            "bridge": "jimbo-live",
            "host": cli.host,
            "port": cli.port,
            "max_steps": cli.max_steps,
            "seed": game.seed_str.clone(),
            "seed_id": game.seed,
            "ante_cap": game.ante_end.as_usize(),
            "ante": game.ante_current.as_usize(),
            "deck": format!("{:?}", game.deck_variant),
            "stake": format!("{:?}", game.stake),
        }),
    )?;

    let mut micro_context = MicroContext::default();
    let mut steps = 0usize;
    loop {
        if !matches!(game.stage, Stage::Blind(_)) {
            micro_context.current_blind = None;
        }

        if let Some(end) = terminal_end(&game) {
            return write_done(writer, &game, end_reason(end), steps);
        }
        if steps >= cli.max_steps {
            return write_done(writer, &game, "step_cap", steps);
        }

        match game.stage {
            Stage::Blind(_) => {
                game = match cli.policy {
                    Policy::T5 => {
                        blind_step_t5(&bot, &mut micro_context, &micro, &macros, &game, steps)
                            .await?
                    }
                    Policy::External => {
                        blind_step_external(
                            reader,
                            writer,
                            &bot,
                            &mut micro_context,
                            &micro,
                            &game,
                            &cli,
                            steps,
                        )
                        .await?
                    }
                };
            }
            Stage::PreBlind() | Stage::PostBlind() | Stage::Shop() | Stage::PackOpen() => {
                game = macro_step(
                    reader,
                    writer,
                    &bot,
                    &macros,
                    &micro,
                    &micro_context,
                    &game,
                    &cli,
                    steps,
                )
                .await?;
            }
            Stage::TarotHand(_) | Stage::SpectralHand(_) => {
                return Err(format!(
                    "no live policy for stage {:?}; a Tarot/Spectral hand must be \
                     resolved by the client before the bridge can continue",
                    game.stage
                ));
            }
            Stage::End(_) => unreachable!("terminal stage handled above"),
        }
        steps += 1;
    }
}

/// One live blind step for the Rust T5 teacher.
///
/// Macro may take any number of in-blind Joker/consumable sales or consumable
/// uses. A non-continue action returns immediately so the bridge loop prompts
/// T5 again; `ContinueBlind` runs exactly one Micro play/discard.
async fn blind_step_t5(
    bot: &BalatroBot,
    micro_context: &mut MicroContext,
    micro: &Micro,
    macros: &Macro,
    game: &Game,
    step: usize,
) -> Result<Game, String> {
    if let Some(action) = macros.blind_action(game)
        && !matches!(action, MacroAction::ContinueBlind)
    {
        let after = live_timeout(
            &format!("blind action {action:?}"),
            action.execute_live(bot, game),
        )
        .await?;
        log_action(step, game, &action, &after);
        return Ok(after);
    }

    run_micro_blind(
        bot,
        micro_context,
        micro,
        macros.blind_intent(game),
        game,
        step,
    )
    .await
}

/// One live blind step for an external policy.
///
/// The external policy sees every legal blind macro action. A non-continue
/// action is applied and the bridge immediately asks for another decision;
/// `ContinueBlind` runs exactly one Micro play/discard.
#[allow(clippy::too_many_arguments)]
async fn blind_step_external<R: BufRead, W: Write>(
    reader: &mut R,
    writer: &mut W,
    bot: &BalatroBot,
    micro_context: &mut MicroContext,
    micro: &Micro,
    game: &Game,
    cli: &Cli,
    step: usize,
) -> Result<Game, String> {
    let mut legal = legal_macro_actions(game);
    if legal.is_empty() {
        // External policies still need a blind decision so they can hand off
        // to Micro and attach any available metadata.
        legal.push(MacroAction::ContinueBlind);
    }
    let action = external_decision(
        reader,
        writer,
        micro,
        micro_context,
        game,
        cli,
        &legal,
        step,
    )
    .await?;

    if matches!(action, MacroAction::ContinueBlind) {
        return run_micro_blind(bot, micro_context, micro, None, game, step).await;
    }
    let after = live_timeout(
        &format!("blind action {action:?}"),
        action.execute_live(bot, game),
    )
    .await?;
    log_action(step, game, &action, &after);
    Ok(after)
}

/// Run exactly one Micro play/discard and update the blind context.
async fn run_micro_blind(
    bot: &BalatroBot,
    micro_context: &mut MicroContext,
    micro: &Micro,
    intent: Option<BlindIntent>,
    game: &Game,
    step: usize,
) -> Result<Game, String> {
    let ante = game.ante_current.as_usize();
    let blind = game.blind.map(blind_key);
    let score_before = game.score;
    let required_score = game.required_score();
    let plan = match intent {
        Some(intent) => micro.decide_with_intent_and_belief(game, None, intent),
        None => micro.decide_with_belief(game, None),
    };
    let after = execute_micro_plan(bot, game, &plan).await?;

    let cleared =
        matches!(after.stage, Stage::PostBlind()) || matches!(after.stage, Stage::End(End::Win));
    let lost = matches!(after.stage, Stage::End(End::Lose));
    if cleared || lost {
        let margin = cleared
            .then(|| {
                plan.predicted
                    .as_ref()
                    .map(|prediction| (score_before + prediction.score - required_score).max(0.0))
            })
            .flatten();
        micro_context.last_blind = Some(LastBlindFeedback {
            p_clear: plan.p_clear,
            expected_cash: plan.expected_cash,
            margin,
            cleared,
            ante,
            blind: blind.map(str::to_string),
        });
        micro_context.current_blind = None;
    } else if matches!(after.stage, Stage::Blind(_)) {
        micro_context.current_blind = Some(MicroEstimate {
            p_clear: plan.p_clear,
            expected_cash: plan.expected_cash,
        });
    } else {
        micro_context.current_blind = None;
    }

    log_micro_action(step, game, &plan, &after);
    Ok(after)
}

/// Apply one Micro plan to the live client, re-reading the game after every
/// rearrangement so all later indices address the client's current hand.
async fn execute_micro_plan(bot: &BalatroBot, game: &Game, plan: &Plan) -> Result<Game, String> {
    let mut current = game.clone();
    if let Some(order) = &plan.joker_order {
        validate_permutation(order, current.jokers.len(), "joker_order")?;
        current = live_timeout(
            &format!("rearrange live jokers {order:?}"),
            bot.rearrange_jokers(order),
        )
        .await?;
        if !matches!(current.stage, Stage::Blind(_)) {
            return Err(format!(
                "joker rearrange left stage {:?}, expected Blind",
                current.stage
            ));
        }
    }

    let hand_len = current.available.cards().len();
    match &plan.action {
        MicroAction::Play => {
            if plan.play_count == 0 || plan.play_count > 5 {
                return Err(format!(
                    "micro play_count {} is not in 1..=5",
                    plan.play_count
                ));
            }
            if plan.fallback_play.len() != plan.play_count {
                return Err(format!(
                    "micro fallback has {} cards but play_count is {}",
                    plan.fallback_play.len(),
                    plan.play_count
                ));
            }
            validate_indices(&plan.fallback_play, hand_len, "fallback_play")?;

            if let Some(order) = &plan.hand_order {
                validate_permutation(order, hand_len, "hand_order")?;
                if order.len() < plan.play_count
                    || order[..plan.play_count] != plan.fallback_play[..]
                {
                    return Err(
                        "micro hand_order does not start with fallback_play cards".to_string()
                    );
                }
                current = live_timeout(
                    &format!("rearrange live hand {order:?}"),
                    bot.rearrange_hand(order),
                )
                .await?;
                if current.available.cards().len() != hand_len {
                    return Err(format!(
                        "live hand rearrange changed the hand size from {hand_len} to {}",
                        current.available.cards().len()
                    ));
                }
                let indices: Vec<usize> = (0..plan.play_count).collect();
                live_timeout(&format!("live play {indices:?}"), bot.play_hand(&indices)).await
            } else {
                live_timeout(
                    &format!("live play {:?}", plan.fallback_play),
                    bot.play_hand(&plan.fallback_play),
                )
                .await
            }
        }
        MicroAction::Discard(indices) => {
            if indices.is_empty() || indices.len() > 5 {
                return Err(format!(
                    "micro discard has {} cards, expected 1..=5",
                    indices.len()
                ));
            }
            validate_indices(indices, hand_len, "discard")?;
            if current.discards_remaining == 0 {
                return Err("micro discard plan has no discards remaining".to_string());
            }
            live_timeout(
                &format!("live discard {indices:?}"),
                bot.discard_hand(indices),
            )
            .await
        }
    }
}

/// One non-blind macro decision, owned by Macro (t5) or the external policy.
#[allow(clippy::too_many_arguments)]
async fn macro_step<R: BufRead, W: Write>(
    reader: &mut R,
    writer: &mut W,
    bot: &BalatroBot,
    macros: &Macro,
    micro: &Micro,
    micro_context: &MicroContext,
    game: &Game,
    cli: &Cli,
    step: usize,
) -> Result<Game, String> {
    let action = match cli.policy {
        Policy::T5 => macros
            .run_action(game)
            .ok_or_else(|| format!("no t5 macro action for stage {:?}", game.stage))?,
        Policy::External => {
            let legal = legal_macro_actions(game);
            if legal.is_empty() {
                return Err(format!(
                    "external policy has no legal macro actions at stage {:?}",
                    game.stage
                ));
            }
            external_decision(
                reader,
                writer,
                micro,
                micro_context,
                game,
                cli,
                &legal,
                step,
            )
            .await?
        }
    };

    let after = live_timeout(
        &format!("macro action {action:?}"),
        action.execute_live(bot, game),
    )
    .await?;
    log_action(step, game, &action, &after);
    Ok(after)
}

/// Emit one external-policy decision and read the chosen action or probes.
#[allow(clippy::too_many_arguments)]
async fn external_decision<R: BufRead, W: Write>(
    reader: &mut R,
    writer: &mut W,
    micro: &Micro,
    micro_context: &MicroContext,
    game: &Game,
    cli: &Cli,
    legal: &[MacroAction],
    step: usize,
) -> Result<MacroAction, String> {
    let observation = MacroObservation::from_game_with_context(game, Some(micro_context));
    let stage = observation.stage.clone();
    let ante = observation.ante;
    let micro_context_value = serde_json::to_value(&observation.micro_context)
        .map_err(|error| format!("encode micro_context: {error}"))?;
    write_json(
        writer,
        &json!({
            "type": "decision",
            "step": step,
            "stage": stage,
            "ante": ante,
            "observation": observation,
            "legal_actions": legal_action_records(legal),
            "legal_mask": legal_mask(legal),
            "micro_context": micro_context_value,
        }),
    )?;

    let ante_cap = game.ante_end.as_usize().max(game.ante_current.as_usize());
    let mut run_config = RunConfig::new(ante_cap);
    run_config.max_steps = cli.max_steps;

    loop {
        match read_request_skipping_blank(reader)? {
            Request::Action { index, .. } => {
                return legal.get(index).cloned().ok_or_else(|| {
                    format!(
                        "action_index {index} is out of range: {} legal action(s) at step \
                         {step}",
                        legal.len()
                    )
                });
            }
            Request::Probe(indices) => {
                let mut probes = Vec::with_capacity(indices.len());
                for index in indices {
                    let probe_action = legal.get(index).ok_or_else(|| {
                        format!(
                            "probe action index {index} is out of range: {} legal action(s) \
                             at step {step}",
                            legal.len()
                        )
                    })?;
                    probes.push(probe::probe_action(
                        game,
                        micro_context,
                        index,
                        probe_action,
                        micro,
                        &run_config,
                        ante_cap,
                        step,
                    )?);
                }
                write_json(writer, &json!({"type": "probes", "probes": probes}))?;
            }
        }
    }
}

async fn fetch_game(bot: &BalatroBot) -> Result<Game, String> {
    match tokio::time::timeout(RPC_TIMEOUT, bot.get_gamestate()).await {
        Ok(Ok(game)) => Ok(game),
        Ok(Err(error)) => Err(format!("read live gamestate: {error}")),
        Err(_) => Err(format!(
            "gamestate timed out after {}s; the live client may be in a pack/tag state",
            RPC_TIMEOUT.as_secs()
        )),
    }
}

async fn live_timeout<T, E>(
    label: &str,
    future: impl Future<Output = Result<T, E>>,
) -> Result<T, String>
where
    E: std::fmt::Display,
{
    match tokio::time::timeout(RPC_TIMEOUT, future).await {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(error)) => Err(format!("{label}: {error}")),
        Err(_) => Err(format!(
            "{label} timed out after {}s; the live client may be in a pack/tag state",
            RPC_TIMEOUT.as_secs()
        )),
    }
}

fn write_done<W: Write>(
    writer: &mut W,
    game: &Game,
    end_reason: &str,
    steps: usize,
) -> Result<(), String> {
    write_json(
        writer,
        &json!({
            "type": "done",
            "win": end_reason == "win",
            "final_ante": game.ante_current.as_usize(),
            "end_reason": end_reason,
            "steps": steps,
        }),
    )
}

fn terminal_end(game: &Game) -> Option<End> {
    match game.stage {
        Stage::End(end) => Some(end),
        _ => None,
    }
}

fn end_reason(end: End) -> &'static str {
    match end {
        End::Win => "win",
        End::Lose => "lose",
    }
}

fn micro_action_label(action: &MicroAction) -> String {
    match action {
        MicroAction::Play => "play".to_string(),
        MicroAction::Discard(indices) => format!("discard:{indices:?}"),
    }
}

fn log_action(step: usize, before: &Game, action: &MacroAction, after: &Game) {
    eprintln!(
        "jimbo-live: step={step} stage={:?} action={} -> stage={:?} ante={} score={} money={}",
        before.stage,
        action.key(),
        after.stage,
        after.ante_current.as_usize(),
        after.score,
        after.money
    );
}

fn log_micro_action(step: usize, before: &Game, plan: &Plan, after: &Game) {
    eprintln!(
        "jimbo-live: step={step} stage={:?} action={} jokers={:?} hand={:?} fallback={:?} \
         -> stage={:?} ante={} score={} money={}",
        before.stage,
        micro_action_label(&plan.action),
        plan.joker_order,
        plan.hand_order,
        plan.fallback_play,
        after.stage,
        after.ante_current.as_usize(),
        after.score,
        after.money
    );
}

fn validate_permutation(order: &[usize], len: usize, label: &str) -> Result<(), String> {
    if order.len() != len {
        return Err(format!(
            "{label} has {} entries for {len} items",
            order.len()
        ));
    }
    let mut seen = vec![false; len];
    for &index in order {
        if index >= len {
            return Err(format!("{label} index {index} out of range {len}"));
        }
        if seen[index] {
            return Err(format!("{label} repeats index {index}"));
        }
        seen[index] = true;
    }
    Ok(())
}

fn validate_indices(indices: &[usize], len: usize, label: &str) -> Result<(), String> {
    let mut seen = vec![false; len];
    for &index in indices {
        if index >= len {
            return Err(format!("{label} index {index} out of range {len}"));
        }
        if seen[index] {
            return Err(format!("{label} repeats index {index}"));
        }
        seen[index] = true;
    }
    Ok(())
}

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
            "--policy" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--policy needs a value".to_string())?;
                cli.policy = match value.as_str() {
                    "t5" => Policy::T5,
                    "external" => Policy::External,
                    other => {
                        return Err(format!("unknown policy {other:?}; expected t5 or external"));
                    }
                };
            }
            "--host" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--host needs a value".to_string())?;
                if value.trim().is_empty() {
                    return Err("--host must be a non-empty name".to_string());
                }
                cli.host = value;
            }
            "--port" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--port needs a value".to_string())?;
                cli.port = value
                    .parse()
                    .map_err(|_| format!("--port must be a number, got {value:?}"))?;
            }
            "--max-steps" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--max-steps needs a value".to_string())?;
                cli.max_steps = value
                    .parse()
                    .map_err(|_| format!("--max-steps must be a number, got {value:?}"))?;
            }
            "--config" => {
                cli.config = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| "--config needs a path".to_string())?,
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

fn resolve_config_path(cli: &Cli) -> PathBuf {
    jimbo::config::resolve_micro_config_path(cli.config.as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;
    use balatro_rs::{config::Config, stage::Blind};
    use jimbo::protocol::parse_request;
    use std::io::Cursor;

    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_string()).collect()
    }

    #[test]
    fn cli_defaults_to_t5_and_the_attach_endpoint() {
        let cli = parse_cli_from(args(&[])).expect("cli");
        assert_eq!(cli.policy, Policy::T5);
        assert_eq!(cli.host, "127.0.0.1");
        assert_eq!(cli.port, 12346);
        assert_eq!(cli.max_steps, 1000);
        assert_eq!(cli.config, None);
    }

    #[test]
    fn cli_accepts_external_policy_and_overrides() {
        let cli = parse_cli_from(args(&[
            "--policy",
            "external",
            "--host",
            "10.0.0.2",
            "--port",
            "9000",
            "--max-steps",
            "17",
            "--config",
            "custom.yaml",
        ]))
        .expect("cli");
        assert_eq!(cli.policy, Policy::External);
        assert_eq!(cli.host, "10.0.0.2");
        assert_eq!(cli.port, 9000);
        assert_eq!(cli.max_steps, 17);
        assert_eq!(cli.config, Some(PathBuf::from("custom.yaml")));
    }

    #[test]
    fn cli_rejects_unknown_policy_and_bad_numbers() {
        assert!(parse_cli_from(args(&["--policy", "model"])).is_err());
        assert!(parse_cli_from(args(&["--port", "nope"])).is_err());
        assert!(parse_cli_from(args(&["--max-steps", "-1"])).is_err());
        assert!(parse_cli_from(args(&["--host", ""])).is_err());
        assert!(parse_cli_from(args(&["--wat"])).is_err());
    }

    #[tokio::test]
    async fn external_blind_decision_emits_legal_actions_and_reads_continue() {
        let mut game = Game::new(Config::new());
        game.stage = Stage::Blind(Blind::Small);
        let legal = vec![MacroAction::ContinueBlind];
        let mut reader = Cursor::new(b"{\"action_index\":0}\n");
        let mut writer = Vec::new();

        let action = external_decision(
            &mut reader,
            &mut writer,
            &Micro::default(),
            &MicroContext::default(),
            &game,
            &Cli::default(),
            &legal,
            7,
        )
        .await
        .expect("blind decision");

        assert_eq!(action, MacroAction::ContinueBlind);
        let lines: Vec<serde_json::Value> = String::from_utf8(writer)
            .expect("utf8")
            .lines()
            .map(|line| serde_json::from_str(line).expect("decision JSON"))
            .collect();
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0]["type"], "decision");
        assert_eq!(lines[0]["stage"], "blind");
        assert_eq!(lines[0]["step"], 7);
        assert_eq!(lines[0]["legal_actions"][0]["key"], "continue_blind");
    }

    #[test]
    fn request_parser_distinguishes_actions_and_probes() {
        assert_eq!(
            parse_request("{\"action_index\": 3}\n").expect("action"),
            Request::Action {
                index: 3,
                intent: None,
            }
        );
        assert_eq!(
            parse_request("{\"action_index\": 3, \"intent\": \"Clear\"}\n")
                .expect("action with intent"),
            Request::Action {
                index: 3,
                intent: Some(jimbo::engine::micro::BlindIntent::Clear),
            }
        );
        assert_eq!(
            parse_request("{\"probe\": [0, 2]}").expect("probe"),
            Request::Probe(vec![0, 2])
        );
    }

    #[test]
    fn request_parser_rejects_ambiguous_or_malformed_lines() {
        assert!(parse_request("{}").is_err());
        assert!(parse_request("{\"action_index\": 1, \"probe\": [0]}").is_err());
        assert!(parse_request("not json").is_err());
        assert!(parse_request("{\"action_index\": -1}").is_err());
    }

    #[test]
    fn micro_index_validation_rejects_out_of_range_and_duplicates() {
        assert!(validate_indices(&[0, 2], 3, "play").is_ok());
        assert!(validate_indices(&[3], 3, "play").is_err());
        assert!(validate_indices(&[1, 1], 3, "play").is_err());
        assert!(validate_permutation(&[2, 0, 1], 3, "order").is_ok());
        assert!(validate_permutation(&[0, 2], 3, "order").is_err());
        assert!(validate_permutation(&[0, 0, 1], 3, "order").is_err());
        assert!(validate_permutation(&[0, 1, 3], 3, "order").is_err());
    }

    #[test]
    fn end_reasons_are_stable() {
        assert_eq!(end_reason(End::Win), "win");
        assert_eq!(end_reason(End::Lose), "lose");
        assert_eq!(blind_key(Blind::Small), "small");
        assert_eq!(blind_key(Blind::Big), "big");
        assert_eq!(blind_key(Blind::Boss), "boss");
    }
}
