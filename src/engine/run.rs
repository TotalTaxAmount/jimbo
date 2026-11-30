//! Simulated full-run loop and the minimal shop policy.
//!
//! The micro planner chooses a hand play or discard inside one blind. This
//! module drives everything around it: selecting the next blind, cashing out,
//! shopping, skipping packs, and stopping when the run wins, loses, or hits
//! the step cap. Blind decisions are injected by the caller so the same loop
//! can be used by the bench's sim-only validation and, later, by a live
//! driver.
//!
//! The shop policy is deliberately minimal and is not a macro planner. It
//! buys an affordable Joker when a slot is free, prefers purchases that keep
//! the $5 interest boundary intact, and always leaves the shop.

use std::{
    fmt,
    time::{Duration, Instant},
};

use balatro_rs::{
    config::Config as GameConfig,
    error::GameError,
    game::Game,
    stage::{Blind, BlindExt, End, Stage},
};

use crate::engine::MacroAction;

/// Money the minimal policy tries to keep in reserve before buying a Joker.
///
/// Interest pays one dollar per $5 held, so spending below this boundary
/// costs long-term income. Free offers are always taken.
pub const INTEREST_FLOOR: usize = 5;

/// Hard limits for one simulated run.
#[derive(Debug, Clone, Copy)]
pub struct RunConfig {
    /// Highest ante the run may play. Beating the Boss Blind of this ante
    /// wins the run.
    pub ante_cap: usize,
    /// Maximum number of macro/micro steps across the whole run.
    pub max_steps: usize,
    /// Maximum number of decisions inside one blind.
    pub max_blind_steps: usize,
}

impl RunConfig {
    /// Limits sized for `ante_cap`: three blinds per ante, each with enough
    /// decisions for plays and discards, plus shop/pack transitions.
    pub fn new(ante_cap: usize) -> Self {
        let ante_cap = ante_cap.max(1);
        Self {
            ante_cap,
            max_steps: ante_cap
                .saturating_mul(3)
                .saturating_add(2)
                .saturating_mul(200),
            max_blind_steps: 200,
        }
    }
}

/// How a simulated run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunEnd {
    /// Cleared the Boss Blind of `ante_cap`.
    Win,
    /// Lost a blind or ran out of plays.
    Lose,
    /// The step cap fired before the run reached a terminal stage.
    StepCap,
}

/// Counts of the macro actions the minimal policy can emit.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MacroCounts {
    pub select_blind: usize,
    pub cash_out: usize,
    pub buy_joker: usize,
    pub leave_shop: usize,
    pub skip_pack: usize,
}

impl MacroCounts {
    /// Record one executed action. Actions outside the minimal policy are
    /// ignored; the loop does not emit them.
    pub fn record(&mut self, action: &MacroAction) {
        match action {
            MacroAction::SelectBlind(_) => self.select_blind += 1,
            MacroAction::CashOut => self.cash_out += 1,
            MacroAction::BuyJoker(_) => self.buy_joker += 1,
            MacroAction::LeaveShop => self.leave_shop += 1,
            MacroAction::SkipPack => self.skip_pack += 1,
            _ => {}
        }
    }

    pub fn total(&self) -> usize {
        self.select_blind + self.cash_out + self.buy_joker + self.leave_shop + self.skip_pack
    }

    /// Accumulate another run's counts.
    pub fn merge(&mut self, other: Self) {
        self.select_blind += other.select_blind;
        self.cash_out += other.cash_out;
        self.buy_joker += other.buy_joker;
        self.leave_shop += other.leave_shop;
        self.skip_pack += other.skip_pack;
    }
}

/// Observed result of one simulated run.
#[derive(Debug, Clone)]
pub struct RunOutcome {
    pub end: RunEnd,
    /// Ante the run was on when it ended. A win equals `ante_cap`.
    pub final_ante: usize,
    pub money: usize,
    /// How many shops the run entered.
    pub shops: usize,
    pub steps: usize,
    pub macro_counts: MacroCounts,
    pub elapsed: Duration,
}

/// Reasons the loop cannot continue.
#[derive(Debug)]
pub enum RunError {
    /// A macro action was rejected by the simulator.
    Macro {
        action: MacroAction,
        stage: Stage,
        error: GameError,
    },
    /// The injected blind player reported a failure (panic, invalid plan...).
    BlindFailed(String),
    /// A blind used more than `max_blind_steps` decisions.
    BlindStepCap { blind: Blind, steps: usize },
    /// The policy has no answer for this stage.
    UnsupportedStage(Stage),
}

impl fmt::Display for RunError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Macro {
                action,
                stage,
                error,
            } => write!(
                formatter,
                "macro action {action:?} failed in stage {stage:?}: {error}"
            ),
            Self::BlindFailed(message) => write!(formatter, "blind step failed: {message}"),
            Self::BlindStepCap { blind, steps } => write!(
                formatter,
                "blind {blind:?} did not terminate within {steps} decisions"
            ),
            Self::UnsupportedStage(stage) => {
                write!(formatter, "no run policy for stage {stage:?}")
            }
        }
    }
}

impl std::error::Error for RunError {}

/// Build a fresh deterministic run at ante 1.
///
/// The starting money matches the real game's White Stake ($4), and
/// `ante_cap` is the ante whose Boss Blind ends the run.
pub fn new_run(seed: u64, ante_cap: usize) -> Game {
    let ante_cap = ante_cap.max(1);
    let mut config = GameConfig::new();
    config.seed = Some(seed);
    config.seed_str = None;
    config.ante_start = 1;
    config.ante_end = ante_cap;
    config.round_start = 1;
    config.money_start = 4;
    let mut game = Game::new(config);
    game.start();
    game
}

/// Choose the next shop action, or `None` when the shop should be left.
///
/// Policy:
/// - Only Jokers are considered; packs, vouchers, consumables, and rerolls
///   are ignored until a macro policy exists.
/// - A free slot is required.
/// - The purchase must leave at least [`INTEREST_FLOOR`] dollars, unless the
///   Joker is free.
/// - The cheapest qualifying Joker wins, which preserves money for later
///   antes and avoids an arbitrary shelf-order bias.
pub fn shop_action(game: &Game) -> Option<MacroAction> {
    if !matches!(game.stage, Stage::Shop()) {
        return None;
    }
    if game.jokers.len() >= game.joker_slots() {
        return None;
    }

    let discount = game.vouchers.discount_pct();
    let mut best: Option<(usize, usize)> = None;
    for (index, offer) in game.shop.jokers.iter().enumerate() {
        let cost = offer.effective_cost(discount);
        if cost > game.money {
            continue;
        }
        // A zero-cost Joker never reduces the interest reserve.
        if cost != 0 && game.money - cost < INTEREST_FLOOR {
            continue;
        }
        match best {
            Some((best_cost, _)) if cost >= best_cost => {}
            _ => best = Some((cost, index)),
        }
    }
    best.map(|(_, index)| MacroAction::BuyJoker(index))
}

/// Play one run from ante 1 until it wins, loses, or hits a cap.
///
/// `apply_blind_step` must play or discard exactly once in the current blind
/// and update `game` to the resulting state. It may return an error after
/// recording its own diagnostics; the loop then stops.
pub fn play_run(
    game: &mut Game,
    config: &RunConfig,
    mut apply_blind_step: impl FnMut(&mut Game) -> Result<(), String>,
) -> Result<RunOutcome, RunError> {
    let started = Instant::now();
    let mut macro_counts = MacroCounts::default();
    let mut steps = 0usize;
    let mut shops = 0usize;
    let mut blind_steps = 0usize;

    let end = 'run: loop {
        if steps >= config.max_steps {
            break RunEnd::StepCap;
        }

        if matches!(game.stage, Stage::Blind(_)) {
            blind_steps += 1;
            if blind_steps > config.max_blind_steps {
                return Err(RunError::BlindStepCap {
                    blind: game.blind.unwrap_or(Blind::Small),
                    steps: blind_steps,
                });
            }
        } else {
            blind_steps = 0;
        }

        match game.stage {
            Stage::PreBlind() => {
                // The minimal policy never skips: take the next blind in
                // Small -> Big -> Boss order.
                let blind = game.blind.map(|blind| blind.next()).unwrap_or(Blind::Small);
                perform(game, MacroAction::SelectBlind(blind), &mut macro_counts)?;
                steps += 1;
            }
            Stage::Blind(_) => {
                apply_blind_step(game).map_err(RunError::BlindFailed)?;
                steps += 1;
            }
            Stage::PostBlind() => {
                perform(game, MacroAction::CashOut, &mut macro_counts)?;
                steps += 1;
            }
            Stage::Shop() => {
                shops += 1;
                loop {
                    if steps >= config.max_steps {
                        break 'run RunEnd::StepCap;
                    }
                    match shop_action(game) {
                        Some(action) => {
                            perform(game, action, &mut macro_counts)?;
                            steps += 1;
                        }
                        None => {
                            // Always leave, even if nothing was affordable.
                            perform(game, MacroAction::LeaveShop, &mut macro_counts)?;
                            steps += 1;
                            break;
                        }
                    }
                }
            }
            Stage::PackOpen() => {
                perform(game, MacroAction::SkipPack, &mut macro_counts)?;
                steps += 1;
            }
            Stage::End(End::Win) => break RunEnd::Win,
            Stage::End(End::Lose) => break RunEnd::Lose,
            other => return Err(RunError::UnsupportedStage(other)),
        }

        if game.ante_current.as_usize() > config.ante_cap {
            // Defensive: a cap mismatch must not let the loop walk into
            // endless antes. Beating the capped Boss normally ends in
            // `Stage::End(Win)` instead.
            break if matches!(game.stage, Stage::End(End::Win)) {
                RunEnd::Win
            } else {
                RunEnd::Lose
            };
        }
    };

    Ok(RunOutcome {
        end,
        final_ante: game.ante_current.as_usize(),
        money: game.money,
        shops,
        steps,
        macro_counts,
        elapsed: started.elapsed(),
    })
}

fn perform(
    game: &mut Game,
    action: MacroAction,
    macro_counts: &mut MacroCounts,
) -> Result<(), RunError> {
    let stage = game.stage;
    if let Err(error) = action.clone().execute_sim(game) {
        return Err(RunError::Macro {
            action,
            stage,
            error,
        });
    }
    macro_counts.record(&action);
    Ok(())
}

#[cfg(test)]
mod tests {
    use balatro_rs::{
        joker::{Jokers, TheJoker},
        shop::ShopOffer,
    };

    use super::*;

    fn shop_game(money: usize) -> Game {
        let mut game = Game::new(GameConfig::new());
        game.money = money;
        game.stage = Stage::Shop();
        game
    }

    fn joker_offer(cost: usize) -> ShopOffer<Jokers> {
        ShopOffer::with_cost(Jokers::TheJoker(TheJoker::default()), cost, false)
    }

    #[test]
    fn starts_a_run_at_ante_one_with_starting_money() {
        let game = new_run(0x1234, 8);
        assert_eq!(game.ante_current.as_usize(), 1);
        assert_eq!(game.ante_end.as_usize(), 8);
        assert_eq!(game.money, 4);
        assert!(matches!(game.stage, Stage::PreBlind()));
        assert!(game.current_boss.is_some());
    }

    #[test]
    fn buys_a_joker_and_leaves_the_shop() {
        let mut game = shop_game(20);
        game.shop.jokers.push(joker_offer(4));

        let action = shop_action(&game).expect("affordable joker");
        assert_eq!(action, MacroAction::BuyJoker(0));
        action.execute_sim(&mut game).expect("buy joker");

        assert_eq!(game.money, 16);
        assert_eq!(game.jokers.len(), 1);
        // Nothing left worth buying: the policy leaves.
        assert_eq!(shop_action(&game), None);
        MacroAction::LeaveShop
            .execute_sim(&mut game)
            .expect("leave shop");
        assert!(matches!(game.stage, Stage::PreBlind()));
    }

    #[test]
    fn respects_the_interest_floor_and_free_slots() {
        // $4 purchase from $7 would leave $3, below the $5 boundary.
        let mut game = shop_game(7);
        game.shop.jokers.push(joker_offer(4));
        assert_eq!(shop_action(&game), None);

        // A free joker is always acceptable.
        game.shop.jokers.push(ShopOffer::with_cost(
            Jokers::TheJoker(TheJoker::default()),
            0,
            true,
        ));
        assert_eq!(shop_action(&game), Some(MacroAction::BuyJoker(1)));

        // With no free slot, even a free joker is ignored.
        let mut full = shop_game(20);
        full.jokers = (0..full.joker_slots())
            .map(|_| Jokers::TheJoker(TheJoker::default()))
            .collect();
        full.shop.jokers.push(joker_offer(0));
        assert_eq!(shop_action(&full), None);
    }

    #[test]
    fn picks_the_cheapest_qualifying_joker() {
        let mut game = shop_game(20);
        game.shop.jokers.push(joker_offer(8));
        game.shop.jokers.push(joker_offer(3));
        game.shop.jokers.push(joker_offer(5));
        assert_eq!(shop_action(&game), Some(MacroAction::BuyJoker(1)));
    }
}
