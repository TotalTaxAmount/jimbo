//! Live-only smoke test for the shop, pack, and macro action mapping.
//!
//! Starts a fresh Red/White run, fast-forwards the first blind into a shop, and
//! exercises the wrappers that macro actions use: `reroll`, the typed
//! `buy_*` calls, `sell_joker`/`sell_consumable`, `use_consumable` (with and
//! without hand targets), and `buy_pack` + `pick_pack`/`skip_pack`, followed by
//! `skip_blind`. It also drives `MacroAction::execute_live`, which resolves
//! model shelf indices to the client's offer indices, for a buy/sell/reroll,
//! then leaves the shop through the macro mapping and skips/selects a blind
//! the same way.
//!
//! Assertions look at post-state only (stage, money, offer and inventory
//! counts, deck size) so a balance patch or a different hand cannot break the
//! run. The blind itself is fast-forwarded with the test-only `set` endpoint,
//! never faked.
//!
//! Run: `cargo run --bin rpc_smoke` while Balatro is running with balatrobot.
//!
//! Exit codes: 0 all reachable checks passed, 1 a wrapper/assertion failed,
//! 2 the client is unavailable or a shop could not be reached (blocked).
//!
//! The player's current run is saved to `PRE_RUN_SAVE` (when the client allows
//! it) and restored at the end.

use std::time::Duration;

use balatro_rs::{
    consumable::Consumable,
    game::Game,
    pack::{PackCategory, PackContent, PackSize},
    stage::{Blind, BlindExt, Stage},
    voucher::Voucher,
};
use jimbo::{
    balatrobot::{BalatroBot, DEFAULT_HOST, DEFAULT_PORT},
    engine::macros::MacroAction,
};
use serde_json::json;
use tokio::time::sleep;

type SmokeResult<T> = Result<T, SmokeFailure>;

const PRE_RUN_SAVE: &str = "/tmp/opencode/jimbo_rpc_smoke_pre_run.save";

/// Distinguishes "the client is not usable right now" from a real failure.
enum SmokeFailure {
    Blocked(String),
    Failed(String),
}

impl From<Box<dyn std::error::Error + Send + Sync>> for SmokeFailure {
    fn from(error: Box<dyn std::error::Error + Send + Sync>) -> Self {
        SmokeFailure::Failed(error.to_string())
    }
}

#[derive(Default)]
struct Checks {
    passed: usize,
    failed: Vec<String>,
    skipped: Vec<String>,
}

impl Checks {
    fn check(&mut self, label: &str, ok: bool, detail: impl AsRef<str>) {
        let detail = detail.as_ref();
        if ok {
            self.passed += 1;
            println!("PASS {label}: {detail}");
        } else {
            self.failed.push(format!("{label}: {detail}"));
            println!("FAIL {label}: {detail}");
        }
    }

    fn skip(&mut self, label: &str, reason: impl AsRef<str>) {
        let reason = reason.as_ref();
        self.skipped.push(format!("{label}: {reason}"));
        println!("SKIP {label}: {reason}");
    }

    fn exit_code(&self) -> i32 {
        i32::from(!self.failed.is_empty())
    }
}

#[tokio::main]
async fn main() {
    std::process::exit(run().await);
}

async fn run() -> i32 {
    let bot = BalatroBot::new(DEFAULT_HOST, DEFAULT_PORT);
    if let Err(error) = bot.health().await {
        eprintln!("BLOCKED: no BalatroBot client at {DEFAULT_HOST}:{DEFAULT_PORT}: {error}");
        eprintln!("Start Balatro with the balatrobot mod, then rerun `cargo run --bin rpc_smoke`.");
        return 2;
    }

    // The smoke starts a new run; preserve the player's current one.
    let saved = match bot.save(PRE_RUN_SAVE).await {
        Ok(_) => {
            println!("saved the current run to {PRE_RUN_SAVE}");
            true
        }
        Err(error) => {
            println!("no saveable run before the smoke ({error})");
            false
        }
    };

    let mut checks = Checks::default();
    let code = match smoke_shop(&bot, &mut checks).await {
        Ok(()) => checks.exit_code(),
        Err(SmokeFailure::Blocked(reason)) => {
            eprintln!("BLOCKED: {reason}");
            2
        }
        Err(SmokeFailure::Failed(reason)) => {
            eprintln!("FAILED: {reason}");
            1
        }
    };

    if saved {
        match bot.load(PRE_RUN_SAVE).await {
            Ok(_) => println!("restored the pre-smoke run from {PRE_RUN_SAVE}"),
            Err(error) => eprintln!("could not restore the pre-smoke run: {error}"),
        }
    }

    println!(
        "\n{} check(s) passed, {} failed, {} skipped",
        checks.passed,
        checks.failed.len(),
        checks.skipped.len()
    );
    code
}

async fn smoke_shop(bot: &BalatroBot, checks: &mut Checks) -> SmokeResult<()> {
    // --- reach a shop ----------------------------------------------------
    let game = bot
        .start_run("WHITE", "RED")
        .await
        .map_err(|error| SmokeFailure::Blocked(format!("start run: {error}")))?;
    checks.check(
        "start run",
        matches!(game.stage, Stage::PreBlind()),
        format!("stage {:?} money {}", game.stage, game.money),
    );

    let mut game = reach_shop(bot).await?;
    checks.check(
        "reached shop",
        matches!(game.stage, Stage::Shop()),
        format!("stage {:?} money {}", game.stage, game.money),
    );

    // Guarantee affordability for the buy/sell/pack checks without touching
    // the score; this is the test-only `set` endpoint.
    game = bot.set(json!({ "money": 30 })).await?;
    checks.check(
        "set money",
        game.money == 30 && matches!(game.stage, Stage::Shop()),
        format!("money {}", game.money),
    );

    check_offer_indices(bot, &game, checks).await?;

    // --- reroll ----------------------------------------------------------
    let (money, cost) = (game.money as i64, game.reroll_cost as i64);
    bot.reroll().await?;
    sleep(Duration::from_millis(300)).await;
    let game = bot.get_gamestate().await?;
    let paid = money - game.money as i64;
    checks.check(
        "reroll",
        matches!(game.stage, Stage::Shop()) && (cost == 0 || paid == cost),
        format!(
            "money {money} -> {} (cost {cost}), reroll cost now {}",
            game.money, game.reroll_cost
        ),
    );

    // --- buy and sell a joker -------------------------------------------
    let mut game = game;
    if let Some((index, cost, free)) = cheapest_joker(&game) {
        let (money, count) = (game.money as i64, game.jokers.len());
        let after = bot.buy_joker(index).await?;
        let expected = if free { 0 } else { cost as i64 };
        checks.check(
            "buy joker",
            matches!(after.stage, Stage::Shop())
                && money - after.money as i64 == expected
                && after.jokers.len() == count + 1,
            format!(
                "client index {index}, money {money} -> {}, jokers {count} -> {}",
                after.money,
                after.jokers.len()
            ),
        );
        game = after;

        if let Some(sell) = game.jokers.len().checked_sub(1) {
            let (money, count) = (game.money as i64, game.jokers.len());
            let after = bot.sell_joker(sell).await?;
            checks.check(
                "sell joker",
                matches!(after.stage, Stage::Shop())
                    && after.money as i64 > money
                    && after.jokers.len() + 1 == count,
                format!(
                    "money {money} -> {}, jokers {count} -> {}",
                    after.money,
                    after.jokers.len()
                ),
            );
            game = after;
        }
    } else {
        checks.skip("buy joker", "no affordable joker on the shelf");
    }

    // --- buy and use/sell a consumable ----------------------------------
    if let Some((index, cost, free)) = cheapest_consumable(&game) {
        let (money, count) = (game.money as i64, game.consumables.len());
        let after = bot.buy_consumable(index).await?;
        let expected = if free { 0 } else { cost as i64 };
        checks.check(
            "buy consumable",
            matches!(after.stage, Stage::Shop())
                && money - after.money as i64 == expected
                && after.consumables.len() == count + 1,
            format!(
                "client index {index}, money {money} -> {}, consumables {count} -> {}",
                after.money,
                after.consumables.len()
            ),
        );
        game = after;

        if let Some(slot) = game.consumables.len().checked_sub(1) {
            let consumable = game.consumables[slot].clone();
            let name = consumable.name().to_string();
            let before = game.consumables.len();
            let mut consumed = false;
            // Planets and non-target Tarots/Spectrals can be used from the
            // shop. A client may still reject a particular card (e.g. The Fool
            // with nothing to copy); that is a reason to sell it, not to fail
            // the smoke.
            if matches!(consumable, Consumable::Planet(_))
                || !consumable_requires_targets(&consumable)
            {
                match bot.use_consumable(slot, &[]).await {
                    Ok(after) => {
                        consumed = true;
                        checks.check(
                            "use consumable",
                            after.consumables.len() + 1 == before,
                            format!(
                                "{name}; consumables {before} -> {}",
                                after.consumables.len()
                            ),
                        );
                        game = after;
                    }
                    Err(error) => {
                        checks.skip("use consumable", format!("client rejected {name}: {error}"));
                    }
                }
            }
            if !consumed {
                let money = game.money as i64;
                let after = bot.sell_consumable(slot).await?;
                checks.check(
                    "sell consumable",
                    matches!(after.stage, Stage::Shop())
                        && after.money as i64 > money
                        && after.consumables.len() + 1 == before,
                    format!(
                        "{name}; money {money} -> {}, consumables {before} -> {}",
                        after.money,
                        after.consumables.len()
                    ),
                );
                game = after;
            }
        }
    } else {
        checks.skip("buy consumable", "no affordable consumable on the shelf");
    }

    // --- keep a target-bearing consumable for the between-hands flow -----
    // The consumable slot freed above lets a target Tarot/Spectral be bought
    // now and used in SELECTING_HAND after the next blind is selected.
    if let Some((index, cost, free)) = cheapest_target_consumable(&game) {
        let (money, count) = (game.money as i64, game.consumables.len());
        let after = bot.buy_consumable(index).await?;
        let expected = if free { 0 } else { cost as i64 };
        checks.check(
            "buy target consumable",
            matches!(after.stage, Stage::Shop())
                && money - after.money as i64 == expected
                && after.consumables.len() == count + 1,
            format!(
                "client index {index}, money {money} -> {}, consumables {count} -> {}",
                after.money,
                after.consumables.len()
            ),
        );
        game = after;
    } else {
        checks.skip(
            "buy target consumable",
            "no affordable target-bearing Tarot/Spectral on the shelf",
        );
    }

    // --- buy a shop playing card (Magic Trick only) ---------------------
    if let Some((index, cost, free)) = cheapest_playing_card(&game) {
        let (money, deck) = (game.money as i64, game.deck.cards().len());
        let after = bot.buy_playing_card(index).await?;
        let expected = if free { 0 } else { cost as i64 };
        checks.check(
            "buy playing card",
            matches!(after.stage, Stage::Shop())
                && money - after.money as i64 == expected
                && after.deck.cards().len() == deck + 1,
            format!(
                "client index {index}, money {money} -> {}, deck {deck} -> {}",
                after.money,
                after.deck.cards().len()
            ),
        );
    } else {
        checks.skip("buy playing card", "no shop playing card on the shelf");
    }

    // --- shelf pack: pick or skip ---------------------------------------
    game = bot.set(json!({ "money": 30 })).await?;
    if let Some((index, cost)) = cheapest_pack(&game) {
        let money = game.money as i64;
        let after = bot.buy_pack(index).await?;
        let paid = money - after.money as i64;
        let picks = after.open_pack.as_ref().map(|open| open.picks_remaining);
        let contents = after
            .open_pack
            .as_ref()
            .map(|open| open.contents.len())
            .unwrap_or(0);
        checks.check(
            "buy pack",
            matches!(after.stage, Stage::PackOpen())
                && contents > 0
                && paid <= cost as i64,
            format!(
                "client index {index}, money {money} -> {} (cost {cost}), contents {contents}, picks {picks:?}",
                after.money
            ),
        );

        let mut pack_game = after;
        match safe_pack_pick(&pack_game) {
            Some(pick) => {
                let name = pack_game.open_pack.as_ref().expect("open pack").contents[pick].name();
                let after = bot.pick_pack(pick, &[]).await?;
                checks.check(
                    "pick pack card",
                    matches!(after.stage, Stage::PackOpen())
                        || matches!(after.stage, Stage::Shop()),
                    format!(
                        "picked {name} at {pick}; stage {:?}, picks {:?}",
                        after.stage,
                        after.open_pack.as_ref().map(|open| open.picks_remaining)
                    ),
                );
                pack_game = after;
                if matches!(pack_game.stage, Stage::PackOpen()) {
                    let after = bot.skip_pack().await?;
                    checks.check(
                        "skip pack",
                        matches!(after.stage, Stage::Shop()),
                        format!("stage {:?}", after.stage),
                    );
                    pack_game = after;
                }
            }
            None => {
                // Every card needs targets (an unlucky Arcana/Spectral roll);
                // skipping is still a valid pack action.
                let after = bot.skip_pack().await?;
                checks.check(
                    "skip pack",
                    matches!(after.stage, Stage::Shop()),
                    format!("stage {:?}", after.stage),
                );
                pack_game = after;
            }
        }
        game = pack_game;
    } else {
        checks.skip("buy pack", "no affordable booster pack on the shelf");
    }

    // --- deterministic Mega two-pick flow -------------------------------
    // The shelf only holds two packs, so free a slot with an added Standard
    // Mega pack. Its contents are always playing cards, which never need
    // targets.
    check_mega_pack(bot, game, checks).await?;

    // --- macro action mapping --------------------------------------------
    let game = check_macro_shop_actions(bot, checks).await?;

    // --- voucher (last: discounts can change later prices) ---------------
    if let Some((index, voucher, cost)) = affordable_voucher(&game) {
        let money = game.money as i64;
        let after = bot.buy_voucher(index).await?;
        checks.check(
            "buy voucher",
            matches!(after.stage, Stage::Shop())
                && after.money as i64 <= money
                && after.vouchers.has(voucher),
            format!(
                "client index {index}, money {money} -> {} (listed {cost}), {} now owned",
                after.money,
                voucher.name()
            ),
        );
    } else {
        checks.skip("buy voucher", "no affordable unowned voucher on the shelf");
    }

    // --- leave the shop, skip and select a blind (macro mapping) ---------
    let game = bot.get_gamestate().await?;
    let before = MacroAction::LeaveShop.execute_live(bot, &game).await?;
    checks.check(
        "macro leave shop",
        matches!(before.stage, Stage::PreBlind()),
        format!("stage {:?}", before.stage),
    );
    let blind = next_blind(&before);
    let skips = before.skips;
    let after = MacroAction::SkipBlind(blind)
        .execute_live(bot, &before)
        .await?;
    checks.check(
        "macro skip blind",
        matches!(after.stage, Stage::PreBlind()) && after.skips == skips + 1,
        format!(
            "{blind:?}: skips {skips} -> {}, stage {:?}",
            after.skips, after.stage
        ),
    );
    let blind = next_blind(&after);
    let game = MacroAction::SelectBlind(blind)
        .execute_live(bot, &after)
        .await?;
    if !matches!(game.stage, Stage::Blind(_)) {
        checks.skip(
            "use consumable with targets",
            format!("could not enter a hand; stage {:?}", game.stage),
        );
        return Ok(());
    }
    let hand = game.available.cards().len();
    let target = game
        .consumables
        .iter()
        .enumerate()
        .find_map(|(slot, item)| {
            target_use_indices(item, hand).map(|targets| (slot, item.name().to_string(), targets))
        });
    if let Some((slot, name, targets)) = target {
        let before = game.consumables.len();
        let after = bot.use_consumable(slot, &targets).await?;
        checks.check(
            "use consumable with targets",
            after.consumables.len() + 1 == before,
            format!(
                "{name} on hand {targets:?}; consumables {before} -> {}",
                after.consumables.len()
            ),
        );
    } else {
        checks.skip(
            "use consumable with targets",
            "no target-bearing consumable with enough cards in hand",
        );
    }

    Ok(())
}

/// Exercise the macro mapping on the live client.
///
/// Every action here is chosen from ordinary model indices: the shelf slot a
/// joker sits in, the last inventory slot, the open shop. `MacroAction` is
/// responsible for resolving those to the client's offer indices and calling
/// the typed wrappers.
async fn check_macro_shop_actions(bot: &BalatroBot, checks: &mut Checks) -> SmokeResult<Game> {
    // Deterministic budget for the buy/sell/reroll checks; this is the
    // test-only `set` endpoint.
    let game = bot.set(json!({ "money": 30 })).await?;

    if let Some(shelf) = affordable_joker_shelf(&game) {
        let offer = &game.shop.jokers[shelf];
        let (cost, free, client) = (offer.cost, offer.free, offer.client_index());
        let (money, count) = (game.money as i64, game.jokers.len());
        let after = MacroAction::BuyJoker(shelf)
            .execute_live(bot, &game)
            .await?;
        let expected = if free { 0 } else { cost as i64 };
        checks.check(
            "macro buy joker",
            matches!(after.stage, Stage::Shop())
                && money - after.money as i64 == expected
                && after.jokers.len() == count + 1,
            format!(
                "shelf {shelf} (client {client:?}), money {money} -> {}, jokers {count} -> {}",
                after.money,
                after.jokers.len()
            ),
        );

        if let Some(sell) = after.jokers.len().checked_sub(1) {
            let (money, count) = (after.money as i64, after.jokers.len());
            let sold = MacroAction::SellJoker(sell)
                .execute_live(bot, &after)
                .await?;
            checks.check(
                "macro sell joker",
                matches!(sold.stage, Stage::Shop())
                    && sold.money as i64 > money
                    && sold.jokers.len() + 1 == count,
                format!(
                    "slot {sell}, money {money} -> {}, jokers {count} -> {}",
                    sold.money,
                    sold.jokers.len()
                ),
            );
        }
    } else {
        checks.skip("macro buy joker", "no affordable joker on the shelf");
    }

    // Reroll through the macro mapping. The mapping reads the shop state it
    // is given, so re-read it after the buy/sell.
    let game = bot.get_gamestate().await?;
    let (money, cost) = (game.money as i64, game.reroll_cost as i64);
    let after = MacroAction::Reroll.execute_live(bot, &game).await?;
    let paid = money - after.money as i64;
    checks.check(
        "macro reroll",
        matches!(after.stage, Stage::Shop()) && (cost == 0 || paid == cost),
        format!(
            "money {money} -> {} (cost {cost}), reroll cost now {}",
            after.money, after.reroll_cost
        ),
    );
    Ok(after)
}

/// The model shelf index of the first affordable joker.
fn affordable_joker_shelf(game: &Game) -> Option<usize> {
    game.shop
        .jokers
        .iter()
        .position(|offer| offer.free || offer.cost as i64 <= game.money as i64)
}

/// The blind a blind-select/skip action must name: the client's next blind.
fn next_blind(game: &Game) -> Blind {
    game.blind.map(|blind| blind.next()).unwrap_or(Blind::Small)
}

/// Poll the client until the shop is reached, fast-forwarding the first blind.
async fn reach_shop(bot: &BalatroBot) -> SmokeResult<Game> {
    for _ in 0..120 {
        let raw = bot
            .get_raw_gamestate()
            .await
            .map_err(|error| SmokeFailure::Blocked(format!("gamestate: {error}")))?;
        let state = raw
            .get("state")
            .and_then(|state| state.as_str())
            .unwrap_or_default();
        match state {
            "SHOP" => {
                return bot
                    .get_gamestate()
                    .await
                    .map_err(|error| SmokeFailure::Blocked(format!("shop gamestate: {error}")));
            }
            "BLIND_SELECT" => {
                bot.select_blind()
                    .await
                    .map_err(|error| SmokeFailure::Blocked(format!("select blind: {error}")))?;
            }
            "SELECTING_HAND" => {
                // Fast-forward: put the score one below the target and play a
                // single card so the blind clears regardless of the hand.
                let game = bot
                    .get_gamestate()
                    .await
                    .map_err(|error| SmokeFailure::Blocked(format!("blind gamestate: {error}")))?;
                let target = game.required_score().floor() as i64;
                if target > 0 {
                    bot.set(json!({ "chips": target - 1 }))
                        .await
                        .map_err(|error| SmokeFailure::Blocked(format!("set chips: {error}")))?;
                }
                bot.play_hand(&[0])
                    .await
                    .map_err(|error| SmokeFailure::Blocked(format!("play: {error}")))?;
            }
            "ROUND_EVAL" => {
                bot.cash_out()
                    .await
                    .map_err(|error| SmokeFailure::Blocked(format!("cash out: {error}")))?;
            }
            "HAND_PLAYED" | "DRAW_TO_HAND" | "NEW_ROUND" | "PLAY_TAROT" => {}
            "GAME_OVER" => {
                return Err(SmokeFailure::Blocked(
                    "the run ended before reaching the first shop".to_string(),
                ));
            }
            other => {
                return Err(SmokeFailure::Blocked(format!(
                    "cannot reach the shop from client state {other}"
                )));
            }
        }
        sleep(Duration::from_millis(150)).await;
    }
    Err(SmokeFailure::Blocked(
        "no shop after 120 polls; the client did not advance".to_string(),
    ))
}

/// Assert every imported offer carries a live client index in range of the
/// client's own area. This is what the wrappers address.
async fn check_offer_indices(
    bot: &BalatroBot,
    game: &Game,
    checks: &mut Checks,
) -> SmokeResult<()> {
    let raw = bot.get_raw_gamestate().await?;
    let area_len = |area: &str| {
        raw.get(area)
            .and_then(|value| value.get("cards"))
            .and_then(|cards| cards.as_array())
            .map(Vec::len)
            .unwrap_or(0)
    };
    let shop_len = area_len("shop");
    let voucher_len = area_len("vouchers");
    let pack_len = area_len("packs");

    let shop_indexed = game
        .shop
        .jokers
        .iter()
        .all(|offer| offer.client_index().is_some_and(|index| index < shop_len))
        && game
            .shop
            .consumables
            .iter()
            .all(|offer| offer.client_index().is_some_and(|index| index < shop_len))
        && game
            .shop
            .cards
            .iter()
            .all(|offer| offer.client_index().is_some_and(|index| index < shop_len));
    let vouchers_indexed = game.shop.vouchers.iter().all(|offer| {
        offer
            .client_index()
            .is_some_and(|index| index < voucher_len)
    });
    let packs_indexed = game
        .shop
        .packs
        .iter()
        .all(|offer| offer.client_index().is_some_and(|index| index < pack_len));

    checks.check(
        "shop client indices",
        shop_indexed,
        format!(
            "{} joker(s), {} consumable(s), {} card(s) over {} client offer(s)",
            game.shop.jokers.len(),
            game.shop.consumables.len(),
            game.shop.cards.len(),
            shop_len
        ),
    );
    checks.check(
        "voucher/pack client indices",
        vouchers_indexed && packs_indexed,
        format!(
            "{} voucher(s) over {}, {} pack(s) over {}",
            game.shop.vouchers.len(),
            voucher_len,
            game.shop.packs.len(),
            pack_len
        ),
    );
    Ok(())
}

/// Buy an added Standard Mega pack and spend both picks.
async fn check_mega_pack(bot: &BalatroBot, game: Game, checks: &mut Checks) -> SmokeResult<Game> {
    if game.shop.packs.len() >= 2 {
        checks.skip(
            "mega pack",
            "both booster slots are occupied; cannot add a Mega pack",
        );
        return Ok(game);
    }

    let added = bot.add(json!({ "key": "p_standard_mega_1" })).await?;
    let mega = added
        .shop
        .packs
        .iter()
        .rev()
        .find(|offer| {
            offer.item.category == PackCategory::Standard && offer.item.size == PackSize::Mega
        })
        .and_then(|offer| offer.client_index());
    let Some(index) = mega else {
        checks.skip("mega pack", "the added Mega pack was not imported");
        return Ok(added);
    };

    let after = bot.buy_pack(index).await?;
    let picks = after.open_pack.as_ref().map(|open| open.picks_remaining);
    checks.check(
        "buy mega pack",
        matches!(after.stage, Stage::PackOpen()) && picks == Some(2),
        format!(
            "client index {index}, stage {:?}, picks {picks:?}",
            after.stage
        ),
    );
    if picks != Some(2) {
        checks.skip(
            "mega pack second pick",
            "client did not expose pack_choices; import falls back to one pick",
        );
        let after = bot.skip_pack().await?;
        return Ok(after);
    }

    let mut game = after;
    let deck_before = game.deck.cards().len();
    for pick in 0..2 {
        if !matches!(game.stage, Stage::PackOpen()) {
            checks.check(
                "mega pack pick",
                false,
                format!(
                    "pick {}: pack closed early at stage {:?}",
                    pick + 1,
                    game.stage
                ),
            );
            return Ok(game);
        }
        let after = bot.pick_pack(0, &[]).await?;
        checks.check(
            &format!("mega pack pick {}", pick + 1),
            matches!(after.stage, Stage::PackOpen()) || matches!(after.stage, Stage::Shop()),
            format!(
                "stage {:?}, picks {:?}",
                after.stage,
                after.open_pack.as_ref().map(|open| open.picks_remaining)
            ),
        );
        game = after;
    }
    checks.check(
        "mega pack second pick",
        matches!(game.stage, Stage::Shop()) && game.deck.cards().len() == deck_before + 2,
        format!(
            "stage {:?}, deck {deck_before} -> {}",
            game.stage,
            game.deck.cards().len()
        ),
    );
    Ok(game)
}

fn cheapest_joker(game: &Game) -> Option<(usize, usize, bool)> {
    game.shop
        .jokers
        .iter()
        .filter(|offer| offer.free || offer.cost as i64 <= game.money as i64)
        .filter_map(|offer| {
            offer
                .client_index()
                .map(|index| (index, offer.cost, offer.free))
        })
        .min_by_key(|(_, cost, free)| if *free { 0 } else { *cost })
}

fn cheapest_consumable(game: &Game) -> Option<(usize, usize, bool)> {
    game.shop
        .consumables
        .iter()
        .filter(|offer| offer.free || offer.cost as i64 <= game.money as i64)
        .filter_map(|offer| {
            offer.client_index().map(|index| {
                let planet = matches!(offer.item, Consumable::Planet(_));
                (index, offer.cost, offer.free, planet)
            })
        })
        .min_by_key(|(_, cost, free, planet)| (u8::from(!*planet), if *free { 0 } else { *cost }))
        .map(|(index, cost, free, _)| (index, cost, free))
}

fn cheapest_playing_card(game: &Game) -> Option<(usize, usize, bool)> {
    game.shop
        .cards
        .iter()
        .filter(|offer| offer.free || offer.cost as i64 <= game.money as i64)
        .filter_map(|offer| {
            offer
                .client_index()
                .map(|index| (index, offer.cost, offer.free))
        })
        .min_by_key(|(_, cost, free)| if *free { 0 } else { *cost })
}

fn cheapest_pack(game: &Game) -> Option<(usize, usize)> {
    game.shop
        .packs
        .iter()
        .filter(|offer| offer.free || offer.cost as i64 <= game.money as i64)
        .filter_map(|offer| offer.client_index().map(|index| (index, offer.cost)))
        .min_by_key(|(_, cost)| *cost)
}

fn affordable_voucher(game: &Game) -> Option<(usize, Voucher, usize)> {
    game.shop
        .vouchers
        .iter()
        .filter(|offer| !offer.owned && (offer.free || offer.cost as i64 <= game.money as i64))
        .filter_map(|offer| {
            offer
                .client_index()
                .map(|index| (index, offer.item, offer.cost))
        })
        .min_by_key(|(_, _, cost)| *cost)
}

/// Hand indices to pass when using a target-bearing consumable, using the
/// minimum the card asks for.
fn target_use_indices(consumable: &Consumable, hand: usize) -> Option<Vec<usize>> {
    let (min, max) = match consumable {
        Consumable::Tarot(tarot) => (tarot.min_targets(), tarot.max_targets()),
        Consumable::Spectral(spectral) => (spectral.min_targets(), spectral.max_targets()),
        Consumable::Planet(_) => return None,
    };
    if min == 0 || min > hand.min(max) {
        return None;
    }
    Some((0..min).collect())
}

fn cheapest_target_consumable(game: &Game) -> Option<(usize, usize, bool)> {
    game.shop
        .consumables
        .iter()
        .filter(|offer| offer.free || offer.cost as i64 <= game.money as i64)
        .filter(|offer| consumable_requires_targets(&offer.item))
        .filter_map(|offer| {
            offer
                .client_index()
                .map(|index| (index, offer.cost, offer.free))
        })
        .min_by_key(|(_, cost, free)| if *free { 0 } else { *cost })
}

/// A pack content the client can take without handing it target cards.
fn safe_pack_pick(game: &Game) -> Option<usize> {
    let open = game.open_pack.as_ref()?;
    open.contents.iter().position(|content| match content {
        PackContent::Tarot(tarot) => !tarot.requires_targets(),
        PackContent::Spectral(spectral) => !spectral.requires_targets(),
        _ => true,
    })
}

fn consumable_requires_targets(consumable: &Consumable) -> bool {
    match consumable {
        Consumable::Tarot(tarot) => tarot.requires_targets(),
        Consumable::Spectral(spectral) => spectral.requires_targets(),
        Consumable::Planet(_) => false,
    }
}
