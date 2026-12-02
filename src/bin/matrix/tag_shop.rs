//! Live-only tag/shop invariant route.

use std::error::Error;
use std::time::Duration;

use balatro_rs::{
    game::Game,
    pack::{PackCategory, PackSize},
    stage::{Blind, Stage},
    tag::{Tag, TagInstance},
};
use balatro_types::Rarity;
use jimbo::{balatrobot::BalatroBot, engine::macros::MacroAction};

use jimbo::engine::live::ExecuteLive;
use serde_json::{Value as JsonValue, json};
use tokio::time::sleep;

use super::MatrixResult;
use super::spec::{Row, Scenario};

/// Live-only tag/shop invariant route. Item identity is never asserted; only
/// the properties each banked tag promises (free rarity, extra voucher, free
/// packs, free initial stock, free rerolls, boss reroll) are checked.
pub(crate) async fn run_tag_shop(bot: &BalatroBot, scenario: &Scenario) -> MatrixResult<Row> {
    // Seeds chosen so Small/Big bank the shop-affecting tag families. The
    // seed fixes the ante-1 tags, making the row deterministic. JIMBO6/JIMBO17
    // exercise the free-pack tags; those packs open immediately and the run is
    // abandoned after the pack assertion because balatrobot's `pack` endpoint
    // only returns to SHOP, not BLIND_SELECT.
    const SEEDS: [&str; 7] = [
        "JIMBO5", "JIMBO3", "JIMBO8", "JIMBO16", "JIMBO1", "JIMBO31", "JIMBO6",
    ];

    let mut issues: Vec<String> = Vec::new();
    let mut cases: Vec<String> = Vec::new();

    for seed in SEEDS {
        let mut live = start_seeded_run(bot, seed).await?;
        if !matches!(live.stage, Stage::PreBlind()) {
            issues.push(format!("{seed}: fresh run did not reach BLIND_SELECT"));
            continue;
        }
        let small_tag = live.small_blind_tag;
        let big_tag = live.big_blind_tag;
        let blind_tags = format!("small={small_tag:?}, big={big_tag:?}");
        let mut observed_tags: Vec<TagInstance> = Vec::new();
        let mut opened_packs: Vec<(PackCategory, PackSize)> = Vec::new();

        live = MacroAction::SkipBlind(Blind::Small)
            .execute_live(bot, &live)
            .await
            .map_err(|error| format!("{seed}: skip Small: {error}"))?;
        add_new_tags(&mut observed_tags, &live.tags);
        if has_pack_tag(&observed_tags) {
            match poll_tag_pack(bot).await? {
                Some(kind) => {
                    opened_packs.push(kind);
                    record_pack_case(
                        seed,
                        &observed_tags,
                        &opened_packs,
                        &blind_tags,
                        &mut cases,
                        &mut issues,
                    );
                }
                None => issues.push(format!(
                    "{seed}: pack tag banked but no booster opened (Small)"
                )),
            }
            // The booster is open at BLIND_SELECT; balatrobot's `pack`
            // endpoint only returns to SHOP, so abandon this run.
            continue;
        }
        sleep(Duration::from_millis(350)).await;
        live = MacroAction::SkipBlind(Blind::Big)
            .execute_live(bot, &live)
            .await
            .map_err(|error| format!("{seed}: skip Big: {error}"))?;
        add_new_tags(&mut observed_tags, &live.tags);
        if has_pack_tag(&observed_tags) {
            match poll_tag_pack(bot).await? {
                Some(kind) => {
                    opened_packs.push(kind);
                    record_pack_case(
                        seed,
                        &observed_tags,
                        &opened_packs,
                        &blind_tags,
                        &mut cases,
                        &mut issues,
                    );
                }
                None => issues.push(format!(
                    "{seed}: pack tag banked but no booster opened (Big)"
                )),
            }
            // See the Small-tag case above: abandon the run at the open pack.
            continue;
        }
        sleep(Duration::from_millis(350)).await;
        live = MacroAction::SelectBlind(Blind::Boss)
            .execute_live(bot, &live)
            .await
            .map_err(|error| format!("{seed}: select Boss: {error}"))?;
        if !matches!(live.stage, Stage::Blind(Blind::Boss)) {
            issues.push(format!(
                "{seed}: expected the Boss blind, got {:?}",
                live.stage
            ));
            continue;
        }

        // Clear the Boss again with the matrix's synthetic fast-forward. At
        // ante 1 this advances the ante instead of ending the run. Play up to
        // five cards so bosses with a minimum hand size (The Psychic) clear.
        let target = live.required_score();
        live = bot
            .set(json!({
                "money": 0,
                "chips": (target - 1.0).max(0.0),
                "hands": 4,
                "discards": 4,
            }))
            .await?;
        if live.available.cards().is_empty() {
            issues.push(format!("{seed}: no cards dealt for the Boss"));
            continue;
        }
        let play_count = live.available.cards().len().min(5);
        let indices: Vec<usize> = (0..play_count).collect();
        live = bot.play_hand(&indices).await?;
        if !matches!(live.stage, Stage::PostBlind()) {
            issues.push(format!(
                "{seed}: Boss did not clear (stage {:?})",
                live.stage
            ));
            continue;
        }

        add_new_tags(&mut observed_tags, &live.tags);
        let before_cashout = live.clone();
        live = bot.cash_out().await?;
        if !matches!(live.stage, Stage::Shop()) {
            issues.push(format!("{seed}: cash-out did not reach SHOP"));
            continue;
        }

        let case_issues = tag_shop_issues(&observed_tags, &opened_packs, &before_cashout, &live);
        let tag_names = observed_tags
            .iter()
            .map(|tag| format!("{:?}", tag.tag))
            .collect::<Vec<_>>()
            .join("+");
        let opened = opened_packs
            .iter()
            .map(|(category, size)| format!("{category:?}/{size:?}"))
            .collect::<Vec<_>>()
            .join("+");
        if case_issues.is_empty() {
            cases.push(format!(
                "{seed}: [{tag_names}] ({blind_tags}; opened [{opened}]) -> ok"
            ));
        } else {
            cases.push(format!(
                "{seed}: [{tag_names}] ({blind_tags}) -> {}",
                case_issues.join("; ")
            ));
            issues.extend(
                case_issues
                    .into_iter()
                    .map(|issue| format!("{seed}: {issue}")),
            );
        }
    }

    let detail = format!("live-only: {}", cases.join(" | "));

    Ok(Row {
        name: scenario.name.clone(),
        status: if issues.is_empty() {
            "OK".to_string()
        } else {
            "FAIL".to_string()
        },
        prediction: None,
        actual_score: 0.0,
        actual_money: 0,
        detail,
        ..Row::default()
    })
}

/// Start a fresh seeded run, retrying once for the asynchronous menu
/// transition.
async fn start_seeded_run(bot: &BalatroBot, seed: &str) -> MatrixResult<Game> {
    bot.return_to_menu().await?;
    sleep(Duration::from_millis(1200)).await;
    let game = match bot.start_run_seeded("WHITE", "RED", Some(seed)).await {
        Ok(game) => game,
        Err(first) => {
            sleep(Duration::from_millis(1200)).await;
            bot.start_run_seeded("WHITE", "RED", Some(seed))
                .await
                .map_err(|second| -> Box<dyn Error + Send + Sync> {
                    format!("start {seed} failed after retry: {first}; {second}").into()
                })?
        }
    };
    // The blind-select panes are built a frame after `start` returns; an
    // immediate skip/select can race them.
    sleep(Duration::from_millis(1200)).await;
    Ok(game)
}

/// Add tags that appeared since the previous snapshot. Skip responses include
/// every banked tag, so a simple multiset difference avoids re-counting a tag
/// that was banked earlier and is still waiting for cash-out.
fn add_new_tags(observed: &mut Vec<TagInstance>, latest: &[TagInstance]) {
    let mut remaining = latest.to_vec();
    for old in observed.iter() {
        if let Some(position) = remaining.iter().position(|tag| tag == old) {
            remaining.remove(position);
        }
    }
    observed.extend(remaining);
}

/// The client opens free-pack tags immediately after a skip (the tag is
/// consumed and a booster is opened), then returns to BLIND_SELECT. Drain any
/// such booster so the next blind action does not land in
/// SMODS_BOOSTER_OPENED. Picked cards are skipped: this row asserts the tag
/// opened a pack of the promised category, never its contents.
/// Whether a banked tag opens a free booster immediately.
fn has_pack_tag(tags: &[TagInstance]) -> bool {
    tags.iter().any(|tag| {
        matches!(
            tag.tag,
            Tag::Standard | Tag::Charm | Tag::Meteor | Tag::Buffoon | Tag::Ethereal
        )
    })
}

/// Poll for a booster opened by a skipped pack tag. The client transitions to
/// SMODS_BOOSTER_OPENED a frame or two after `skip` returns to BLIND_SELECT.
/// This deliberately does not dismiss the pack: balatrobot's `pack` endpoint
/// waits for SHOP after closing, while a tag-opened pack returns to
/// BLIND_SELECT.
async fn poll_tag_pack(bot: &BalatroBot) -> MatrixResult<Option<(PackCategory, PackSize)>> {
    for _ in 0..15 {
        sleep(Duration::from_millis(200)).await;
        let raw = bot.get_raw_gamestate().await?;
        let state = raw
            .get("state")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default();
        if state != "SMODS_BOOSTER_OPENED" {
            continue;
        }
        let pack_cards = raw
            .get("pack")
            .and_then(|pack| pack.get("cards"))
            .and_then(serde_json::Value::as_array)
            .map(Vec::len)
            .unwrap_or(0);
        if pack_cards == 0 {
            continue;
        }
        return Ok(raw_pack_kind(&raw));
    }
    Ok(None)
}

fn record_pack_case(
    seed: &str,
    tags: &[TagInstance],
    opened: &[(PackCategory, PackSize)],
    blind_tags: &str,
    cases: &mut Vec<String>,
    issues: &mut Vec<String>,
) {
    let case_issues = pack_tag_issues(tags, opened);
    let tag_names = tags
        .iter()
        .map(|tag| format!("{:?}", tag.tag))
        .collect::<Vec<_>>()
        .join("+");
    let opened_text = opened
        .iter()
        .map(|(category, size)| format!("{category:?}/{size:?}"))
        .collect::<Vec<_>>()
        .join("+");
    if case_issues.is_empty() {
        cases.push(format!(
            "{seed}: [{tag_names}] ({blind_tags}; opened [{opened_text}]) -> ok"
        ));
    } else {
        cases.push(format!(
            "{seed}: [{tag_names}] ({blind_tags}; opened [{opened_text}]) -> {}",
            case_issues.join("; ")
        ));
        issues.extend(
            case_issues
                .into_iter()
                .map(|issue| format!("{seed}: {issue}")),
        );
    }
}

/// Assert the pack-tag families opened the promised booster category/size.
/// Item contents are never inspected.
fn pack_tag_issues(tags: &[TagInstance], opened: &[(PackCategory, PackSize)]) -> Vec<String> {
    let mut issues = Vec::new();
    let opened_pack = |category: PackCategory, size: PackSize| opened.contains(&(category, size));
    for tag in tags {
        match tag.tag {
            Tag::Standard if !opened_pack(PackCategory::Standard, PackSize::Mega) => {
                issues.push("Standard Tag: did not open a Mega Standard pack".to_string());
            }
            Tag::Charm if !opened_pack(PackCategory::Arcana, PackSize::Mega) => {
                issues.push("Charm Tag: did not open a Mega Arcana pack".to_string());
            }
            Tag::Meteor if !opened_pack(PackCategory::Celestial, PackSize::Mega) => {
                issues.push("Meteor Tag: did not open a Mega Celestial pack".to_string());
            }
            Tag::Buffoon if !opened_pack(PackCategory::Buffoon, PackSize::Mega) => {
                issues.push("Buffoon Tag: did not open a Mega Buffoon pack".to_string());
            }
            Tag::Ethereal if !opened_pack(PackCategory::Spectral, PackSize::Normal) => {
                issues.push("Ethereal Tag: did not open a Spectral pack".to_string());
            }
            _ => {}
        }
    }
    issues
}

/// `p_<category>_<size>_<variant>` -> category and size.
fn pack_kind(key: &str) -> Option<(PackCategory, PackSize)> {
    let rest = key.strip_prefix("p_")?;
    let mut parts = rest.split('_');
    let category = match parts.next()? {
        "arcana" => PackCategory::Arcana,
        "buffoon" => PackCategory::Buffoon,
        "celestial" => PackCategory::Celestial,
        "standard" => PackCategory::Standard,
        "spectral" => PackCategory::Spectral,
        _ => return None,
    };
    let size = match parts.next()? {
        "normal" => PackSize::Normal,
        "jumbo" => PackSize::Jumbo,
        "mega" => PackSize::Mega,
        _ => return None,
    };
    Some((category, size))
}

fn raw_pack_kind(raw: &JsonValue) -> Option<(PackCategory, PackSize)> {
    let key = raw.get("pack")?.get("booster")?.get("key")?.as_str()?;
    pack_kind(key)
}

/// Assert the shop properties promised by banked tags. Only invariants are
/// checked; item identity and exact stock counts are deliberately ignored.
fn tag_shop_issues(
    tags: &[TagInstance],
    opened_packs: &[(PackCategory, PackSize)],
    before_cashout: &Game,
    after: &Game,
) -> Vec<String> {
    let mut issues = Vec::new();

    let free_joker = |rarity: Rarity| {
        after
            .shop
            .jokers
            .iter()
            .any(|offer| offer.free && offer.item.rarity() == rarity)
    };
    let free_pack = |category: PackCategory, size: PackSize| {
        opened_packs.contains(&(category, size))
            || after.shop.packs.iter().any(|offer| {
                offer.free && offer.item.category == category && offer.item.size == size
            })
    };
    let free_jokers = || after.shop.jokers.iter().all(|offer| offer.free);
    let free_consumables = || after.shop.consumables.iter().all(|offer| offer.free);

    let voucher_tags = tags.iter().filter(|tag| tag.tag == Tag::Voucher).count();

    for tag in tags {
        match tag.tag {
            Tag::Uncommon if !free_joker(Rarity::Uncommon) => {
                issues.push("Uncommon Tag: no free Uncommon Joker".to_string());
            }
            Tag::Rare if !free_joker(Rarity::Rare) => {
                issues.push("Rare Tag: no free Rare Joker".to_string());
            }
            Tag::Voucher => {
                let expected = 1 + voucher_tags;
                if after.shop.vouchers.len() < expected {
                    issues.push(format!(
                        "Voucher Tag: {} voucher offer(s), expected at least {expected}",
                        after.shop.vouchers.len()
                    ));
                }
            }
            Tag::Standard if !free_pack(PackCategory::Standard, PackSize::Mega) => {
                issues.push("Standard Tag: no free Mega Standard pack".to_string());
            }
            Tag::Charm if !free_pack(PackCategory::Arcana, PackSize::Mega) => {
                issues.push("Charm Tag: no free Mega Arcana pack".to_string());
            }
            Tag::Meteor if !free_pack(PackCategory::Celestial, PackSize::Mega) => {
                issues.push("Meteor Tag: no free Mega Celestial pack".to_string());
            }
            Tag::Buffoon if !free_pack(PackCategory::Buffoon, PackSize::Mega) => {
                issues.push("Buffoon Tag: no free Mega Buffoon pack".to_string());
            }
            Tag::Ethereal if !free_pack(PackCategory::Spectral, PackSize::Normal) => {
                issues.push("Ethereal Tag: no free Spectral pack".to_string());
            }
            Tag::Coupon => {
                if !free_jokers() {
                    issues.push("Coupon Tag: a shop Joker is not free".to_string());
                }
                if !free_consumables() {
                    issues.push("Coupon Tag: a shop consumable is not free".to_string());
                }
            }
            Tag::Investment => {
                // Live: "After defeating the Boss Blind, gain $25". Cash-out
                // also adds the normal reward/interest, so assert the tag's
                // minimum contribution rather than an exact balance.
                if after.available_money() < before_cashout.available_money() + 25 {
                    issues.push(format!(
                        "Investment Tag: money {} -> {} did not include +$25",
                        before_cashout.available_money(),
                        after.available_money()
                    ));
                }
            }
            Tag::D6 if after.reroll_cost != 0 => {
                issues.push(format!(
                    "D6 Tag: reroll cost is {} instead of 0",
                    after.reroll_cost
                ));
            }
            Tag::Boss if after.current_boss == before_cashout.current_boss => {
                issues.push(format!("Boss Tag: boss stayed {:?}", after.current_boss));
            }
            _ => {}
        }
    }

    issues
}
