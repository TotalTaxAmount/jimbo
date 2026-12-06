use balatro_rs::{
    joker::{GrosMichel, Jokers, TheJoker},
    shop::ShopOffer,
};
use balatro_types::Ante;

use super::super::*;
use super::*;

#[test]
fn buys_a_joker_and_keeps_shopping() {
    // Leave enough cash above T6.0's coverage reserve to exercise the reroll
    // path; one Joker can otherwise justify the full interest target.
    let mut game = shop_game(70);
    game.shop.jokers.push(joker_offer(4));

    let action = shop_action(&game).expect("affordable joker");
    assert_eq!(action, MacroAction::BuyJoker(0));
    action.execute_sim(&mut game).expect("buy joker");

    assert_eq!(game.money, 66);
    assert_eq!(game.jokers.len(), 1);
    assert_eq!(shop_action(&game), Some(MacroAction::Reroll));
    MacroAction::LeaveShop
        .execute_sim(&mut game)
        .expect("leave shop");
    assert!(matches!(game.stage, Stage::PreBlind()));
}
#[test]
fn respects_the_interest_floor_and_free_slots() {
    // Ante 2 with strong scoring coverage uses the $25 interest reserve: a
    // $4 purchase from $7 would leave $3, far below the boundary.
    let mut game = shop_game(7);
    game.ante_current = Ante::Two;
    game.jokers = vec![
        Jokers::GrosMichel(GrosMichel::default()),
        Jokers::GrosMichel(GrosMichel::default()),
        Jokers::GrosMichel(GrosMichel::default()),
        Jokers::GrosMichel(GrosMichel::default()),
    ];
    game.shop.jokers.push(joker_offer(4));
    assert!(
        !matches!(shop_action(&game), Some(MacroAction::BuyJoker(_))),
        "the floor must block the purchase"
    );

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
    assert!(
        !matches!(shop_action(&full), Some(MacroAction::BuyJoker(_))),
        "a full lineup must not buy another Joker"
    );
}
#[test]
fn picks_a_qualifying_joker() {
    let mut game = shop_game(20);
    game.shop.jokers.push(joker_offer(8));
    game.shop.jokers.push(joker_offer(3));
    game.shop.jokers.push(joker_offer(5));
    // Equal Jokers tie on gain; Teacher 3 breaks the tie by effective cost.
    assert_eq!(shop_action(&game), Some(MacroAction::BuyJoker(1)));
}
