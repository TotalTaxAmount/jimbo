use balatro_rs::{
    joker::{Jokers, TheJoker},
    shop::ShopOffer,
};

use super::super::*;
use super::*;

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
fn picks_a_qualifying_joker() {
    let mut game = shop_game(20);
    game.shop.jokers.push(joker_offer(8));
    game.shop.jokers.push(joker_offer(3));
    game.shop.jokers.push(joker_offer(5));
    // The policy scores the Joker, not the listed price; equal Jokers tie
    // on the last shelf slot.
    assert_eq!(shop_action(&game), Some(MacroAction::BuyJoker(2)));
}
