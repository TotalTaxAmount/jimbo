use super::super::*;

#[test]
fn won_game_is_game_relative_not_cap_relative() {
    // A real ante-8 win or loss is decided by the terminal event.
    assert_eq!(won_game(8, 8, RunEnd::Win), Some(true));
    assert_eq!(won_game(8, 8, RunEnd::Lose), Some(false));
    // Reaching beyond ante 8 already implies the ante-8 win.
    assert_eq!(won_game(9, 10, RunEnd::Lose), Some(true));
    assert_eq!(won_game(10, 10, RunEnd::Win), Some(true));
    assert_eq!(won_game(8, 10, RunEnd::Lose), Some(false));
    // A cap below the real win ante cannot establish a game win.
    assert_eq!(won_game(1, 1, RunEnd::Win), None);
    assert_eq!(won_game(7, 7, RunEnd::Lose), None);
    // A harness step cap is not a game outcome.
    assert_eq!(won_game(9, 10, RunEnd::StepCap), None);
}
#[test]
fn macro_counts_cover_every_action_kind() {
    let actions = [
        MacroAction::SelectBlind(Blind::Small),
        MacroAction::SkipBlind(Blind::Small),
        MacroAction::BuyJoker(0),
        MacroAction::BuyConsumable(0),
        MacroAction::BuyAndUseConsumable(0),
        MacroAction::BuyVoucher(0),
        MacroAction::BuyPlayingCard(0),
        MacroAction::BuyPack(0),
        MacroAction::SellJoker(0),
        MacroAction::SellConsumable(0),
        MacroAction::UseConsumable {
            index: 0,
            targets: Vec::new(),
        },
        MacroAction::Reroll,
        MacroAction::LeaveShop,
        MacroAction::PickPackCard {
            index: 0,
            targets: Vec::new(),
        },
        MacroAction::SkipPack,
        MacroAction::CashOut,
        MacroAction::ContinueBlind,
    ];
    let mut counts = MacroCounts::default();
    for action in &actions {
        counts.record(action);
    }
    assert_eq!(counts.total(), actions.len());
    assert_eq!(counts.entries().len(), actions.len());
    assert!(counts.entries().iter().all(|(_, count)| *count == 1));

    let mut merged = MacroCounts::default();
    merged.merge(counts);
    assert_eq!(merged, counts);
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
