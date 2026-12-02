use super::*;

#[test]
fn score_delta_matches_at_normal_scale() {
    assert!(score_delta_matches(120.0, 175.0, 175.0));
    assert!(!score_delta_matches(120.0, 175.0, 174.0));
    assert!(!score_delta_matches(0.0, 175.0, 0.0));
}

#[test]
fn score_delta_matches_when_the_total_swallows_the_hand() {
    // 4e87 + 175 == 4e87 in f64, so the game reports a zero delta. The
    // prediction is still correct; only the total is observable.
    let before = 4.024_486_665_169_19e87;
    assert_eq!(before + 175.0, before);
    assert!(score_delta_matches(before, 175.0, 0.0));
    assert!(score_delta_in_range(before, 0.0, 175.0, 175.0));
}

#[test]
fn score_delta_in_range_keeps_exact_bounds_near_zero() {
    assert!(score_delta_in_range(120.0, 300.0, 250.0, 350.0));
    assert!(!score_delta_in_range(120.0, 200.0, 250.0, 350.0));
    assert!(!score_delta_in_range(0.0, 200.0, 250.0, 350.0));
}
