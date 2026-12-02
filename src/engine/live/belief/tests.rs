use super::*;

#[test]
fn restore_order_maps_current_positions_to_the_original_sequence() {
    let order = restore_order(&[10, 20, 30], &[30, 10, 20]).unwrap();
    assert_eq!(order, vec![1, 2, 0]);
    let restored: Vec<usize> = order.iter().map(|&i| [30, 10, 20][i]).collect();
    assert_eq!(restored, vec![10, 20, 30]);
    assert_eq!(restore_order(&[1, 2], &[1]), None);
}
