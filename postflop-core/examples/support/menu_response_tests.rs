use super::*;
use postflop_core::{
    game::ComboWeight,
    payoff::PayoffRules,
    river::{RiverSolve, SolveOptions},
    rules::{BettingRules, Size, StreetGrid},
    GameSpec,
};

#[path = "expanded_menu_response_tests.rs"]
mod expanded;

fn game(board: &[u8], pot: u64, hands: [&[([u8; 2], f64)]; 2]) -> GameSpec {
    GameSpec {
        schema_version: 1,
        units_per_bb: 1000,
        board: board.to_vec(),
        pot_before_street: pot,
        stacks: [20_000; 2],
        street_bets: [0; 2],
        to_act: 0,
        acted: [false; 2],
        last_full_raise: 1000,
        raises: 0,
        ranges: hands.map(|range| {
            range
                .iter()
                .map(|&([a, b], weight)| ComboWeight {
                    combo_key: Combo::new(a, b).key() as u16,
                    weight,
                })
                .collect()
        }),
        betting: BettingRules {
            min_bet: 1000,
            max_raises: Some(0),
            include_all_in: false,
            streets: std::array::from_fn(|_| StreetGrid {
                bets: [vec![], vec![]],
                raises: [vec![], vec![]],
            }),
        },
        payoff: PayoffRules::RakeFree,
    }
}

fn fixed_policy(
    game: &ValidatedGame,
    state: State,
    choose: &impl Fn(&State, u16) -> &'static str,
) -> Node {
    let actions: Vec<_> = state
        .actions(&game.spec.betting)
        .into_iter()
        .map(|a| a.id)
        .collect();
    let mut policy = Vec::new();
    let mut children = Vec::new();
    if let Some(seat) = state.to_act {
        for hand in &game.spec.ranges[seat as usize] {
            let choice = choose(&state, hand.combo_key);
            assert!(
                actions.iter().any(|a| a == choice),
                "illegal test choice {choice}"
            );
            policy.extend(actions.iter().map(|a| if a == choice { 1.0 } else { 0.0 }));
        }
        for action in &actions {
            children.push(fixed_policy(
                game,
                state.play(action, &game.spec.betting).unwrap(),
                choose,
            ));
        }
    } else if state.phase == Phase::Chance {
        for c in 0..52 {
            if state.board.contains(&c) {
                continue;
            }
            let child = state.deal(c, &game.spec.betting).unwrap();
            if game.has_compatible_deal(&child.board) {
                children.push(fixed_policy(game, child, choose));
            }
        }
    }
    Node {
        state,
        actions,
        children,
        policy,
    }
}

fn check_call(state: &State, _hand: u16) -> &'static str {
    if state.street_bets[0] == state.street_bets[1] {
        "check"
    } else {
        "call"
    }
}

fn close(a: f64, b: f64) {
    assert!(
        (a - b).abs() < 1e-10 * (1.0 + a.abs().max(b.abs())),
        "{a} vs {b}"
    );
}

#[test]
fn omission_has_a_known_zero_own_reach_bluff_and_extension_sensitivity() {
    // Seat 0's kings lose to the wheel on this board. In the check-only game
    // both gains are exactly zero. A single off-tree bluff wins the whole pot
    // against the fixed check/fold extension, but cannot profit against call.
    let base = game(
        &[0, 5, 10, 15, 24],
        10_000,
        [&[([46, 45], 1.0)], &[([48, 50], 1.0)]],
    );
    let mut wider = base.clone();
    wider.betting.streets[2].bets[0].push(Size::To { chips: 4000 });
    let base = base.validate().unwrap();
    let wider = wider.validate().unwrap();
    let candidate = fixed_policy(&base, base.root(), &check_call);
    let larger = fixed_policy(&wider, wider.root(), &check_call);
    let unchanged = evaluate_policy(&base, &candidate, &candidate, OffTree::CheckCall).unwrap();
    assert_eq!(unchanged.added_response_gain_bb, [0.0, 0.0]);
    let vulnerable = evaluate_policy(&wider, &larger, &candidate, OffTree::CheckFold).unwrap();
    assert_eq!(vulnerable.expanded.profile_value_bb, [0.0, 10.0]);
    assert_eq!(vulnerable.restricted.response_gain_bb, [0.0, 0.0]);
    assert_eq!(vulnerable.added_response_gain_bb, [10.0, 0.0]);
    assert_eq!(vulnerable.expanded.exploitability_bb, 5.0);
    assert_eq!(vulnerable.mapping.added_actions_by_seat, [1, 0]);
    assert_eq!(
        vulnerable.mapping.omitted_action_witnesses[0].wager_target_chips,
        4000
    );
    let resilient = evaluate_policy(&wider, &larger, &candidate, OffTree::CheckCall).unwrap();
    assert_eq!(resilient.added_response_gain_bb, [0.0, 0.0]);
}

#[test]
fn opponent_holdings_are_integrated_before_the_same_information_set_maximizes() {
    let mut spec = game(
        &[0, 5, 10, 15, 24],
        10_000,
        [&[([46, 45], 1.0)], &[([48, 50], 1.0), ([42, 38], 1.0)]],
    );
    spec.betting.streets[2].bets[0].push(Size::To { chips: 4000 });
    let game = spec.validate().unwrap();
    let policy = fixed_policy(&game, game.root(), &check_call);
    let value = evaluate_policy(&game, &policy, &policy, OffTree::LargerControl).unwrap();
    // Against equal mass AA and QJ, both check and the always-called 4bb
    // bet earn 5bb. A clairvoyant responder would get 7bb by betting only
    // against QJ. Profile reach of the bet is zero in this fixed policy.
    assert_eq!(value.expanded.profile_value_bb, [5.0, 5.0]);
    close(value.expanded.best_response_value_bb[0], 5.0);
    assert_eq!(value.expanded.response_gain_bb, [0.0, 0.0]);
}

#[test]
fn weighted_overlapping_ranges_and_odd_chip_ties_preserve_mass_and_conservation() {
    let spec = game(
        &[32, 36, 40, 44, 48],
        10_001,
        [
            &[([0, 1], 1.0), ([4, 5], 3.0)],
            &[([0, 2], 5.0), ([6, 7], 1.0), ([44, 2], 20.0)],
        ],
    );
    let game = spec.validate().unwrap();
    let policy = fixed_policy(&game, game.root(), &check_call);
    let value = evaluate_policy(&game, &policy, &policy, OffTree::LargerControl).unwrap();
    // Royal flush on the board. The blocked row and one incompatible pair
    // cannot influence the split, and seat 0 receives the odd chip.
    assert_eq!(value.compatible_private_deals, 3);
    close(value.expanded.profile_value_bb[0], 5.001);
    close(value.expanded.profile_value_bb[1], 5.0);
    close(value.expanded.conservation_residual_bb, 0.0);
}

#[test]
fn turn_profile_matches_complete_per_deal_river_enumeration() {
    let spec = game(
        &[0, 5, 10, 15],
        10_001,
        [
            &[([46, 45], 1.0), ([48, 49], 3.0)],
            &[([48, 50], 2.0), ([42, 38], 5.0)],
        ],
    );
    let game = spec.clone().validate().unwrap();
    let policy = fixed_policy(&game, game.root(), &check_call);
    let value = evaluate_policy(&game, &policy, &policy, OffTree::LargerControl).unwrap();
    let all = all_combos();
    let mut total = [0.0; 2];
    let mut mass = 0.0;
    for a in &spec.ranges[0] {
        let first = all[a.combo_key as usize];
        for b in &spec.ranges[1] {
            let second = all[b.combo_key as usize];
            if first.overlaps(second) {
                continue;
            }
            let weight = a.weight * b.weight;
            mass += weight;
            let known = [
                spec.board.clone(),
                first.cards().to_vec(),
                second.cards().to_vec(),
            ]
            .concat();
            let mut runouts = 0;
            for card in 0..52 {
                if known.contains(&card) {
                    continue;
                }
                runouts += 1;
                let river = [spec.board.clone(), vec![card]].concat();
                let hi = evaluate(&[river.clone(), first.cards().to_vec()].concat());
                let lo = evaluate(&[river, second.cards().to_vec()].concat());
                let award = match hi.cmp(&lo) {
                    Ordering::Greater => [10.001, 0.0],
                    Ordering::Equal => [5.001, 5.0],
                    Ordering::Less => [0.0, 10.001],
                };
                for p in 0..2 {
                    total[p] += weight * award[p] / 44.0;
                }
            }
            assert_eq!(runouts, 44);
        }
    }
    for (p, total) in total.into_iter().enumerate() {
        close(value.expanded.profile_value_bb[p], total / mass);
        close(value.expanded.best_response_value_bb[p], total / mass);
    }
}

#[test]
fn exact_production_f64_rows_match_independent_turn_profile_and_both_responses() {
    let mut spec = game(
        &[0, 5, 10, 15],
        10_001,
        [
            &[([46, 45], 1.0), ([48, 49], 3.0)],
            &[([48, 50], 2.0), ([42, 38], 5.0)],
        ],
    );
    spec.betting.streets[1].bets[0].push(Size::To { chips: 4000 });
    spec.betting.streets[2].bets[0].push(Size::To { chips: 4000 });
    let game = spec.clone().validate().unwrap();
    let mut solver = RiverSolve::new(spec, SolveOptions::default()).unwrap();
    solver.step(16).unwrap();
    let reference = solver.check().unwrap();
    let frozen = Node::import(
        &game,
        serde_json::from_value(solver.policy_dump().unwrap()).unwrap(),
    )
    .unwrap();
    let value = evaluate_policy(&game, &frozen, &frozen, OffTree::LargerControl).unwrap();
    for p in 0..2 {
        close(
            value.expanded.profile_value_bb[p],
            reference.quality.profile_value_bb[p],
        );
        close(
            value.expanded.best_response_value_bb[p],
            reference.quality.best_response_value_bb[p],
        );
    }
    close(value.expanded.nash_conv_bb, reference.quality.nash_conv_bb);
    assert_eq!(value.added_response_gain_bb, [0.0, 0.0]);
}

#[test]
fn a_turn_deviation_cannot_see_the_river_before_choosing_whether_to_bet() {
    let mut spec = game(
        &[0, 5, 26, 35],
        10_000,
        [&[([46, 45], 1.0)], &[([48, 50], 1.0)]],
    );
    spec.betting.streets[1].bets[0].push(Size::To { chips: 4000 });
    let game = spec.validate().unwrap();
    let fixed = fixed_policy(&game, game.root(), &check_call);
    let value = evaluate_policy(&game, &fixed, &fixed, OffTree::LargerControl).unwrap();
    // The two remaining kings are seat 0's only wins. Against a fixed
    // caller, checking earns 20/44bb while betting earns (2*14-42*4)/44bb.
    // Knowing the river first would let the bettor gain another 8/44bb.
    close(value.expanded.profile_value_bb[0], 20.0 / 44.0);
    close(value.expanded.best_response_value_bb[0], 20.0 / 44.0);
}
