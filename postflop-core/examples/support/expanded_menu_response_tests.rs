use super::super::{evaluate_policy, Evaluation, Node, OffTree, Phase};
use super::{close, game};
use postflop_core::{
    river::{expanded::ExpandedAudit, RiverSolve, Snapshot, SolveOptions},
    rules::Size,
    GameSpec, ValidatedGame,
};

struct Frozen {
    game: ValidatedGame,
    solver: RiverSolve,
    snapshot: Snapshot,
    oracle: Node,
}

fn freeze(spec: GameSpec) -> Frozen {
    let game = spec.clone().validate().unwrap();
    let mut solver = RiverSolve::new(
        spec,
        SolveOptions {
            target_pot_fraction: 0.02,
            ..SolveOptions::default()
        },
    )
    .unwrap();
    for _ in 0..16 {
        solver.step(64).unwrap();
        let snapshot = solver.check().unwrap();
        if snapshot.quality.qualified {
            let dump = solver.policy_dump().unwrap();
            assert_eq!(dump["snapshot"]["strategyKey"], snapshot.strategy_key);
            let oracle = Node::import(&game, serde_json::from_value(dump).unwrap()).unwrap();
            return Frozen {
                game,
                solver,
                snapshot,
                oracle,
            };
        }
    }
    panic!("test policy did not qualify: {:?}", solver.snapshot());
}

fn assert_matches_oracle(
    report: &ExpandedAudit,
    oracle: &Evaluation,
    base: &Frozen,
    expanded: &Frozen,
) {
    assert_eq!(report.base_game_key, base.snapshot.game_key);
    assert_eq!(report.base_strategy_key, base.snapshot.strategy_key);
    assert_eq!(report.expanded_game_key, expanded.snapshot.game_key);
    assert_eq!(report.expanded_strategy_key, expanded.snapshot.strategy_key);
    close(report.starting_pot_bb, oracle.expanded.starting_pot_bb);
    close(
        report.restricted_nash_conv_bb,
        oracle.restricted.nash_conv_bb,
    );
    close(report.expanded_nash_conv_bb, oracle.expanded.nash_conv_bb);
    close(
        report.expanded_exploitability_bb,
        oracle.expanded.exploitability_bb,
    );
    for seat in 0..2 {
        close(
            report.profile_value_bb[seat],
            base.snapshot.quality.profile_value_bb[seat],
        );
        close(
            report.profile_value_bb[seat],
            oracle.expanded.profile_value_bb[seat],
        );
        close(
            report.restricted_best_response_value_bb[seat],
            base.snapshot.quality.best_response_value_bb[seat],
        );
        close(
            report.restricted_best_response_value_bb[seat],
            oracle.restricted.best_response_value_bb[seat],
        );
        close(
            report.expanded_best_response_value_bb[seat],
            oracle.expanded.best_response_value_bb[seat],
        );
        close(
            report.response_gain_bb[seat],
            oracle.expanded.response_gain_bb[seat],
        );
        close(
            report.added_response_gain_bb[seat],
            oracle.added_response_gain_bb[seat],
        );
    }
}

fn polar_river() -> (GameSpec, GameSpec) {
    // OOP has the winning wheel or a losing QJ, with equal probability.
    // IP always holds kings, so the value of a bet depends on the bluff rate.
    let base = game(
        &[0, 5, 10, 15, 24],
        10_000,
        [&[([48, 50], 1.0), ([42, 38], 1.0)], &[([46, 45], 1.0)]],
    );
    let mut expanded = base.clone();
    expanded.betting.streets[2].bets[0].push(Size::To { chips: 4_000 });
    (base, expanded)
}

#[test]
fn expanded_audit_ranks_omitted_bets_against_their_frozen_control_call_rates() {
    let (base, mut expanded) = polar_river();
    expanded.betting.streets[2].bets[0].push(Size::To { chips: 8_000 });
    let base = freeze(base);
    let expanded = freeze(expanded);
    let oracle = evaluate_policy(
        &expanded.game,
        &expanded.oracle,
        &base.oracle,
        OffTree::LargerControl,
    )
    .unwrap();
    let report = base.solver.audit_expanded(&expanded.solver).unwrap();
    assert_matches_oracle(&report, &oracle, &base, &expanded);

    let targets = [8_000, 4_000];
    let gains = targets.map(|chips| {
        let call_rate = expanded
            .solver
            .view(&expanded.snapshot.strategy_key, &[format!("wager:{chips}")])
            .unwrap()
            .rows[0]
            .probabilities[1];
        let wager_bb = chips as f64 / 1_000.0;
        // A winning bet earns the wager again when called. A bluff earns
        // 10bb against a fold and loses the wager when called.
        [
            wager_bb * call_rate,
            (10.0 - (10.0 + wager_bb) * call_rate).max(0.0),
        ]
    });
    let expected = (gains[0][0].max(gains[1][0]) + gains[0][1].max(gains[1][1])) / 2.0;
    close(report.profile_value_bb[0], 5.0);
    close(report.profile_value_bb[1], 5.0);
    close(report.restricted_nash_conv_bb, 0.0);
    close(report.added_response_gain_bb[0], expected);
    // The 8bb bet alone gains at least 20/9bb over any call frequency.
    assert!(report.added_response_gain_bb[0] >= 20.0 / 9.0 - 1e-10);
    close(report.added_response_gain_bb[1], 0.0);

    let passive = evaluate_policy(
        &expanded.game,
        &expanded.oracle,
        &base.oracle,
        OffTree::CheckCall,
    )
    .unwrap();
    close(passive.added_response_gain_bb[0], 4.0);
    assert!(passive.added_response_gain_bb[0] - report.added_response_gain_bb[0] > 0.2);

    assert_eq!(report.candidates.len(), 2);
    for (omission, (chips, by_hand)) in report.candidates.iter().zip(targets.into_iter().zip(gains))
    {
        assert!(omission.path.is_empty());
        assert_eq!(omission.actor, 0);
        assert_eq!(omission.action_id, format!("wager:{chips}"));
        assert_eq!(omission.wager_target_chips, chips);
        close(omission.gain_bb, by_hand.iter().sum::<f64>() / 2.0);
    }
    assert!(report.candidates[0].gain_bb - report.candidates[1].gain_bb > 0.2);
}

#[test]
fn expanded_audit_matches_pairwise_values_for_check_raises_and_card_removal() {
    let mut base = game(
        &[0, 5, 10, 15],
        10_001,
        [
            &[([46, 45], 1.0), ([46, 49], 3.0)],
            &[([49, 50], 2.0), ([42, 38], 5.0)],
        ],
    );
    base.betting.max_raises = Some(2);
    base.betting.streets[1].bets[1].push(Size::To { chips: 2_000 });
    let mut expanded = base.clone();
    expanded.betting.streets[1].raises[0].push(Size::To { chips: 6_000 });
    expanded.betting.streets[1].raises[1].push(Size::To { chips: 14_000 });
    let base = freeze(base);
    let expanded = freeze(expanded);

    let after_check = &base.oracle.children[0];
    assert_eq!(after_check.actions, ["check", "wager:2000"]);
    let after_bet = &after_check.children[1];
    assert_eq!(after_bet.actions, ["fold", "call"]);
    let river_arrivals = &after_bet.children[1];
    assert_eq!(river_arrivals.state.phase, Phase::Chance);
    // Card 46 is in every deal. Card 49 shares private support between
    // seats and is available as a river only on one of the compatible deals.
    assert_eq!(river_arrivals.children.len(), 47);
    assert!(!river_arrivals
        .children
        .iter()
        .any(|n| n.state.board[4] == 46));
    assert!(river_arrivals
        .children
        .iter()
        .any(|n| n.state.board[4] == 49));
    let after_raise = &expanded.oracle.children[0].children[1].children[2];
    assert_eq!(after_raise.actions, ["fold", "call", "wager:14000"]);

    let oracle = evaluate_policy(
        &expanded.game,
        &expanded.oracle,
        &base.oracle,
        OffTree::LargerControl,
    )
    .unwrap();
    assert_eq!(oracle.compatible_private_deals, 3);
    let report = base.solver.audit_expanded(&expanded.solver).unwrap();
    assert_matches_oracle(&report, &oracle, &base, &expanded);
    assert_eq!(report.candidates.len(), 1);
    let omission = &report.candidates[0];
    assert_eq!(omission.path, ["check", "wager:2000"]);
    assert_eq!(omission.actor, 0);
    assert_eq!(omission.action_id, "wager:6000");
    assert_eq!(omission.wager_target_chips, 6_000);
    close(omission.gain_bb, oracle.added_response_gain_bb[0]);
    close(report.added_response_gain_bb[1], 0.0);
}

#[test]
fn expanded_audit_preserves_identity_and_refuses_incompatible_or_unfrozen_games() {
    let (base, expanded) = polar_river();
    let mut unfrozen = RiverSolve::new(expanded.clone(), SolveOptions::default()).unwrap();
    let mut changed_range = expanded.clone();
    changed_range.ranges[0][0].weight = 3.0;
    let changed_range = freeze(changed_range);
    let base = freeze(base);
    let expanded = freeze(expanded);

    let unchanged = evaluate_policy(
        &base.game,
        &base.oracle,
        &base.oracle,
        OffTree::LargerControl,
    )
    .unwrap();
    let report = base.solver.audit_expanded(&base.solver).unwrap();
    assert_matches_oracle(&report, &unchanged, &base, &base);
    assert!(report.candidates.is_empty());
    assert_eq!(report.added_response_gain_bb, [0.0, 0.0]);

    assert_eq!(
        expanded
            .solver
            .audit_expanded(&base.solver)
            .unwrap_err()
            .code,
        "audit-tree"
    );
    assert_eq!(
        base.solver
            .audit_expanded(&changed_range.solver)
            .unwrap_err()
            .code,
        "audit-tree"
    );
    assert_eq!(
        base.solver.audit_expanded(&unfrozen).unwrap_err().code,
        "unfinished"
    );
    unfrozen.step(1).unwrap();
    let unqualified = unfrozen.check().unwrap();
    assert!(!unqualified.quality.qualified);
    assert_eq!(
        base.solver.audit_expanded(&unfrozen).unwrap_err().code,
        "unfinished"
    );
    assert_eq!(
        base.solver.snapshot().unwrap().strategy_key,
        base.snapshot.strategy_key
    );
}
