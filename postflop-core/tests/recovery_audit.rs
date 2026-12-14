#[allow(dead_code)]
#[path = "../examples/support/cfrd.rs"]
mod cfrd;
#[path = "../examples/support/recovery_audit.rs"]
mod recovery_audit;

use cfrd::{ChildSolver, Context, Options, Recipe, RecoveryMethod, Tree, Values};
use recovery_audit::{Audit, RecoveryAuditReport};
use sha2::{Digest, Sha256};
use std::cell::RefCell;

fn frozen_turn(spec: postflop_core::GameSpec, cut_before_river: bool) -> Recipe {
    let mut ctx = Context::new(spec.clone());
    let options = Options {
        trunk_updates: 16,
        child_solver: ChildSolver::SequenceForm,
        cut_before_river,
        ..Options::default()
    };
    ctx.cut_before_river = cut_before_river;
    let root = ctx.game.root();
    let mut trunk = Tree::build(&mut ctx, root, true);
    trunk.train(&mut ctx, &options, options.trunk_updates);
    let frozen = trunk.freeze(spec, options);
    serde_json::from_slice(&serde_json::to_vec(&frozen).unwrap()).unwrap()
}

fn assess(recipe: &Recipe) -> (Context, Values, RecoveryAuditReport) {
    assess_with(recipe, RecoveryMethod::Dcfr)
}

fn assess_with(recipe: &Recipe, method: RecoveryMethod) -> (Context, Values, RecoveryAuditReport) {
    let (mut ctx, mut tree) = recipe.restore();
    ctx.recovery_method = method;
    let audit = RefCell::new(Audit::new(recipe).unwrap());
    let values = tree
        .try_evaluate_with_audits(
            &mut ctx,
            &recipe.options,
            &mut |path, reach, summary, actual, native| {
                audit
                    .borrow_mut()
                    .observe_cut(path, reach, summary, actual, native)
                    .unwrap();
            },
            &mut |path, protected, reach, summary, follow, actual, native| {
                audit
                    .borrow_mut()
                    .observe_gadget(path, protected, reach, summary, follow, actual, native)
                    .unwrap();
            },
        )
        .expect("fixture must produce actual rows for audit");
    let checked = audit.into_inner().finish(&values).unwrap();
    (ctx, values, checked)
}

#[test]
fn audits_actual_two_seat_recovery_and_gadgets_on_both_cut_placements() {
    for pre_chance in [true, false] {
        let recipe = frozen_turn(cfrd::specification("turn-dry"), pre_chance);
        let (ctx, values, checked) = assess(&recipe);
        let cuts = recipe.rows.iter().filter(|r| r.cfv.is_some()).count();
        assert_eq!(checked.cuts_verified, cuts);
        assert_eq!(checked.gadgets_verified, cuts * 2);
        assert_eq!(ctx.recovery_solves, (cuts * 2) as u64);
        assert_eq!(checked.compatible_private_deals, 3);
        assert_eq!(checked.cfv_limit_hits as u64, ctx.recovery_limit_hits);
        assert_eq!(
            checked.gadget_limit_hits as u64,
            ctx.recovery_gadget_limit_hits
        );
        assert!((checked.nash_conv_bb - values.nash()).abs() < 1e-10);
        assert!((checked.worst_cfv_excess_bb - ctx.worst_recovery_excess_bb).abs() < 1e-10);
        assert!((checked.worst_gadget_error_bb - ctx.worst_recovery_gadget_error_bb).abs() < 1e-10);
        assert!(checked.max_root_native_value_difference_bb <= 1e-10);
        assert!(checked.max_cut_native_value_difference_bb <= 1e-10);
        assert!(checked.max_gadget_native_value_difference_bb <= 1e-10);
        assert!(checked.conservation_residual_bb <= 1e-10);
        assert!(checked.worst_gadget_conservation_residual_bb <= 1e-10);
        assert!(checked.probability_residual <= 1e-12);
        assert!(checked.checked_protected_hands > 0);
        assert!(checked.private_policy_rows > 2 * cuts);
        assert_eq!(
            checked.combined_pass,
            checked.nash_pass && checked.cfv_safety_pass && checked.gadget_safety_pass
        );
    }
}

#[test]
fn verifies_fingerprints_and_rejects_missing_actual_gadget_coverage() {
    let recipe = frozen_turn(cfrd::specification("turn-paired"), true);
    let (_, _, first) = assess(&recipe);
    let (_, _, second) = assess(&recipe);
    assert_eq!(
        first.boundary_input_fingerprint,
        second.boundary_input_fingerprint
    );
    assert_eq!(
        first.complete_strategy_fingerprint,
        second.complete_strategy_fingerprint
    );

    let (mut ctx, mut tree) = recipe.restore();
    let mut audit = Audit::new(&recipe).unwrap();
    let values = tree
        .try_evaluate_with_audit(
            &mut ctx,
            &recipe.options,
            &mut |path, reach, summary, actual, native| {
                audit
                    .observe_cut(path, reach, summary, actual, native)
                    .unwrap();
            },
        )
        .unwrap();
    let only_cut = audit.finish(&values).unwrap();
    assert_eq!(
        only_cut.complete_strategy_fingerprint,
        first.complete_strategy_fingerprint
    );
    assert_eq!(only_cut.cuts_verified, first.cuts_verified);
    assert!(!only_cut.gadget_safety_pass && !only_cut.combined_pass);
}

#[test]
fn exact_recovery_policy_and_take_follow_witness_share_the_legacy_boundary_inputs() {
    let recipe = frozen_turn(cfrd::specification("turn-dry"), true);
    let (_, _, legacy) = assess(&recipe);
    let (ctx, _, exact) = assess_with(&recipe, RecoveryMethod::SequenceForm);
    assert_eq!(
        exact.boundary_input_fingerprint,
        legacy.boundary_input_fingerprint
    );
    assert_eq!(exact.decision_histories, legacy.decision_histories);
    assert_eq!(exact.private_policy_rows, legacy.private_policy_rows);
    assert_eq!(exact.gadgets_verified, 2 * exact.cuts_verified);
    assert_eq!(ctx.recovery_lp.successes, exact.gadgets_verified as u64);
    assert!(exact.cfv_safety_pass && exact.gadget_safety_pass);
    assert!(exact.max_root_native_value_difference_bb <= 1e-10);
    assert!(exact.max_cut_native_value_difference_bb <= 1e-10);
    assert!(exact.max_gadget_native_value_difference_bb <= 1e-10);
}

#[test]
fn checks_frozen_reach_identity_and_requires_every_actual_cut() {
    let recipe = frozen_turn(cfrd::specification("turn-dry"), true);
    let (mut ctx, mut tree) = recipe.restore();
    let mut audit = Audit::new(&recipe).unwrap();
    let mut tampered = 0;
    let values = tree
        .try_evaluate_with_audit(
            &mut ctx,
            &recipe.options,
            &mut |path, reach, summary, actual, native| {
                let mut wrong_reach = *reach;
                wrong_reach[0][0] += 0.01;
                let error = audit
                    .observe_cut(path, &wrong_reach, summary, actual, native)
                    .err()
                    .expect("detection of changed own reach");
                assert!(error.contains("changed a frozen boundary input"));
                tampered += 1;
            },
        )
        .unwrap();
    assert!(tampered > 0);
    assert!(audit
        .finish(&values)
        .err()
        .unwrap()
        .contains("missing actual recovered policy"));
}

#[test]
fn zero_own_reach_does_not_remove_the_protected_hand_safety_checks() {
    let mut recipe = frozen_turn(cfrd::specification("turn-dry"), true);
    let root = recipe.game.clone().validate().unwrap();
    let actions = root.root().actions(&root.spec.betting);
    let check = actions.iter().position(|a| a.id == "check").unwrap();
    for record in &mut recipe.rows {
        if record.path.is_empty() {
            for row in record
                .policy
                .as_mut()
                .unwrap()
                .chunks_exact_mut(actions.len())
            {
                row.fill(0.0);
                row[check] = 1.0;
            }
        }
        if let Some(summary) = &mut record.cfv {
            // Synthetic Take values are zero even when the other seat never
            // enters a branch. Keep all otherwise legal policy rows intact.
            summary.iter_mut().for_each(|seat| seat.fill(0.0));
        }
    }
    recipe.key.clear();
    recipe.key = format!("{:x}", Sha256::digest(serde_json::to_vec(&recipe).unwrap()));
    let (ctx, _, checked) = assess(&recipe);
    assert!(checked.checked_zero_own_reach_hands > 0);
    assert!(checked.checked_protected_hands > checked.checked_zero_own_reach_hands);
    assert_eq!(checked.cfv_limit_hits as u64, ctx.recovery_limit_hits);
    assert!(checked.max_cut_native_value_difference_bb < 1e-10);
}
