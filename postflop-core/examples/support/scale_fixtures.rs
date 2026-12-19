//! Native recovery benchmarks derived from the frozen two-hand flop games.
//! Each case keeps a 2bb pot, a 1bb opening size and an all-in on every street,
//! with no raises. The 1bb bet is half-pot at the root and stays fixed in chips.
//! Deeper stacks change the shove size and let more lines reach later decisions.
//! The scale comparison covers these exact holdings and restricted menus.

use super::cfrd;
use postflop_core::{cards::Combo, game::ComboWeight, GameSpec};

// Keep the weighted anchors from the frozen inputs and append these hands in
// order so the 3-, 4- and 8-hand ranges share the same prefixes. Both boards
// admit every added hand. The heart flushes share Qh on the monotone flop.
const ADDITIONS: [[(u8, u8, f64); 6]; 2] = [
    [
        (46, 42, 0.55), // Kh Qh
        (36, 32, 0.35), // Jc Tc
        (20, 21, 0.30), // 7c 7d
        (49, 13, 0.25), // Ad 5d
        (30, 26, 0.20), // 9h 8h
        (40, 28, 0.15), // Qc 9c
    ],
    [
        (42, 38, 0.50), // Qh Jh
        (39, 35, 0.40), // Js Ts
        (49, 36, 0.30), // Ad Jc
        (30, 27, 0.25), // 9h 8s
        (24, 20, 0.20), // 8c 7c
        (19, 15, 0.10), // 6s 5s
    ],
];

pub fn fixture(name: &str) -> Option<GameSpec> {
    let (base, hands, stack_bb) = match name {
        "flop-scale-high-r3" => ("flop-fresh-high", 3, 2),
        "flop-scale-high-r4" => ("flop-fresh-high", 4, 2),
        "flop-scale-high-r8" => ("flop-fresh-high", 8, 2),
        "flop-scale-high-d20" => ("flop-fresh-high", 2, 20),
        "flop-scale-high-d100" => ("flop-fresh-high", 2, 100),
        "flop-scale-high-r4-d20" => ("flop-fresh-high", 4, 20),
        "flop-scale-high-r8-d100" => ("flop-fresh-high", 8, 100),
        "flop-scale-monotone-r4-d20" => ("flop-fresh-monotone", 4, 20),
        "flop-scale-high-r32" => ("flop-fresh-high", 32, 2),
        "flop-scale-high-r16-d100" => ("flop-fresh-high", 16, 100),
        "flop-scale-high-r32-d100" => ("flop-fresh-high", 32, 100),
        "flop-scale-high-r128-d100" => ("flop-fresh-high", 128, 100),
        "flop-scale-high-r64-d100" => ("flop-fresh-high", 64, 100),
        _ => return None,
    };
    let mut game = cfrd::specification(base);
    game.stacks = [stack_bb * u64::from(game.units_per_bb); 2];
    for (seat, (range, additions)) in game.ranges.iter_mut().zip(ADDITIONS).enumerate() {
        range.extend(
            additions[..(hands - 2).min(6)]
                .iter()
                .map(|&(a, b, weight)| ComboWeight {
                    combo_key: Combo::new(a, b).key() as u16,
                    weight,
                }),
        );
        if hands > 8 {
            // Dense controls only. A deterministic permutation of the 1326
            // keys spreads added support across ranks and suits for each seat.
            let combos = postflop_core::cards::all_combos();
            for i in 0..combos.len() {
                let key = (i * 503 + seat * 271) % combos.len();
                if combos[key]
                    .cards()
                    .iter()
                    .any(|card| game.board.contains(card))
                    || range.iter().any(|h| usize::from(h.combo_key) == key)
                {
                    continue;
                }
                range.push(ComboWeight {
                    combo_key: key as u16,
                    weight: 0.25,
                });
                if range.len() == hands {
                    break;
                }
            }
            assert_eq!(range.len(), hands);
        }
    }
    Some(game)
}

#[cfg(test)]
mod tests {
    use super::*;
    use postflop_core::cards::all_combos;
    use serde_json::to_value;

    #[test]
    fn scaled_flops_keep_exact_range_support_and_compatible_deals() {
        let combos = all_combos();
        for (name, hands, deals) in [
            ("flop-scale-high-r3", 3, 6),
            ("flop-scale-high-r4", 4, 13),
            ("flop-scale-high-r8", 8, 56),
            ("flop-scale-high-d20", 2, 3),
            ("flop-scale-high-d100", 2, 3),
            ("flop-scale-high-r4-d20", 4, 13),
            ("flop-scale-high-r8-d100", 8, 56),
            ("flop-scale-high-r16-d100", 16, 235),
            ("flop-scale-high-r32-d100", 32, 943),
            ("flop-scale-high-r64-d100", 64, 3745),
            ("flop-scale-high-r128-d100", 128, 14934),
            ("flop-scale-monotone-r4-d20", 4, 13),
        ] {
            let game = fixture(name).unwrap().validate().unwrap().spec;
            assert_eq!(game.ranges.each_ref().map(Vec::len), [hands; 2], "{name}");
            let mut compatible = 0;
            for a in &game.ranges[0] {
                for b in &game.ranges[1] {
                    if !combos[usize::from(a.combo_key)].overlaps(combos[usize::from(b.combo_key)])
                    {
                        compatible += 1;
                    }
                }
            }
            assert_eq!(compatible, deals, "{name}");
        }
    }

    #[test]
    fn dense_controls_extend_the_same_exact_support() {
        let small = fixture("flop-scale-high-r8").unwrap();
        let shallow = fixture("flop-scale-high-r32").unwrap();
        let medium = fixture("flop-scale-high-r16-d100").unwrap();
        let deep = fixture("flop-scale-high-r32-d100").unwrap();
        let wide = fixture("flop-scale-high-r64-d100").unwrap();
        for g in [&shallow, &deep, &wide] {
            g.clone().validate().unwrap();
        }
        assert_eq!(
            to_value(&shallow.ranges).unwrap(),
            to_value(&deep.ranges).unwrap()
        );
        for p in 0..2 {
            assert_eq!(wide.ranges[p].len(), 64);
            assert_eq!(
                to_value(&wide.ranges[p][..16]).unwrap(),
                to_value(&medium.ranges[p]).unwrap()
            );
            assert_eq!(
                to_value(&wide.ranges[p][..8]).unwrap(),
                to_value(&small.ranges[p]).unwrap()
            );
            assert_eq!(
                to_value(&wide.ranges[p][..32]).unwrap(),
                to_value(&deep.ranges[p]).unwrap()
            );
        }
    }

    #[test]
    fn eight_hand_odd_pot_matches_uncached_training() {
        // Exercise both words of the 64-pair outcome signature and the odd
        // chip rule on a complete turn subtree of the largest pilot range.
        use cfrd::{ChildSolver, Context, Options, Tree};
        let mut spec = fixture("flop-scale-high-r8").unwrap();
        spec.board.push(3);
        spec.pot_before_street += 1;
        let options = Options {
            child_solver: ChildSolver::SequenceForm,
            trunk_updates: 2,
            ..Options::default()
        };
        let train = |reuse| {
            let mut ctx = Context::new(spec.clone());
            if reuse {
                ctx.enable_basis_cache(true);
            }
            let root = ctx.game.root();
            let mut tree = Tree::build(&mut ctx, root, true);
            tree.train(&mut ctx, &options, options.trunk_updates);
            let stats = &ctx.sequence_stats;
            assert_eq!(stats.child_hits > 0, reuse);
            assert!(stats.peak_retained_bytes <= 2 * 1024 * 1024);
            (
                serde_json::to_vec(&tree.freeze(spec.clone(), options.clone())).unwrap(),
                ctx.lp_pivots + stats.saved_pivots + stats.basis_saved_pivots,
                ctx.lp_fallbacks,
            )
        };
        assert_eq!(train(false), train(true));
    }

    #[test]
    fn scaled_flops_vary_only_the_named_inputs() {
        let baseline = cfrd::specification("flop-fresh-high");
        let broad = fixture("flop-scale-high-r8").unwrap();
        for (name, hands, stack_bb) in [
            ("flop-scale-high-r3", 3, 2),
            ("flop-scale-high-r4", 4, 2),
            ("flop-scale-high-r8", 8, 2),
            ("flop-scale-high-d20", 2, 20),
            ("flop-scale-high-d100", 2, 100),
            ("flop-scale-high-r4-d20", 4, 20),
            ("flop-scale-high-r8-d100", 8, 100),
        ] {
            let game = fixture(name).unwrap();
            assert_eq!(game.stacks, [stack_bb * 1000; 2], "{name}");
            let mut expected = baseline.clone();
            expected.stacks = game.stacks;
            for (range, expanded) in expected.ranges.iter_mut().zip(&broad.ranges) {
                assert_eq!(
                    to_value(&*range).unwrap(),
                    to_value(&expanded[..2]).unwrap()
                );
                range.extend_from_slice(&expanded[2..hands]);
            }
            assert_eq!(
                to_value(game).unwrap(),
                to_value(expected).unwrap(),
                "{name}"
            );
        }

        let mut expected = fixture("flop-scale-high-r4-d20").unwrap();
        expected.board = vec![2, 18, 34]; // 2h 6h Th
        let monotone = fixture("flop-scale-monotone-r4-d20").unwrap();
        assert_eq!(to_value(monotone).unwrap(), to_value(expected).unwrap());
    }
}
