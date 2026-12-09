//! Small independent reconstruction pilots, NOT a production CFR-D solver.
//! Enumerated normal form is deliberately capped at 4096 payoff cells. This
//! checks safety/leaf contracts; it establishes no large-game memory or latency.
use postflop_core::{
    cards::Combo,
    game::ComboWeight,
    payoff,
    river::{RiverSolve, SolveOptions},
    rules::Phase,
    GameSpec,
};

struct Matrix {
    rows: usize,
    cols: usize,
    values: Vec<f64>,
}
impl Matrix {
    fn new(rows: usize, cols: usize, value: impl Fn(usize, usize) -> f64) -> Self {
        assert!(
            rows > 0 && cols > 0 && rows * cols <= 4096,
            "enumeration is only a tiny-game oracle"
        );
        Self {
            rows,
            cols,
            values: (0..rows)
                .flat_map(|r| (0..cols).map(move |c| (r, c)))
                .map(|(r, c)| value(r, c))
                .collect(),
        }
    }
    fn at(&self, row: usize, col: usize) -> f64 {
        self.values[row * self.cols + col]
    }
    fn row_values(&self, col: &[f64]) -> Vec<f64> {
        (0..self.rows)
            .map(|r| (0..self.cols).map(|c| self.at(r, c) * col[c]).sum())
            .collect()
    }
    fn col_values(&self, row: &[f64]) -> Vec<f64> {
        (0..self.cols)
            .map(|c| (0..self.rows).map(|r| self.at(r, c) * row[r]).sum())
            .collect()
    }
    fn nash(&self, row: &[f64], col: &[f64]) -> f64 {
        for probabilities in [row, col] {
            assert!(probabilities
                .iter()
                .all(|p| p.is_finite() && *p >= 0.0 && *p <= 1.0));
            assert!((probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
        self.row_values(col)
            .into_iter()
            .fold(f64::NEG_INFINITY, f64::max)
            - self
                .col_values(row)
                .into_iter()
                .fold(f64::INFINITY, f64::min)
    }
    fn profile(&self, row: &[f64], col: &[f64]) -> f64 {
        row.iter()
            .zip(self.row_values(col))
            .map(|(p, v)| p * v)
            .sum()
    }
    fn solve(&self, steps: usize) -> [Vec<f64>; 2] {
        // Independent normal-form alternating RM+, with linear averaging. The
        // production extensive-form DCFR code is neither called nor changed.
        let mut regrets = [vec![0.0; self.rows], vec![0.0; self.cols]];
        let mut average = regrets.clone();
        for t in 1..=steps {
            let row = normalized(&regrets[0]);
            let col = normalized(&regrets[1]);
            let values = self.row_values(&col);
            let value: f64 = row.iter().zip(&values).map(|(p, v)| p * v).sum();
            for r in 0..self.rows {
                regrets[0][r] = (regrets[0][r] + values[r] - value).max(0.0);
                average[0][r] += t as f64 * row[r];
            }
            let values = self.col_values(&normalized(&regrets[0]));
            let value: f64 = col.iter().zip(&values).map(|(p, v)| p * v).sum();
            for c in 0..self.cols {
                regrets[1][c] = (regrets[1][c] + value - values[c]).max(0.0);
                average[1][c] += t as f64 * col[c];
            }
        }
        average.map(|a| normalized(&a))
    }
}
fn normalized(values: &[f64]) -> Vec<f64> {
    let sum: f64 = values.iter().sum();
    if sum > 0.0 {
        values.iter().map(|v| v / sum).collect()
    } else {
        vec![1.0 / values.len() as f64; values.len()]
    }
}
fn bit(plan: usize, hand: usize, decision: usize) -> usize {
    (plan >> (hand * 2 + decision)) & 1
}
fn report(value: serde_json::Value) {
    if std::env::var_os("POSTFLOP_RECONSTRUCTION_REPORT").is_some() {
        println!("RECONSTRUCTION_PILOT {value}");
    }
}

#[test]
fn single_leaf_values_and_incomplete_response_menus_can_hide_exploitation() {
    // RPS+ example: scissors wins/loses two. Exact equilibrium is (.4,.4,.2).
    let payoff = [[0.0, -1.0, 2.0], [1.0, 0.0, -2.0], [-2.0, 2.0, 0.0]];
    let full = Matrix::new(3, 3, |r, c| payoff[r][c]);
    let scalar = Matrix::new(3, 1, |_, _| 0.0).solve(100);
    let scalar_loss = -full
        .col_values(&scalar[0])
        .into_iter()
        .fold(f64::INFINITY, f64::min);
    assert!((scalar_loss - 1.0 / 3.0).abs() < 1e-12);
    let restricted = Matrix::new(3, 1, |r, _| payoff[r][0]);
    let incomplete = restricted.solve(10_000);
    assert!(restricted.nash(&incomplete[0], &incomplete[1]) < 0.001);
    let incomplete_loss = -full
        .col_values(&incomplete[0])
        .into_iter()
        .fold(f64::INFINITY, f64::min);
    assert!(
        incomplete_loss > 1.99,
        "a low restricted-game score is not a full-game certificate"
    );
    let complete = full.solve(100_000);
    let nash = full.nash(&complete[0], &complete[1]);
    assert!(nash < 0.002);
    for p in &complete {
        assert!(
            (p[0] - 0.4).abs() < 0.002 && (p[1] - 0.4).abs() < 0.002 && (p[2] - 0.2).abs() < 0.002
        );
    }
    report(
        serde_json::json!({"case":"multi-valued-rps-plus","scalarLeafSecurityLoss":scalar_loss,"incompleteMenuFullSecurityLoss":incomplete_loss,"completeMenuNashConv":nash,"scope":"tiny-game correctness, not Holdem speed"}),
    );
}

#[test]
fn reconstruction_protects_counterfactual_trunk_deviations_not_only_local_play() {
    let payoff = [[0.0, -1.0, 2.0], [1.0, 0.0, -2.0], [-2.0, 2.0, 0.0]];
    let full = Matrix::new(3, 3, |r, c| payoff[r][c]);
    let trunk = [0.4, 0.4, 0.2];
    // With the trunk fixed, every column is a best response. Arbitrarily
    // keeping Rock is locally optimal, but permits an upstream Paper deviation.
    assert!(full.col_values(&trunk).iter().all(|v| v.abs() < 1e-12));
    let unsafe_nash = full.nash(&trunk, &[1.0, 0.0, 0.0]);
    assert_eq!(unsafe_nash, 1.0);
    // Nature weights exclude the protected player's trunk selection. The
    // protected player observes their remembered action and may take its old
    // CFV (zero) or follow. The other player cannot observe that private choice.
    let gadget = Matrix::new(8, 3, |plan, c| {
        (0..3)
            .map(|r| {
                if plan & (1 << r) == 0 {
                    0.0
                } else {
                    payoff[r][c] / 3.0
                }
            })
            .sum()
    });
    let rebuilt = gadget.solve(100_000);
    let safe_nash = full.nash(&trunk, &rebuilt[1]);
    assert!(safe_nash < 0.003);
    report(
        serde_json::json!({"case":"safe-rps-plus-reconstruction","unsafeFullNashConv":unsafe_nash,"safeFullNashConv":safe_nash,"gadgetNashConv":gadget.nash(&rebuilt[0],&rebuilt[1])}),
    );
}

struct RiverOracle {
    game: GameSpec,
    joint: [[f64; 2]; 2],
    check: [[f64; 2]; 2],
    called: [[f64; 2]; 2],
    pot: f64,
}
impl RiverOracle {
    fn new(river: u8) -> Self {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../data/postflop/reference-v1.json")).unwrap();
        let mut spec: GameSpec =
            serde_json::from_value(fixture["fixtures"][0]["game"].clone()).unwrap();
        spec.board = vec![0, 5, 10, 23, river];
        spec.units_per_bb = 1000;
        spec.pot_before_street = 2000;
        spec.stacks = [2000, 2000];
        spec.street_bets = [0, 0];
        spec.to_act = 0;
        spec.acted = [false, false];
        spec.raises = 0;
        spec.last_full_raise = 1000;
        let holes = [
            [Combo::new(51, 50), Combo::new(24, 25)],
            [Combo::new(51, 47), Combo::new(46, 45)],
        ];
        let weights = [[0.6, 0.4], [0.55, 0.45]];
        spec.ranges = std::array::from_fn(|p| {
            (0..2)
                .map(|h| ComboWeight {
                    combo_key: holes[p][h].key() as u16,
                    weight: weights[p][h],
                })
                .collect()
        });
        spec.betting.max_raises = Some(0);
        spec.betting.include_all_in = true;
        for street in &mut spec.betting.streets {
            street.bets = [vec![], vec![]];
            street.raises = [vec![], vec![]];
        }
        let game = spec.validate().unwrap();
        // Preserve our explicit hand order; GameSpec canonicalizes its own rows.
        let joint = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                if holes[0][i].overlaps(holes[1][j]) {
                    0.0
                } else {
                    weights[0][i] * weights[1][j] / game.compatible_mass
                }
            })
        });
        let terminal = |line: &[&str]| {
            let mut s = game.root();
            for action in line {
                s = s.play(action, &game.spec.betting).unwrap();
            }
            assert_eq!(s.phase, Phase::Showdown);
            std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    if joint[i][j] == 0.0 {
                        0.0
                    } else {
                        payoff::settle(&game, &s, Some([holes[0][i].cards(), holes[1][j].cards()]))
                            .unwrap()
                            .unwrap()
                            .net_chips[0] as f64
                            / 1000.0
                    }
                })
            })
        };
        let check = terminal(&["check", "check"]);
        let called = terminal(&["wager:2000", "call"]);
        assert_eq!(called, terminal(&["check", "wager:2000", "call"]));
        assert!((joint.iter().flatten().sum::<f64>() - 1.0).abs() < 1e-12);
        Self {
            game: game.spec,
            joint,
            check,
            called,
            pot: 2.0,
        }
    }
    fn full(&self) -> Matrix {
        // OOP: root check/bet and response to IP bet, for each private hand.
        // IP: check/bet after OOP check and fold/call after OOP bet, per hand.
        Matrix::new(16, 16, |r, c| {
            (0..2)
                .flat_map(|i| (0..2).map(move |j| (i, j)))
                .map(|(i, j)| {
                    self.joint[i][j]
                        * if bit(r, i, 0) == 0 {
                            if bit(c, j, 0) == 0 {
                                self.check[i][j]
                            } else if bit(r, i, 1) == 0 {
                                0.0
                            } else {
                                self.called[i][j]
                            }
                        } else if bit(c, j, 1) == 0 {
                            self.pot
                        } else {
                            self.called[i][j]
                        }
                })
                .sum()
        })
    }
    fn ip_probabilities(mix: &[f64], decision: usize) -> [f64; 2] {
        std::array::from_fn(|h| {
            mix.iter()
                .enumerate()
                .filter(|(plan, _)| bit(*plan, h, decision) == 1)
                .map(|(_, w)| w)
                .sum()
        })
    }
    fn summarize(&self, bet: [f64; 2], own_reach: [f64; 2]) -> Boundary {
        let row_mass = std::array::from_fn(|i| self.joint[i].iter().sum::<f64>());
        let take = std::array::from_fn(|i| {
            // Maximize AFTER summing hidden opponent hands. Crucially, do not
            // multiply by the protected player's probability of checking here.
            let check: f64 = (0..2)
                .map(|j| self.joint[i][j] * (1.0 - bet[j]) * self.check[i][j])
                .sum();
            let call: f64 = (0..2)
                .map(|j| self.joint[i][j] * bet[j] * self.called[i][j])
                .sum();
            (check + call.max(0.0)) / row_mass[i]
        });
        Boundary {
            row_mass,
            take,
            own_reach,
        }
    }
    fn gadget(&self, boundary: &Boundary) -> Matrix {
        assert!(boundary.own_reach.iter().all(|p| *p >= 0.0 && *p <= 1.0));
        assert!(boundary.row_mass.iter().all(|m| *m > 0.0));
        // Protected player chooses Take, Follow/Fold or Follow/Call privately
        // for each holding. IP chooses one action per own holding, not per pair.
        Matrix::new(9, 4, |r, c| {
            (0..2)
                .flat_map(|i| (0..2).map(move |j| (i, j)))
                .map(|(i, j)| {
                    let choice = (r / 3usize.pow(i as u32)) % 3;
                    self.joint[i][j]
                        * if choice == 0 {
                            boundary.take[i]
                        } else if c & (1 << j) == 0 {
                            self.check[i][j]
                        } else if choice == 1 {
                            0.0
                        } else {
                            self.called[i][j]
                        }
                })
                .sum()
        })
    }
    fn reconstruct_ip(bet: [f64; 2], call: [f64; 2]) -> Vec<f64> {
        (0..16)
            .map(|plan| {
                (0..2)
                    .map(|h| {
                        (if bit(plan, h, 0) == 1 {
                            bet[h]
                        } else {
                            1.0 - bet[h]
                        }) * (if bit(plan, h, 1) == 1 {
                            call[h]
                        } else {
                            1.0 - call[h]
                        })
                    })
                    .product()
            })
            .collect()
    }
}
struct Boundary {
    row_mass: [f64; 2],
    take: [f64; 2],
    own_reach: [f64; 2],
}

#[test]
fn exact_holdem_reconstruction_keeps_blockers_zero_own_reach_and_whole_game_quality() {
    // Distinct payoff structures: dry nine, an eight making trips, a king
    // improving IP, and an ace. Merely swapping harmless river cards would
    // repeat the same strategic game and overstate pilot coverage.
    for river in [28, 26, 44, 48] {
        let oracle = RiverOracle::new(river);
        let full = oracle.full();
        let baseline = full.solve(100_000);
        let old_nash = full.nash(&baseline[0], &baseline[1]);
        assert!(old_nash < 0.003);
        let bet = RiverOracle::ip_probabilities(&baseline[1], 0);
        let call = RiverOracle::ip_probabilities(&baseline[1], 1);
        // Behavioural conversion must preserve the complete game's value/BRs.
        let original = RiverOracle::reconstruct_ip(bet, call);
        assert!((full.nash(&baseline[0], &original) - old_nash).abs() < 1e-12);
        let root_check = std::array::from_fn(|h| {
            1.0 - baseline[0]
                .iter()
                .enumerate()
                .filter(|(p, _)| bit(*p, h, 0) == 1)
                .map(|(_, w)| w)
                .sum::<f64>()
        });
        let boundary = oracle.summarize(bet, root_check);
        let zero_reach = oracle.summarize(bet, [0.0, 0.0]);
        assert_eq!(
            boundary.take, zero_reach.take,
            "counterfactual summaries cannot discard own-zero-reach hands"
        );
        let gadget = oracle.gadget(&zero_reach);
        let rebuilt = gadget.solve(100_000);
        let new_bet = std::array::from_fn(|h| {
            rebuilt[1]
                .iter()
                .enumerate()
                .filter(|(plan, _)| plan & (1 << h) != 0)
                .map(|(_, w)| w)
                .sum()
        });
        let new_ip = RiverOracle::reconstruct_ip(new_bet, call);
        let new_nash = full.nash(&baseline[0], &new_ip);
        let new_boundary = oracle.summarize(new_bet, root_check);
        let max_cfv_increase = (0..2)
            .map(|i| boundary.row_mass[i] * (new_boundary.take[i] - boundary.take[i]))
            .fold(0.0, f64::max);
        assert!(
            max_cfv_increase < 0.003,
            "protected counterfactual BR values increased"
        );
        assert!(
            new_nash <= old_nash + 0.006,
            "reconstructed complete policy, not merely local gadget, must pass"
        );
        assert!(new_nash <= oracle.pot * SolveOptions::default().target_pot_fraction);
        let mut core = RiverSolve::new(oracle.game.clone(), SolveOptions::default()).unwrap();
        let checked = (0..64)
            .find_map(|_| {
                core.step(64).unwrap();
                let s = core.check().unwrap();
                s.quality.qualified.then_some(s)
            })
            .unwrap();
        assert!(
            (checked.quality.profile_value_bb[0] - full.profile(&baseline[0], &baseline[1])).abs()
                < checked.quality.nash_conv_bb + old_nash + 1e-9
        );
        report(
            serde_json::json!({"case":"tiny-exact-holdem-safe-reconstruction","river":river,"compatiblePrivateDeals":oracle.joint.iter().flatten().filter(|w|**w>0.0).count(),"baselineNashConvBb":old_nash,"reconstructedNashConvBb":new_nash,"gadgetNashConvBb":gadget.nash(&rebuilt[0],&rebuilt[1]),"maxProtectedCfvIncreaseBb":max_cfv_increase,"coreNashConvBb":checked.quality.nash_conv_bb,"scope":"two holdings per seat, river check/all-in game; no large-game memory/timing claim"}),
        );
    }
}
