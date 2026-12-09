//! Native-only matched pilot. Both adapters solve the SAME safe gadget.
//! The complete menu compiles the opponent's two conditional responses into
//! macro-actions; it is not an approximate NN leaf or a general CFR-D engine.
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Policy {
    pub check: Vec<f64>,
    pub call: Vec<f64>,
    pub bet: Vec<f64>,
    pub facing_call: Vec<f64>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RetainedPolicy {
    pub check: Vec<f64>,
    pub call: Vec<f64>,
    pub facing_call: Vec<f64>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Problem {
    pub id: String,
    pub game_key: String,
    pub source_strategy_key: String,
    pub board: Vec<u8>,
    pub pot_bb: f64,
    pub rows: usize,
    pub cols: usize,
    pub joint: Vec<f64>,
    pub check_value: Vec<f64>,
    pub called_value: Vec<f64>,
    pub row_mass: Vec<f64>,
    pub take_value: Vec<f64>,
    // Source policy is optional audit evidence, not needed to reconstruct IP.
    // Compact recipes deliberately discard its old bet vector.
    pub blueprint: Option<Policy>,
    pub retained: RetainedPolicy,
    pub baseline_nash_conv_bb: f64,
    pub chance_weight: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Family {
    pub id: String,
    pub game_key: String,
    pub source_strategy_key: String,
    pub source_nash_conv_bb: f64,
    pub preparation_ms: f64,
    pub preparation_peak_bytes: usize,
    pub problems: Vec<Problem>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Method {
    Reconstruction,
    MultiValued,
}
#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Options {
    pub gadget_target_fraction: f64,
    pub full_target_fraction: f64,
    pub max_updates: u32,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            gadget_target_fraction: 0.0001,
            full_target_fraction: 0.005,
            max_updates: 131072,
        }
    }
}
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Quality {
    pub profile_value_bb: f64,
    pub baseline_nash_conv_bb: f64,
    pub nash_conv_bb: f64,
    pub gadget_nash_conv_bb: f64,
    pub positive_cfv_increase_bb: f64,
    pub qualified: bool,
}
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ResultRow {
    pub id: String,
    pub updates: u32,
    pub quality: Quality,
    pub bet: Vec<f64>,
    pub chance_weight: f64,
}

pub fn valid_probabilities(p: &[f64]) -> bool {
    p.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0)
}
impl Problem {
    pub fn validate(&self) {
        assert!(
            (1..=64).contains(&self.rows) && (1..=64).contains(&self.cols),
            "explicit native-pilot support limit, not a public solver cap"
        );
        assert!(self.pot_bb.is_finite() && self.pot_bb > 0.0);
        for v in [&self.joint, &self.check_value, &self.called_value] {
            assert_eq!(v.len(), self.rows * self.cols);
            assert!(v.iter().all(|v| v.is_finite()));
        }
        assert!(self.joint.iter().all(|v| *v >= 0.0));
        assert!((self.joint.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        for v in [&self.retained.check, &self.retained.call] {
            assert_eq!(v.len(), self.rows);
            assert!(valid_probabilities(v));
        }
        for v in [&self.retained.facing_call] {
            assert_eq!(v.len(), self.cols);
            assert!(valid_probabilities(v));
        }
        assert_eq!(self.row_mass.len(), self.rows);
        assert_eq!(self.take_value.len(), self.rows);
        assert!(self.baseline_nash_conv_bb.is_finite() && self.baseline_nash_conv_bb >= 0.0);
        for i in 0..self.rows {
            let actual: f64 = self.joint[i * self.cols..(i + 1) * self.cols].iter().sum();
            assert!((self.row_mass[i] - actual).abs() < 1e-12);
            assert!(self.row_mass[i].is_finite() && self.row_mass[i] >= 0.0);
            assert!(self.take_value[i].is_finite());
        }
        if let Some(source) = &self.blueprint {
            assert_eq!(source.check, self.retained.check);
            assert_eq!(source.call, self.retained.call);
            assert_eq!(source.facing_call, self.retained.facing_call);
            assert_eq!(source.bet.len(), self.cols);
            assert!(valid_probabilities(&source.bet));
            let cfv = self.counterfactual(&source.bet);
            for i in 0..self.rows {
                assert!(
                    (cfv[i] - self.row_mass[i] * self.take_value[i]).abs() < 1e-10 * self.pot_bb
                );
            }
            assert!(
                (self.full_values(source).1 - self.baseline_nash_conv_bb).abs()
                    < 1e-10 * self.pot_bb
            );
        }
        assert!(self.chance_weight.is_finite() && self.chance_weight > 0.0);
    }
    // Counterfactual reach does NOT include the protected player's check reach.
    // Zero-own-reach hands therefore remain protected; zero-card-mass rows stay
    // present but contribute zero. Maximize only AFTER summing hidden cards.
    pub fn counterfactual(&self, bet: &[f64]) -> Vec<f64> {
        (0..self.rows)
            .map(|i| {
                let mut check = 0.0;
                let mut call = 0.0;
                for j in 0..self.cols {
                    let k = i * self.cols + j;
                    check += self.joint[k] * (1.0 - bet[j]) * self.check_value[k];
                    call += self.joint[k] * bet[j] * self.called_value[k];
                }
                check + call.max(0.0)
            })
            .collect()
    }
    pub fn full_values(&self, policy: &Policy) -> (f64, f64) {
        assert!(
            valid_probabilities(&policy.check)
                && valid_probabilities(&policy.call)
                && valid_probabilities(&policy.bet)
                && valid_probabilities(&policy.facing_call)
        );
        let checked = self.counterfactual(&policy.bet);
        let mut br = 0.0;
        let mut profile = 0.0;
        for i in 0..self.rows {
            let mut bet = 0.0;
            for j in 0..self.cols {
                let k = i * self.cols + j;
                let w = self.joint[k];
                bet += w
                    * ((1.0 - policy.facing_call[j]) * self.pot_bb
                        + policy.facing_call[j] * self.called_value[k]);
                profile += w
                    * (policy.check[i]
                        * ((1.0 - policy.bet[j]) * self.check_value[k]
                            + policy.bet[j] * policy.call[i] * self.called_value[k])
                        + (1.0 - policy.check[i])
                            * ((1.0 - policy.facing_call[j]) * self.pot_bb
                                + policy.facing_call[j] * self.called_value[k]));
            }
            br += checked[i].max(bet);
        }
        let mut against_br = 0.0;
        for j in 0..self.cols {
            let (mut check, mut bet, mut fold, mut call) = (0.0, 0.0, 0.0, 0.0);
            for i in 0..self.rows {
                let k = i * self.cols + j;
                let w = self.joint[k];
                check += w * policy.check[i] * self.check_value[k];
                bet += w * policy.check[i] * policy.call[i] * self.called_value[k];
                fold += w * (1.0 - policy.check[i]) * self.pot_bb;
                call += w * (1.0 - policy.check[i]) * self.called_value[k];
            }
            against_br += check.min(bet) + fold.min(call);
        }
        let nash = br - against_br;
        assert!(nash >= -1e-10 * self.pot_bb);
        (profile, nash.max(0.0))
    }
    fn quality(&self, follow: &[f64], call: &[f64], bet: &[f64], options: Options) -> Quality {
        assert!(
            valid_probabilities(follow) && valid_probabilities(call) && valid_probabilities(bet)
        );
        let cfv = self.counterfactual(bet);
        let mut best = 0.0;
        let mut take = 0.0;
        let mut increase = 0.0;
        for i in 0..self.rows {
            let t = self.row_mass[i] * self.take_value[i];
            best += t.max(cfv[i]);
            take += (1.0 - follow[i]) * t;
            increase += (cfv[i] - t).max(0.0);
        }
        let mut against_br = take;
        for j in 0..self.cols {
            let (mut check, mut called) = (0.0, 0.0);
            for i in 0..self.rows {
                let k = i * self.cols + j;
                check += self.joint[k] * follow[i] * self.check_value[k];
                called += self.joint[k] * follow[i] * call[i] * self.called_value[k];
            }
            against_br += check.min(called);
        }
        let gadget = (best - against_br).max(0.0);
        let policy = Policy {
            check: self.retained.check.clone(),
            call: self.retained.call.clone(),
            facing_call: self.retained.facing_call.clone(),
            bet: bet.to_vec(),
        };
        let (profile, nash) = self.full_values(&policy);
        let baseline = self.baseline_nash_conv_bb;
        Quality {
            profile_value_bb: profile,
            baseline_nash_conv_bb: baseline,
            nash_conv_bb: nash,
            gadget_nash_conv_bb: gadget,
            positive_cfv_increase_bb: increase,
            qualified: gadget <= self.pot_bb * options.gadget_target_fraction
                && increase <= self.pot_bb * options.gadget_target_fraction + 1e-12
                && nash <= self.pot_bb * options.full_target_fraction,
        }
    }
}

struct Bank<const N: usize> {
    regret: Vec<[f64; N]>,
    average: Vec<[f64; N]>,
    policy: Vec<[f64; N]>,
}
impl<const N: usize> Bank<N> {
    fn new(rows: usize) -> Self {
        Self {
            regret: vec![[0.0; N]; rows],
            average: vec![[0.0; N]; rows],
            policy: vec![[0.0; N]; rows],
        }
    }
    fn normalize(&mut self) {
        for (r, p) in self.regret.iter().zip(&mut self.policy) {
            let t: f64 = r.iter().map(|x| x.max(0.0)).sum();
            *p = std::array::from_fn(|a| {
                if t > 0.0 {
                    r[a].max(0.0) / t
                } else {
                    1.0 / N as f64
                }
            });
        }
    }
    fn update(&mut self, row: usize, values: [f64; N], own: f64) {
        let p = self.policy[row];
        let v: f64 = p.iter().zip(values).map(|(p, v)| p * v).sum();
        for a in 0..N {
            self.regret[row][a] += values[a] - v;
            self.average[row][a] += own * p[a];
        }
    }
    fn discount(&mut self, t: f64) {
        let k = t * t.sqrt();
        let pos = k / (k + 1.0);
        let avg = (t / (t + 1.0)).powi(2);
        for row in &mut self.regret {
            for r in row {
                *r *= if *r >= 0.0 { pos } else { 0.5 };
            }
        }
        for row in &mut self.average {
            for v in row {
                *v *= avg;
            }
        }
    }
    fn frozen(&self) -> Vec<[f64; N]> {
        self.average
            .iter()
            .map(|a| {
                let t: f64 = a.iter().sum();
                std::array::from_fn(|i| if t > 0.0 { a[i] / t } else { 1.0 / N as f64 })
            })
            .collect()
    }
}

struct Structured {
    root: Bank<2>,
    response: Bank<2>,
    ip: Bank<2>,
}
impl Structured {
    fn new(p: &Problem) -> Self {
        Self {
            root: Bank::new(p.rows),
            response: Bank::new(p.rows),
            ip: Bank::new(p.cols),
        }
    }
    fn step(&mut self, p: &Problem, t: f64) {
        self.root.normalize();
        self.response.normalize();
        self.ip.normalize();
        for i in 0..p.rows {
            let (mut check, mut called) = (0.0, 0.0);
            for j in 0..p.cols {
                let k = i * p.cols + j;
                let b = self.ip.policy[j][1];
                check += p.joint[k] * (1.0 - b) * p.check_value[k];
                called += p.joint[k] * b * p.called_value[k];
            }
            let follow = self.root.policy[i][1];
            let c = self.response.policy[i][1];
            self.response.update(i, [0.0, called], follow);
            self.root.update(
                i,
                [p.row_mass[i] * p.take_value[i], check + c * called],
                1.0,
            );
        }
        self.root.normalize();
        self.response.normalize();
        for j in 0..p.cols {
            let (mut check, mut called) = (0.0, 0.0);
            for i in 0..p.rows {
                let k = i * p.cols + j;
                let follow = self.root.policy[i][1];
                check += p.joint[k] * follow * p.check_value[k];
                called += p.joint[k] * follow * self.response.policy[i][1] * p.called_value[k];
            }
            self.ip.update(j, [-check, -called], 1.0);
        }
        self.root.discount(t);
        self.response.discount(t);
        self.ip.discount(t);
    }
    fn frozen(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        (
            self.root.frozen().iter().map(|p| p[1]).collect(),
            self.response.frozen().iter().map(|p| p[1]).collect(),
            self.ip.frozen().iter().map(|p| p[1]).collect(),
        )
    }
}
struct MultiValued {
    plans: Bank<3>,
    ip: Bank<2>,
}
impl MultiValued {
    fn new(p: &Problem) -> Self {
        Self {
            plans: Bank::new(p.rows),
            ip: Bank::new(p.cols),
        }
    }
    fn step(&mut self, p: &Problem, t: f64) {
        self.plans.normalize();
        self.ip.normalize();
        for i in 0..p.rows {
            let (mut check, mut called) = (0.0, 0.0);
            for j in 0..p.cols {
                let k = i * p.cols + j;
                let b = self.ip.policy[j][1];
                check += p.joint[k] * (1.0 - b) * p.check_value[k];
                called += p.joint[k] * b * p.called_value[k];
            }
            // Complete continuation menu: Take, Follow/Fold, Follow/Call. In
            // this explicitly all-in river game these exhaust all responses.
            self.plans.update(
                i,
                [p.row_mass[i] * p.take_value[i], check, check + called],
                1.0,
            );
        }
        self.plans.normalize();
        for j in 0..p.cols {
            let (mut check, mut called) = (0.0, 0.0);
            for i in 0..p.rows {
                let k = i * p.cols + j;
                let s = self.plans.policy[i];
                check += p.joint[k] * (s[1] + s[2]) * p.check_value[k];
                called += p.joint[k] * s[2] * p.called_value[k];
            }
            self.ip.update(j, [-check, -called], 1.0);
        }
        self.plans.discount(t);
        self.ip.discount(t);
    }
    fn frozen(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let plan = self.plans.frozen();
        let follow = plan.iter().map(|p| p[1] + p[2]).collect();
        let call = plan
            .iter()
            .map(|p| {
                if p[1] + p[2] > 0.0 {
                    p[2] / (p[1] + p[2])
                } else {
                    0.5
                }
            })
            .collect();
        (
            follow,
            call,
            self.ip.frozen().iter().map(|p| p[1]).collect(),
        )
    }
}

pub fn solve(p: &Problem, method: Method, options: Options) -> ResultRow {
    // Separate stack variants avoid constructing/retaining the other adapter.
    fn run(
        p: &Problem,
        options: Options,
        mut step: impl FnMut(u32, bool) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)>,
    ) -> ResultRow {
        let mut last = None;
        for t in 1..=options.max_updates {
            let check = t == options.max_updates || t >= 16 && t.is_power_of_two();
            if let Some((follow, call, bet)) = step(t, check) {
                let quality = p.quality(&follow, &call, &bet, options);
                let qualified = quality.qualified;
                last = Some(ResultRow {
                    id: p.id.clone(),
                    updates: t,
                    quality,
                    bet,
                    chance_weight: p.chance_weight,
                });
                if qualified {
                    break;
                }
            }
        }
        last.expect("a final complete-game check is mandatory")
    }
    match method {
        Method::Reconstruction => {
            let mut s = Structured::new(p);
            run(p, options, |t, check| {
                s.step(p, t as f64);
                check.then(|| s.frozen())
            })
        }
        Method::MultiValued => {
            let mut s = MultiValued::new(p);
            run(p, options, |t, check| {
                s.step(p, t as f64);
                check.then(|| s.frozen())
            })
        }
    }
}
