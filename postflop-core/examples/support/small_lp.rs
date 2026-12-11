//! Bounded native-pilot LP: maximize c.x with A.x <= b, x >= 0.
//! Two-phase slack/artificial-variable tableau, deterministic Bland pivots.
//! No foreign solver code or dependencies. Every answer is checked against
//! the original primal/dual inequalities, not only tableau reduced costs.
const EPS: f64 = 1e-11;
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Failure {
    Budget,
    Infeasible,
    Unbounded,
    Numerical,
}
#[derive(Debug)]
pub struct Solution {
    pub primal: Vec<f64>,
    pub dual: Vec<f64>,
    pub value: f64,
    pub pivots: usize,
}
struct Tableau {
    d: Vec<Vec<f64>>,
    basis: Vec<usize>,
    basic: Vec<bool>,
    artificial: Vec<bool>,
    pivots: usize,
}
impl Tableau {
    fn pivot(&mut self, row: usize, col: usize) -> Result<(), Failure> {
        if self.pivots >= 10_000 {
            return Err(Failure::Budget);
        }
        self.pivots += 1;
        let divisor = self.d[row][col];
        if !divisor.is_finite() || divisor.abs() <= EPS {
            return Err(Failure::Numerical);
        }
        for x in &mut self.d[row] {
            *x /= divisor;
        }
        self.d[row][col] = 1.0;
        for i in 0..self.d.len() {
            if i != row {
                let factor = self.d[i][col];
                if factor != 0.0 {
                    for j in 0..self.d[i].len() {
                        self.d[i][j] -= factor * self.d[row][j];
                    }
                }
                self.d[i][col] = 0.0;
            }
        }
        self.basic[self.basis[row]] = false;
        self.basis[row] = col;
        self.basic[col] = true;
        Ok(())
    }
    fn run(&mut self, phase_one: bool) -> Result<(), Failure> {
        let obj = self.basis.len();
        let rhs = self.basic.len();
        loop {
            let Some(col) = (0..rhs).find(|j| {
                !self.basic[*j] && (phase_one || !self.artificial[*j]) && self.d[obj][*j] < -EPS
            }) else {
                return Ok(());
            };
            let row = (0..obj)
                .filter(|i| self.d[*i][col] > EPS)
                .min_by(|i, j| {
                    let a = self.d[*i][rhs] / self.d[*i][col];
                    let b = self.d[*j][rhs] / self.d[*j][col];
                    if (a - b).abs() > EPS {
                        a.total_cmp(&b)
                    } else {
                        self.basis[*i].cmp(&self.basis[*j])
                    }
                })
                .ok_or(Failure::Unbounded)?;
            self.pivot(row, col)?;
        }
    }
}
pub fn solve(a: &[Vec<f64>], b: &[f64], c: &[f64]) -> Result<Solution, Failure> {
    let m = b.len();
    let n = c.len();
    if m == 0 || n == 0 || m > 256 || n > 384 || a.len() != m || a.iter().any(|r| r.len() != n) {
        return Err(Failure::Budget);
    }
    if a.iter().flatten().chain(b).chain(c).any(|v| !v.is_finite()) {
        return Err(Failure::Numerical);
    }
    let neg = b.iter().filter(|x| **x < 0.0).count();
    let cols = n + m + neg;
    let mut t = Tableau {
        d: vec![vec![0.0; cols + 1]; m + 1],
        basis: vec![0; m],
        basic: vec![false; cols],
        artificial: vec![false; cols],
        pivots: 0,
    };
    let mut next = n + m;
    for i in 0..m {
        let sign = if b[i] < 0.0 { -1.0 } else { 1.0 };
        for j in 0..n {
            t.d[i][j] = sign * a[i][j];
        }
        t.d[i][n + i] = sign;
        t.d[i][cols] = sign * b[i];
        let basis = if sign < 0.0 {
            let k = next;
            next += 1;
            t.d[i][k] = 1.0;
            t.artificial[k] = true;
            k
        } else {
            n + i
        };
        t.basis[i] = basis;
        t.basic[basis] = true;
    }
    if neg > 0 {
        for j in 0..cols {
            if t.artificial[j] {
                t.d[m][j] = 1.0;
            }
        }
        for i in 0..m {
            if t.artificial[t.basis[i]] {
                for j in 0..=cols {
                    t.d[m][j] -= t.d[i][j];
                }
            }
        }
        t.run(true)?;
        if t.d[m][cols] < -1e-8 {
            return Err(Failure::Infeasible);
        }
        for i in 0..m {
            if t.artificial[t.basis[i]] {
                if let Some(j) =
                    (0..cols).find(|j| !t.artificial[*j] && !t.basic[*j] && t.d[i][*j].abs() > EPS)
                {
                    t.pivot(i, j)?;
                } else if t.d[i][cols].abs() > 1e-8 {
                    return Err(Failure::Infeasible);
                }
            }
        }
    }
    t.d[m].fill(0.0);
    for j in 0..n {
        t.d[m][j] = -c[j];
    }
    for i in 0..m {
        let cost = if t.basis[i] < n { c[t.basis[i]] } else { 0.0 };
        if cost != 0.0 {
            for j in 0..=cols {
                t.d[m][j] += cost * t.d[i][j];
            }
        }
    }
    t.run(false)?;
    let mut x = vec![0.0; n];
    for i in 0..m {
        if t.basis[i] < n {
            x[t.basis[i]] = t.d[i][cols];
        }
    }
    let y: Vec<_> = (0..m).map(|i| t.d[m][n + i]).collect();
    let value: f64 = x.iter().zip(c).map(|(x, c)| x * c).sum();
    let dual_value: f64 = y.iter().zip(b).map(|(y, b)| y * b).sum();
    let finite = x.iter().chain(&y).all(|v| v.is_finite() && *v >= -1e-8);
    let primal_ok = (0..m).all(|i| {
        a[i].iter().zip(&x).map(|(a, x)| a * x).sum::<f64>() <= b[i] + 1e-8 * (1.0 + b[i].abs())
    });
    let dual_ok = (0..n)
        .all(|j| (0..m).map(|i| a[i][j] * y[i]).sum::<f64>() >= c[j] - 1e-8 * (1.0 + c[j].abs()));
    if !finite || !primal_ok || !dual_ok || (value - dual_value).abs() > 1e-7 * (1.0 + value.abs())
    {
        return Err(Failure::Numerical);
    }
    Ok(Solution {
        primal: x,
        dual: y,
        value,
        pivots: t.pivots,
    })
}
