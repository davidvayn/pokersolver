//! Bounded native-pilot LP: maximize c.x with A.x <= b, x >= 0.
//! Two-phase slack/artificial-variable tableau, deterministic Bland pivots.
//! No foreign solver code or dependencies. Every answer is checked against
//! the original primal/dual inequalities, not only tableau reduced costs.
use std::mem::size_of;

const EPS: f64 = 1e-11;
const MAX_ROWS: usize = 256;
const MAX_COLUMNS: usize = 384;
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

/// A phase-I basis shared by LPs with identical flow constraints. The
/// remaining rows have zero RHS and zero coefficients in the leading
/// columns. They cannot leave the basis, affect a ratio test, or change
/// during these pivots. Stop *before* the first payoff-dependent column.
/// This preserves the original Bland path even for degenerate optima.
pub struct Basis {
    initial: Tableau,
    work: Tableau,
    fixed: Vec<Vec<f64>>,
    rhs: Vec<f64>,
    columns: usize,
    leading: usize,
}

impl Basis {
    pub fn new(
        a: &[Vec<f64>],
        b: &[f64],
        c: &[f64],
        first: usize,
        leading: usize,
        available: usize,
    ) -> Option<Self> {
        check_input(a, b, c).ok()?;
        if first >= b.len()
            || leading == 0
            || leading > c.len()
            || !b[..first].iter().any(|v| *v < 0.0)
            || b[first..].iter().any(|v| *v != 0.0)
            || a[first..]
                .iter()
                .any(|row| row[..leading].iter().any(|v| *v != 0.0))
        {
            return None;
        }
        // Skip oversized templates before allocating either dense tableau.
        // Admission also checks the allocated capacities against the cache.
        let width = c.len() + b.len() + b.iter().filter(|&&v| v < 0.0).count() + 1;
        if 2 * (b.len() + 1) * width * size_of::<f64>() > available {
            return None;
        }
        let mut initial = initialize(a, b, c);
        initial.run(true, leading).ok()?;
        if initial.pivots == 0 {
            return None;
        }
        Some(Self {
            work: initial.clone(),
            initial,
            fixed: a[..first].to_vec(),
            rhs: b.to_vec(),
            columns: c.len(),
            leading,
        })
    }

    pub fn heap_bytes(&self) -> usize {
        fn matrix(rows: &Vec<Vec<f64>>) -> usize {
            rows.capacity() * std::mem::size_of::<Vec<f64>>()
                + rows
                    .iter()
                    .map(|v| v.capacity() * size_of::<f64>())
                    .sum::<usize>()
        }
        matrix(&self.fixed)
            + self.rhs.capacity() * size_of::<f64>()
            + [&self.work, &self.initial]
                .into_iter()
                .map(|t| {
                    matrix(&t.d)
                        + t.basic.capacity()
                        + t.artificial.capacity()
                        + t.basis.capacity() * size_of::<usize>()
                })
                .sum::<usize>()
    }

    pub fn pivots(&self) -> usize {
        self.initial.pivots
    }

    pub fn try_solve(&mut self, a: &[Vec<f64>], b: &[f64], c: &[f64]) -> Result<Solution, Failure> {
        check_input(a, b, c)?;
        let first = self.fixed.len();
        if c.len() != self.columns
            || b != self.rhs
            || a[..first] != self.fixed
            || a[first..]
                .iter()
                .any(|row| row[..self.leading].iter().any(|v| *v != 0.0))
        {
            return Err(Failure::Numerical);
        }
        let t = &mut self.work;
        t.basic.copy_from_slice(&self.initial.basic);
        t.basis.copy_from_slice(&self.initial.basis);
        // Charge the prefix against the same pivot limit as a cold solve.
        t.pivots = self.initial.pivots;
        for (row, src) in t.d.iter_mut().zip(&self.initial.d) {
            row.copy_from_slice(src);
        }
        for (row, src) in t.d[first..].iter_mut().zip(&a[first..]) {
            row[..self.columns].copy_from_slice(src);
        }
        let mut result = finish(t, a, b, c, true)?;
        result.pivots -= self.initial.pivots;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prefix_preserves_bland_solution_and_rejects_changed_constraints() {
        let mut a = vec![
            vec![-1.0, 0.0, 0.0],
            vec![1.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0],
            vec![0.0, 1.0, -1.0],
        ];
        let b = [-1.0, 2.0, 1.0, 0.0];
        let c = [1.0, 1.0, 0.0];
        assert!(Basis::new(&a, &b, &c, 3, 1, 0).is_none());
        let mut basis = Basis::new(&a, &b, &c, 3, 1, 4096).unwrap();
        assert_eq!(basis.pivots(), 1);
        for coefficient in [2.0, 0.01, 0.0, 3.0] {
            a[3][1] = coefficient;
            let cold = solve(&a, &b, &c);
            let warm = basis.try_solve(&a, &b, &c);
            if coefficient == 0.0 {
                assert_eq!(warm.unwrap_err(), Failure::Unbounded);
                assert_eq!(cold.unwrap_err(), Failure::Unbounded);
            } else {
                let (warm, cold) = (warm.unwrap(), cold.unwrap());
                assert_eq!(warm.primal, cold.primal);
                assert_eq!(warm.dual, cold.dual);
                assert_eq!(warm.value, cold.value);
                assert_eq!(warm.pivots + basis.pivots(), cold.pivots);
            }
        }
        assert!(basis.try_solve(&a, &[-1.0, 3.0, 1.0, 0.0], &c).is_err());
        assert!(basis.try_solve(&a[..1], &b[..1], &c).is_err());
        a[3][0] = 0.5;
        assert!(basis.try_solve(&a, &b, &c).is_err());
        a[3][0] = 0.0;
        a[0][0] = -2.0;
        assert!(basis.try_solve(&a, &b, &c).is_err());
    }
}

#[derive(Clone)]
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
        // Borrow the pivot separately so elimination can stream through
        // disjoint slices without aliasing or changing arithmetic order.
        let (before, rest) = self.d.split_at_mut(row);
        let (pivot, after) = rest.split_first_mut().unwrap();
        for target in before.iter_mut().chain(after) {
            let factor = target[col];
            if factor != 0.0 {
                for (cell, source) in target.iter_mut().zip(pivot.iter()) {
                    *cell -= factor * source;
                }
            }
            target[col] = 0.0;
        }
        self.basic[self.basis[row]] = false;
        self.basis[row] = col;
        self.basic[col] = true;
        Ok(())
    }
    fn run(&mut self, phase_one: bool, limit: usize) -> Result<(), Failure> {
        let obj = self.basis.len();
        let rhs = self.basic.len();
        loop {
            let Some(col) = (0..rhs).find(|j| {
                !self.basic[*j] && (phase_one || !self.artificial[*j]) && self.d[obj][*j] < -EPS
            }) else {
                return Ok(());
            };
            if col >= limit {
                return Ok(());
            }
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
    check_input(a, b, c)?;
    let mut t = initialize(a, b, c);
    finish(&mut t, a, b, c, b.iter().any(|v| *v < 0.))
}

fn check_input(a: &[Vec<f64>], b: &[f64], c: &[f64]) -> Result<(), Failure> {
    let m = b.len();
    let n = c.len();
    if m == 0
        || n == 0
        || m > MAX_ROWS
        || n > MAX_COLUMNS
        || a.len() != m
        || a.iter().any(|r| r.len() != n)
    {
        return Err(Failure::Budget);
    }
    if a.iter().flatten().chain(b).chain(c).any(|v| !v.is_finite()) {
        return Err(Failure::Numerical);
    }
    Ok(())
}

fn initialize(a: &[Vec<f64>], b: &[f64], c: &[f64]) -> Tableau {
    let m = b.len();
    let n = c.len();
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
    }
    t
}
fn finish(
    t: &mut Tableau,
    a: &[Vec<f64>],
    b: &[f64],
    c: &[f64],
    phase_one: bool,
) -> Result<Solution, Failure> {
    let m = b.len();
    let n = c.len();
    let cols = t.basic.len();
    if phase_one {
        t.run(true, usize::MAX)?;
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
    t.run(false, usize::MAX)?;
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
    let primal_ok = (0..b.len()).all(|i| {
        a[i].iter().zip(&x).map(|(a, x)| a * x).sum::<f64>() <= b[i] + 1e-8 * (1.0 + b[i].abs())
    });
    let dual_ok = (0..c.len()).all(|j| {
        (0..b.len()).map(|i| a[i][j] * y[i]).sum::<f64>() >= c[j] - 1e-8 * (1.0 + c[j].abs())
    });
    if !finite
        || !value.is_finite()
        || !dual_value.is_finite()
        || !primal_ok
        || !dual_ok
        || (value - dual_value).abs() > 1e-7 * (1.0 + value.abs())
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
