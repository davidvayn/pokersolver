//! Compile card marginal additions once per board. Slots are either zero,
//! an opponent reach, or a sum of earlier slots. Keep the original addition
//! order even for cards shared by many holdings.
use super::Hands;

struct Row {
    own: u8,
    same: u8,
    all: [u8; 2],
    start: u8,
    lower: [u8; 2],
    tied: [u8; 2],
    tie: u8,
}

pub(super) struct Indexed {
    rows: Box<[Row]>,
    sums: Box<[[u8; 2]]>,
    mass_sums: u8,
    blocked: [u64; 2],
}

struct Builder {
    width: usize,
    sums: Vec<[u8; 2]>,
    previous: [(u8, u8); 256],
}
impl Builder {
    fn cards(&mut self, slots: &mut [u8; 52], h: super::Ranked) -> Option<()> {
        for c in h.combo.cards() {
            let slot = &mut slots[c as usize];
            *slot = self.add(*slot, (h.id() + 1) as u8)?;
        }
        Some(())
    }
    fn add(&mut self, a: u8, b: u8) -> Option<u8> {
        if a == 0 {
            return Some(b);
        }
        // Lower and tied sums often repeat a canonical card prefix.
        let (rhs, slot) = self.previous[a as usize];
        if rhs == b {
            return Some(slot);
        }
        self.sums.push([a, b]);
        let next = (self.width + self.sums.len()).try_into().ok()?;
        self.previous[a as usize] = (b, next);
        Some(next)
    }
}

impl Indexed {
    pub(super) fn compile(h: &Hands, p: usize) -> Option<Box<Self>> {
        let q = 1 - p;
        let width = h.combos[q].len();
        if width > 127 || h.combos[p].len() > 255 || h.narrow[p].is_some() {
            return None;
        }
        let mut b = Builder {
            width,
            sums: Vec::new(),
            previous: [(0, 0); 256],
        };
        let mut all = [0; 52];
        let mut blocked = [0; 2];
        for (j, c) in h.combos[q].iter().enumerate() {
            if h.valid[q][j] {
                for card in c.cards() {
                    let slot = &mut all[card as usize];
                    *slot = b.add(*slot, (j + 1) as u8)?;
                }
            } else {
                blocked[j / 64] |= 1u64 << (j % 64);
            }
        }
        let mass_sums = b.sums.len() as u8;
        let mut rows = Vec::with_capacity(h.sorted[p].len());
        let mut lower = [0; 52];
        let mut cursor = 0;
        let mut own = 0;
        for group in &h.groups[p] {
            let start = group.lower_end as usize;
            for hand in &h.sorted[q][cursor..start] {
                b.cards(&mut lower, *hand)?;
            }
            cursor = start;
            let mut tied = [0; 52];
            let mut tie = 0;
            for hand in &h.sorted[q][start..group.tie_end as usize] {
                tie = b.add(tie, (hand.id() + 1) as u8)?;
                b.cards(&mut tied, *hand)?;
            }
            for hand in &h.sorted[p][own..group.own_end as usize] {
                let i = hand.id();
                let cards = hand.combo.cards();
                rows.push(Row {
                    own: i as u8,
                    same: h.same[p][i].map_or(0, |j| (j + 1) as u8),
                    all: cards.map(|c| all[c as usize]),
                    start: cursor as u8,
                    lower: cards.map(|c| lower[c as usize]),
                    tied: cards.map(|c| tied[c as usize]),
                    tie,
                });
            }
            own = group.own_end as usize;
        }
        // The base hand data uses at most 16 of the 32 bytes per row.
        // Each direction may also use part of the board metadata allowance.
        if size_of::<Self>() + size_of_val(rows.as_slice()) + size_of_val(b.sums.as_slice())
            > 16 * h.combos[p].len() + 256
        {
            return None;
        }
        Some(Box::new(Self {
            rows: rows.into_boxed_slice(),
            sums: b.sums.into_boxed_slice(),
            mass_sums,
            blocked,
        }))
    }

    #[inline]
    fn totals(&self, valid: &[bool], reach: &[f64]) -> (f64, f64) {
        let full = match reach.len() {
            32 => <&[f64; 32]>::try_from(reach).unwrap().iter().sum::<f64>(),
            64 => <&[f64; 64]>::try_from(reach).unwrap().iter().sum::<f64>(),
            _ => reach.iter().sum::<f64>(),
        };
        // Chance traversal normally zeros board-blocked hands. In that case
        // both thresholds share the same canonical sum. A supplied nonzero
        // blocked weight still affects only the direct-payoff threshold.
        for (word, mut blocked) in self.blocked.into_iter().enumerate() {
            while blocked != 0 {
                let j = word * 64 + blocked.trailing_zeros() as usize;
                if reach[j] != 0.0 {
                    let total = reach
                        .iter()
                        .zip(valid)
                        .filter(|(_, &live)| live)
                        .fold(0.0, |sum, (&weight, _)| sum + weight);
                    return (total, full);
                }
                blocked &= blocked - 1;
            }
        }
        (full, full)
    }

    // A fold needs only the initial card totals, before any rank prefixes.
    // Use the same compiled slots and cancellation fallback as the showdown.
    pub(super) fn fold(
        &self,
        h: &Hands,
        p: usize,
        reach: &[f64],
        payoff: f64,
        out: &mut [f64],
        masses: &mut [f64],
    ) {
        masses.fill(0.0);
        let (total, _) = self.totals(&h.valid[1 - p], reach);
        if total == 0.0 {
            return;
        }
        let mut w = [0.; 256];
        Self::fill_slots(reach, &self.sums[..self.mass_sums as usize], &mut w);
        for row in &self.rows {
            let i = row.own as usize;
            let [a, b] = row.all;
            let m = total - w[a as usize] - w[b as usize] + w[row.same as usize];
            masses[i] = if m <= total * 1e-4 {
                h.direct_mass(p, i, reach)
            } else {
                m
            };
        }
        if masses.iter().any(|&m| m != 0.) {
            for (v, &m) in out.iter_mut().zip(masses.iter()) {
                *v = m * payoff;
            }
        }
    }

    #[inline]
    fn fill_slots(reach: &[f64], sums: &[[u8; 2]], w: &mut [f64; 256]) {
        let start = reach.len() + 1;
        w[1..start].copy_from_slice(reach);
        for (k, &[a, b]) in sums.iter().enumerate() {
            w[start + k] = w[a as usize] + w[b as usize];
        }
    }

    pub(super) fn values(
        &self,
        h: &Hands,
        p: usize,
        reach: &[f64],
        pay: [f64; 3],
        out: &mut [f64],
        masses: &mut [f64],
    ) {
        let q = 1 - p;
        let (total, full) = self.totals(&h.valid[q], reach);
        if total == 0.0 {
            return;
        }
        let mut w = [0.; 256];
        Self::fill_slots(reach, &self.sums, &mut w);
        let mut prefix = [0.0; 128];
        for (k, hand) in h.sorted[q].iter().enumerate() {
            prefix[k + 1] = prefix[k] + w[hand.id() + 1];
        }
        // The direct-payoff threshold uses the full input, including any
        // board-blocked weights. The mass threshold uses only valid hands.
        let small = full * 1e-4;
        masses.fill(0.0);
        for row in &self.rows {
            let i = row.own as usize;
            let same = w[row.same as usize];
            let remove = |mass: f64, [a, b]: [u8; 2], same: f64| {
                (mass - w[a as usize] - w[b as usize] + same).max(0.0)
            };
            let mut m = remove(total, row.all, same);
            if m <= total * 1e-4 {
                m = h.direct_mass(p, i, reach)
            }
            masses[i] = m;
            out[i] = if m > 0.0 && m <= small {
                h.direct_value(p, i, reach, pay)
            } else {
                m * pay[0]
                    + remove(prefix[row.start as usize], row.lower, 0.0) * (pay[2] - pay[0])
                    + remove(w[row.tie as usize], row.tied, same) * (pay[1] - pay[0])
            };
        }
        if masses.iter().all(|&m| m == 0.0) {
            out.fill(0.0);
        }
    }
}
