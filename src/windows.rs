//! Offline range aggregates over a revision history.
use crate::build::{Plan, for_each_group, position};
use crate::{BuildError, Revision};
use std::collections::HashMap;
use std::fmt;
use std::ops::{AddAssign, Sub};

/// A closed event interval evaluated at an independent publication cutoff.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window<'a> {
    pub entity: &'a str,
    pub event_start: i64,
    pub event_cutoff: i64,
    pub known_at: i64,
}

/// Count of live events, count of non-null values and their exact sum.
/// A sum is absent precisely when no non-null value contributes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WindowStats {
    pub count: u32,
    pub valid: u32,
    pub sum: Option<i128>,
}

/// Errors refer to the original zero-based input or query position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowError {
    Source(BuildError),
    Reversed { query: usize },
}

impl fmt::Display for WindowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Source(e) => e.fmt(f),
            Self::Reversed { query } => {
                write!(f, "event_start exceeds event_cutoff at query {query}")
            }
        }
    }
}

impl std::error::Error for WindowError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Source(e) => Some(e),
            Self::Reversed { .. } => None,
        }
    }
}

/// Signed because a correction can remove a value, an event, or both.
/// At most u32::MAX events contribute i64 values, even at the tree root.
#[derive(Clone, Copy, Default)]
struct Totals {
    count: i64,
    valid: i64,
    sum: i128,
}

impl Totals {
    fn at(rows: &[Revision<'_>], target: u32) -> Self {
        let Some(i) = position(target) else {
            return Self::default();
        };
        let value = rows[i].value;
        Self {
            count: 1,
            valid: i64::from(value.is_some()),
            sum: i128::from(value.unwrap_or_default()),
        }
    }

    fn finish(self) -> WindowStats {
        WindowStats {
            count: self.count as u32,
            valid: self.valid as u32,
            sum: (self.valid != 0).then_some(self.sum),
        }
    }
}

impl AddAssign for Totals {
    fn add_assign(&mut self, rhs: Self) {
        self.count += rhs.count;
        self.valid += rhs.valid;
        self.sum += rhs.sum;
    }
}

impl Sub for Totals {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self {
            count: self.count - rhs.count,
            valid: self.valid - rhs.valid,
            sum: self.sum - rhs.sum,
        }
    }
}

/// Zero-based Fenwick tree. Cell i covers ranks [i & (i + 1), i].
struct Fenwick(Vec<Totals>);

impl Fenwick {
    fn add(&mut self, mut rank: usize, delta: Totals) {
        while rank < self.0.len() {
            self.0[rank] += delta;
            rank |= rank + 1;
        }
    }

    fn prefix(&self, mut end: usize) -> Totals {
        let mut result = Totals::default();
        while end > 0 {
            result += self.0[end - 1];
            end &= end - 1;
        }
        result
    }
}

fn sweep(
    rows: &[Revision<'_>],
    plan: Plan,
    windows: &[Window<'_>],
    order: &mut [usize],
    results: &mut [WindowStats],
) {
    order.sort_unstable_by_key(|&i| windows[i].known_at);
    let mut tree = Fenwick(vec![Totals::default(); plan.times.len()]);
    let mut current = vec![0; plan.times.len()];
    let mut updates = plan.updates.iter().peekable();
    for &i in order.iter() {
        let window = windows[i];
        while let Some(u) = updates.next_if(|u| u.at <= window.known_at) {
            let rank = u.rank as usize;
            let old = std::mem::replace(&mut current[rank], u.target);
            tree.add(rank, Totals::at(rows, u.target) - Totals::at(rows, old));
        }
        let lo = plan.times.partition_point(|&t| t < window.event_start);
        let hi = plan.times.partition_point(|&t| t <= window.event_cutoff);
        results[i] = (tree.prefix(hi) - tree.prefix(lo)).finish();
    }
}

/// Answer unsorted windows in input order without generating event/query pairs.
///
/// Both endpoints and the knowledge cutoff are inclusive. For each event,
/// only its highest released revision counts. Tombstones suppress the event.
/// Unknown availability never qualifies. All rows are validated, even if the
/// query batch is empty. A reversed window is an error.
pub fn aggregate_windows(
    rows: &[Revision<'_>],
    windows: &[Window<'_>],
) -> Result<Vec<WindowStats>, WindowError> {
    let mut groups: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, window) in windows.iter().enumerate() {
        if window.event_start > window.event_cutoff {
            return Err(WindowError::Reversed { query: i });
        }
        groups.entry(window.entity).or_default().push(i);
    }
    let mut results = vec![WindowStats::default(); windows.len()];
    for_each_group(
        rows,
        |_, at| at,
        |entity, plan| {
            if let Some(order) = groups.get_mut(entity) {
                sweep(rows, plan, windows, order, &mut results);
            }
            Ok(())
        },
    )
    .map_err(WindowError::Source)?;
    Ok(results)
}
