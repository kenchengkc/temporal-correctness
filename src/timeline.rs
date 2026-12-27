use crate::build::{before, compile, position};
use crate::{BuildError, Revision, Stats};
use std::collections::{BTreeMap, HashMap};

/// One clock: both timestamps must be <= the probe. Stores only changes
/// to the winning row, including transitions to no match.
#[derive(Debug)]
pub struct Timeline {
    groups: HashMap<Box<str>, Steps>,
    stats: Stats,
}

#[derive(Debug)]
struct Steps {
    changes: Vec<(i64, u32)>,
    unknown: Vec<u32>,
}

impl Timeline {
    pub fn build(rows: &[Revision<'_>]) -> Result<Self, BuildError> {
        let mut stats = Stats::default();
        let groups = compile(rows, i64::max, |plan| {
            let mut active = BTreeMap::new();
            let mut changes = Vec::new();
            let mut previous = 0;
            for batch in plan.updates.chunk_by(|a, b| a.at == b.at) {
                for u in batch {
                    if u.target == 0 {
                        active.remove(&u.rank);
                    } else {
                        active.insert(u.rank, u.target);
                    }
                }
                let winner = active.last_key_value().map_or(0, |(_, &target)| target);
                if winner != previous {
                    changes.push((batch[0].at, winner));
                    previous = winner;
                }
            }
            stats.entities += 1;
            stats.versions += changes.len();
            stats.events += plan.times.len();
            stats.unknown += plan.unknown.len();
            Ok(Steps {
                changes,
                unknown: plan.unknown,
            })
        })?;
        Ok(Self { groups, stats })
    }

    /// Position of the latest live row in the original input, if any.
    pub fn lookup(&self, entity: &str, cutoff: i64) -> Option<usize> {
        position(before(&self.groups.get(entity)?.changes, cutoff))
    }

    /// Change points in increasing time order. None explicitly clears a match.
    pub fn changes(&self, entity: &str) -> impl Iterator<Item = (i64, Option<usize>)> + '_ {
        self.groups
            .get(entity)
            .into_iter()
            .flat_map(|s| &s.changes)
            .map(|&(at, target)| (at, position(target)))
    }

    /// Distinct revisions without availability, in original input order.
    pub fn unknown(&self, entity: &str) -> &[u32] {
        self.groups.get(entity).map_or(&[], |g| &g.unknown)
    }

    pub fn stats(&self) -> Stats {
        self.stats
    }
}
