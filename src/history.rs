use crate::build::{Plan, Update, before, compile};
use crate::{BuildError, Revision, Stats};
use std::collections::HashMap;

/// Two clocks: select a version by availability, then search a prefix by event time.
#[derive(Debug)]
pub struct History {
    groups: HashMap<Box<str>, Versions>,
    stats: Stats,
}

#[derive(Debug)]
struct Versions {
    times: Vec<i64>,
    roots: Vec<(i64, u32)>,
    arena: Arena,
    unknown: Vec<u32>,
}

// A zero reference always means an empty subtree. At depth zero (one event)
// a nonzero reference encodes the row position + 1 directly. Otherwise it
// indexes the arena (offset by one). No leaf nodes or per-node allocations.
#[derive(Debug, Default)]
struct Arena(Vec<[u32; 2]>);

impl Arena {
    /// Path-copy only ancestors touched by a batch. Equal-time revisions are
    /// atomic, so a shared ancestor needs at most one new node for the batch.
    fn apply(&mut self, root: u32, lo: u32, hi: u32, batch: &[Update]) -> Result<u32, BuildError> {
        if batch.is_empty() {
            return Ok(root);
        }
        if hi - lo == 1 {
            debug_assert_eq!(batch.len(), 1);
            return Ok(batch[0].target);
        }
        let old = if root == 0 {
            [0; 2]
        } else {
            self.0[root as usize - 1]
        };
        let mid = lo + (hi - lo) / 2;
        let split = batch.partition_point(|u| u.rank < mid);
        let left = self.apply(old[0], lo, mid, &batch[..split])?;
        let right = self.apply(old[1], mid, hi, &batch[split..])?;
        let next = [left, right];
        if next == old {
            return Ok(root);
        }
        if next == [0; 2] {
            return Ok(0);
        }
        let id = u32::try_from(self.0.len())
            .ok()
            .and_then(|n| n.checked_add(1))
            .ok_or(BuildError::TooManyNodes)?;
        self.0.push(next);
        Ok(id)
    }

    /// Return the rank and source position of the last live leaf before end.
    /// Only a subtree crossing end can fail after we enter it. Keep the
    /// closest nonempty subtree entirely to its left as a fallback.
    fn rightmost(
        &self,
        mut root: u32,
        mut lo: u32,
        mut hi: u32,
        end: u32,
    ) -> Option<(usize, usize)> {
        if root == 0 || end <= lo {
            return None;
        }
        let mut fallback = None;
        while hi - lo > 1 {
            let [left, right] = self.0[root as usize - 1];
            let mid = lo + (hi - lo) / 2;
            if end > mid && right != 0 {
                if left != 0 && hi > end {
                    fallback = Some((left, lo, mid));
                }
                root = right;
                lo = mid;
            } else if left != 0 {
                root = left;
                hi = mid;
            } else {
                // This whole range qualifies, so the search cannot fall back twice.
                (root, lo, hi) = fallback?;
            }
        }
        Some((lo as usize, root as usize - 1))
    }

    /// First live rank at or after start. Its time can have multiple live IDs.
    fn successor(&self, root: u32, lo: u32, hi: u32, start: u32) -> Option<usize> {
        if root == 0 || hi <= start {
            return None;
        }
        if hi - lo == 1 {
            return Some(lo as usize);
        }
        let [left, right] = self.0[root as usize - 1];
        let mid = lo + (hi - lo) / 2;
        if start < mid
            && let Some(rank) = self.successor(left, lo, mid, start)
        {
            return Some(rank);
        }
        self.successor(right, mid, hi, start)
    }
}

impl Versions {
    fn last(&self, root: u32, end: usize) -> Option<(usize, usize)> {
        self.arena
            .rightmost(root, 0, self.times.len() as u32, end as u32)
    }

    fn lookup(&self, event_cutoff: i64, known_at: i64) -> Option<usize> {
        let root = before(&self.roots, known_at);
        let end = self.times.partition_point(|&t| t <= event_cutoff);
        self.last(root, end).map(|(_, pos)| pos)
    }

    fn nearest(&self, target: i64, event_cutoff: i64, known_at: i64) -> Option<usize> {
        if target >= event_cutoff {
            return self.lookup(event_cutoff, known_at);
        }
        let root = before(&self.roots, known_at);
        let split = self.times.partition_point(|&t| t <= target);
        let earlier = self.last(root, split);
        if let Some((rank, pos)) = earlier
            && self.times[rank] == target
        {
            return Some(pos);
        }
        let later = self
            .arena
            .successor(root, 0, self.times.len() as u32, split as u32);
        if let Some(rank) = later {
            let t = self.times[rank];
            if t <= event_cutoff
                && earlier.is_none_or(|(i, _)| t.abs_diff(target) <= self.times[i].abs_diff(target))
            {
                // First rank gives the nearest time. Last live ID wins its ties.
                return self
                    .last(root, self.times.partition_point(|&time| time <= t))
                    .map(|(_, pos)| pos);
            }
        }
        earlier.map(|(_, pos)| pos)
    }

    fn build(plan: Plan) -> Result<Self, BuildError> {
        let mut arena = Arena::default();
        let mut roots = Vec::new();
        let mut root = 0;
        for batch in plan.updates.chunk_by(|a, b| a.at == b.at) {
            let next = arena.apply(root, 0, plan.times.len() as u32, batch)?;
            if next != root {
                roots.push((batch[0].at, next));
                root = next;
            }
        }
        Ok(Self {
            times: plan.times,
            roots,
            arena,
            unknown: plan.unknown,
        })
    }
}

impl History {
    pub fn build(rows: &[Revision<'_>]) -> Result<Self, BuildError> {
        let mut stats = Stats::default();
        let groups = compile(
            rows,
            |_, avail| avail,
            |plan| {
                let versions = Versions::build(plan)?;
                stats.entities += 1;
                stats.events += versions.times.len();
                stats.versions += versions.roots.len();
                stats.nodes += versions.arena.0.len();
                stats.unknown += versions.unknown.len();
                Ok(versions)
            },
        )?;
        Ok(Self { groups, stats })
    }

    /// Original row position. Both time bounds are inclusive and independent.
    pub fn lookup(&self, entity: &str, event_cutoff: i64, known_at: i64) -> Option<usize> {
        let versions = self.groups.get(entity)?;
        versions.lookup(event_cutoff, known_at)
    }

    /// Closest visible event to target, subject to both inclusive cutoffs.
    /// Equal distances prefer the later time, then the greatest event ID.
    pub fn nearest(
        &self,
        entity: &str,
        target: i64,
        event_cutoff: i64,
        known_at: i64,
    ) -> Option<usize> {
        self.groups
            .get(entity)?
            .nearest(target, event_cutoff, known_at)
    }

    /// Match (entity, event cutoff, knowledge cutoff) in original probe order.
    /// Regroup large batches to visit nearby versions of the same tree together.
    pub fn lookup_many<'a>(
        &self,
        probes: impl IntoIterator<Item = (&'a str, i64, i64)>,
    ) -> Vec<Option<usize>> {
        let probes = probes.into_iter();
        // Sorting and scattering can dominate small batches and small indexes.
        // Also avoid allocating a Vec per key when few probes share an entity.
        let n = probes.size_hint().0;
        if n < 32_768 || self.stats.events < 16_384 || n / 4 < self.groups.len() {
            return probes
                .map(|(key, event, known)| self.lookup(key, event, known))
                .collect();
        }
        let mut groups: HashMap<&str, Vec<(i64, i64, usize)>> = HashMap::new();
        let mut out = Vec::with_capacity(n);
        for (key, event, known) in probes {
            if self.groups.contains_key(key) {
                groups
                    .entry(key)
                    .or_default()
                    .push((known, event, out.len()));
            }
            out.push(None);
        }
        for (key, mut group) in groups {
            if let Some(versions) = self.groups.get(key) {
                group.sort_unstable_by_key(|p| p.0);
                for (known, event, i) in group {
                    out[i] = versions.lookup(event, known);
                }
            }
        }
        out
    }

    /// Distinct revisions without availability, in original input order.
    pub fn unknown(&self, entity: &str) -> &[u32] {
        self.groups.get(entity).map_or(&[], |g| &g.unknown)
    }

    pub fn stats(&self) -> Stats {
        self.stats
    }
}
