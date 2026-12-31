//! Audit a claimed match when each revision's release time is known only within bounds.

use crate::{BuildError, TimedRevision, build};
use std::collections::HashMap;

/// Inclusive range of possible first usable ticks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Interval {
    pub earliest: i64,
    pub latest: i64,
}

/// One revision whose release tick may lie anywhere inside its interval.
pub type BoundedRevision<'a> = TimedRevision<'a, Interval>;

/// The event and revision used by one decision. None asserts that no row matched.
#[derive(Debug, Clone, Copy)]
pub struct Claim<'a> {
    pub entity: &'a str,
    pub event_cutoff: i64,
    pub known_at: i64,
    pub used: Option<(&'a str, u64)>,
}

/// Agreement with all, some, or none of the allowed release schedules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Certain,
    Ambiguous,
    Impossible,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Assessment {
    pub status: Status,
    /// Number of distinct live source identities that can win, excluding no match.
    pub possible_rows: usize,
    pub no_match_possible: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Source(BuildError),
    Reversed { row: usize },
    EmptyId { claim: usize },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Source(e) => e.fmt(f),
            Self::Reversed { row } => write!(f, "earliest exceeds latest at row {row}"),
            Self::EmptyId { claim } => write!(f, "empty entity or event ID at claim {claim}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Source(e) => Some(e),
            _ => None,
        }
    }
}

/// The latest event that cannot disappear blocks every older event.
/// If there is no such event, this whole range can be absent.
#[derive(Clone, Copy, Default)]
struct Summary {
    barrier: Option<usize>,
    rows: usize,
}

impl Summary {
    fn then(self, newer: Self) -> Self {
        if newer.barrier.is_some() {
            newer
        } else {
            Self {
                barrier: self.barrier,
                rows: self.rows + newer.rows,
            }
        }
    }

    fn assess(self, possible: bool) -> Assessment {
        let no_match_possible = self.barrier.is_none();
        let status = if !possible {
            Status::Impossible
        } else if self.rows + usize::from(no_match_possible) == 1 {
            Status::Certain
        } else {
            Status::Ambiguous
        };
        Assessment {
            status,
            possible_rows: self.rows,
            no_match_possible,
        }
    }
}

enum Change {
    AddLive,
    RemoveLive,
    AddAbsence,
    RemoveAbsence,
}

struct Tree {
    nodes: Vec<Summary>,
    absent: Vec<usize>,
}

impl Tree {
    fn new(events: usize) -> Self {
        Self {
            nodes: vec![Summary::default(); 2 * events.next_power_of_two()],
            // Before any guaranteed release, "no revision yet" is one way to be absent.
            absent: vec![1; events],
        }
    }

    fn apply(&mut self, rank: usize, change: Change) {
        let mut i = self.nodes.len() / 2 + rank;
        match change {
            Change::AddLive => self.nodes[i].rows += 1,
            Change::RemoveLive => self.nodes[i].rows -= 1,
            Change::AddAbsence => self.absent[rank] += 1,
            Change::RemoveAbsence => self.absent[rank] -= 1,
        }
        self.nodes[i].barrier = (self.absent[rank] == 0).then_some(rank);
        while i > 1 {
            i /= 2;
            self.nodes[i] = self.nodes[2 * i].then(self.nodes[2 * i + 1]);
        }
    }

    fn prefix(&self, end: usize) -> Summary {
        if end == 0 {
            return Summary::default();
        }
        let mut i = self.nodes.len() / 2 + end - 1;
        let mut result = self.nodes[i];
        while i > 1 && result.barrier.is_none() {
            if i % 2 == 1 {
                result = self.nodes[i - 1].then(result);
            }
            i /= 2;
        }
        result
    }
}

/// A revision can win its own event from its earliest release until a
/// higher revision is certain to have arrived. The upper bound is exclusive.
struct Candidate {
    rank: usize,
    first: i64,
    until: Option<i64>,
}

fn sweep(
    rows: &[BoundedRevision<'_>],
    events: &[&[u32]],
    claims: &[Claim<'_>],
    indices: &mut [usize],
    out: &mut [Assessment],
) {
    use Change::{AddAbsence, AddLive, RemoveAbsence, RemoveLive};
    let get = |i: u32| &rows[i as usize];
    let mut candidates = HashMap::new();
    let mut changes = Vec::new();
    for (rank, ids) in events.iter().enumerate() {
        let mut until = None;
        for copies in ids
            .chunk_by(|&a, &b| get(a).revision == get(b).revision)
            .rev()
        {
            let row = get(copies[0]);
            let Interval { earliest, latest } = row.available_at;
            if until.is_none_or(|end| earliest < end) {
                if !row.deleted {
                    candidates.insert(
                        (row.event_id, row.revision),
                        Candidate {
                            rank,
                            first: earliest,
                            until,
                        },
                    );
                }
                changes.push((
                    earliest,
                    rank,
                    if row.deleted { AddAbsence } else { AddLive },
                ));
                if let Some(end) = until {
                    changes.push((
                        end,
                        rank,
                        if row.deleted {
                            RemoveAbsence
                        } else {
                            RemoveLive
                        },
                    ));
                }
            }
            until = Some(until.map_or(latest, |end: i64| end.min(latest)));
        }
        changes.push((until.unwrap(), rank, RemoveAbsence));
    }
    changes.sort_unstable_by_key(|c| c.0);
    indices.sort_unstable_by_key(|&i| claims[i].known_at);
    let mut tree = Tree::new(events.len());
    let mut changes = changes.into_iter().peekable();
    for &i in indices.iter() {
        let q = claims[i];
        while let Some((_, rank, change)) = changes.next_if(|c| c.0 <= q.known_at) {
            tree.apply(rank, change);
        }
        let end = events.partition_point(|ids| get(ids[0]).event_time <= q.event_cutoff);
        let summary = tree.prefix(end);
        let possible = match q.used {
            None => summary.barrier.is_none(),
            Some(id) => candidates.get(&id).is_some_and(|c| {
                c.rank < end
                    && c.rank >= summary.barrier.unwrap_or(0)
                    && c.first <= q.known_at
                    && c.until.is_none_or(|t| q.known_at < t)
            }),
        };
        out[i] = summary.assess(possible);
    }
}

/// Check each claim over all independent assignments of release times inside
/// their intervals. Claims are evaluated individually and returned in input order.
/// Time is O((N + Q) log(N + Q)) for N rows and Q claims, with linear storage.
pub fn audit(rows: &[BoundedRevision<'_>], claims: &[Claim<'_>]) -> Result<Vec<Assessment>, Error> {
    #[derive(Default)]
    struct Group {
        rows: Vec<u32>,
        claims: Vec<usize>,
    }

    u32::try_from(rows.len()).map_err(|_| Error::Source(BuildError::TooManyRows))?;
    let mut groups = HashMap::<_, Group>::new();
    for (row, r) in rows.iter().enumerate() {
        if r.entity.is_empty() || r.event_id.is_empty() {
            return Err(Error::Source(BuildError::EmptyId { row }));
        }
        if r.available_at.earliest > r.available_at.latest {
            return Err(Error::Reversed { row });
        }
        groups.entry(r.entity).or_default().rows.push(row as u32);
    }
    let mut out = Vec::with_capacity(claims.len());
    for (claim, q) in claims.iter().enumerate() {
        if q.entity.is_empty() || q.used.is_some_and(|(id, _)| id.is_empty()) {
            return Err(Error::EmptyId { claim });
        }
        if let Some(group) = groups.get_mut(q.entity) {
            group.claims.push(claim);
        }
        out.push(Summary::default().assess(q.used.is_none()));
    }
    for mut group in groups.into_values() {
        group.rows.sort_unstable_by_key(|&i| {
            let row = &rows[i as usize];
            (row.event_id, row.revision, i)
        });
        let events = build::events(rows, &group.rows).map_err(Error::Source)?;
        if !group.claims.is_empty() {
            sweep(rows, &events, claims, &mut group.claims, &mut out);
        }
    }
    Ok(out)
}
