use crate::{BuildError, Revision};
use std::cmp::Reverse;
use std::collections::HashMap;

/// The rank of an event is its position in (event time, event ID) order.
/// A zero target is a deletion. Live targets are source positions plus one.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Update {
    pub at: i64,
    pub rank: u32,
    pub target: u32,
    revision: u64,
}

pub(crate) struct Plan {
    pub times: Vec<i64>,
    pub updates: Vec<Update>,
    pub unknown: Vec<u32>,
}

/// Validate before dropping rows, including unavailable rows and other entities.
/// Indexes own only their lookup structures. Input strings can be dropped.
pub(crate) fn compile<T>(
    rows: &[Revision<'_>],
    clock: impl Fn(i64, i64) -> i64,
    mut emit: impl FnMut(Plan) -> Result<T, BuildError>,
) -> Result<HashMap<Box<str>, T>, BuildError> {
    let mut result = HashMap::new();
    for_each_group(rows, clock, |entity, plan| {
        result.insert(Box::from(entity), emit(plan)?);
        Ok(())
    })?;
    Ok(result)
}

/// Batch operators can consume one entity's plan at a time without retaining an index.
pub(crate) fn for_each_group(
    rows: &[Revision<'_>],
    clock: impl Fn(i64, i64) -> i64,
    mut emit: impl FnMut(&str, Plan) -> Result<(), BuildError>,
) -> Result<(), BuildError> {
    u32::try_from(rows.len()).map_err(|_| BuildError::TooManyRows)?;
    for (row, r) in rows.iter().enumerate() {
        if r.entity.is_empty() || r.event_id.is_empty() {
            return Err(BuildError::EmptyId { row });
        }
    }
    let mut order: Vec<u32> = (0..rows.len() as u32).collect();
    // Position as final key keeps the first identical copy deterministically.
    order.sort_unstable_by_key(|&i| {
        let r = &rows[i as usize];
        (r.entity, r.event_id, r.revision, i)
    });
    for group in order.chunk_by(|&a, &b| rows[a as usize].entity == rows[b as usize].entity) {
        let entity = rows[group[0] as usize].entity;
        emit(entity, prepare(rows, group, &clock)?)?;
    }
    Ok(())
}

fn prepare(
    rows: &[Revision<'_>],
    group: &[u32],
    clock: &impl Fn(i64, i64) -> i64,
) -> Result<Plan, BuildError> {
    let get = |i: u32| &rows[i as usize];
    let mut events: Vec<_> = group
        .chunk_by(|&a, &b| get(a).event_id == get(b).event_id)
        .collect();
    events.sort_unstable_by_key(|ids| {
        let first = get(ids[0]);
        (first.event_time, first.event_id)
    });

    let mut times = Vec::with_capacity(events.len());
    let mut unknown = Vec::new();
    let mut updates = Vec::with_capacity(group.len());
    for (rank, ids) in events.into_iter().enumerate() {
        let time = get(ids[0]).event_time;
        times.push(time);
        let mut last = None;
        for &i in ids {
            let row = get(i);
            if row.event_time != time {
                return Err(BuildError::ChangedTime {
                    first: ids[0] as usize,
                    other: i as usize,
                });
            }
            if let Some(prev) = last
                && get(prev).revision == row.revision
            {
                if get(prev) != row {
                    return Err(BuildError::Conflict {
                        first: prev as usize,
                        other: i as usize,
                    });
                }
                continue;
            }
            last = Some(i);
            match row.available_at {
                None => unknown.push(i),
                Some(avail) => updates.push(Update {
                    at: clock(time, avail),
                    rank: rank as u32,
                    target: if row.deleted { 0 } else { i + 1 },
                    revision: row.revision,
                }),
            }
        }
    }
    unknown.sort_unstable();
    // Highest revision wins a simultaneous arrival. Track it even when it
    // deleted the event: a late older live revision must never resurrect it.
    updates.sort_unstable_by_key(|u| (u.at, u.rank, Reverse(u.revision)));
    let mut latest = vec![None; times.len()];
    updates.retain(|u| {
        let seen = &mut latest[u.rank as usize];
        if seen.is_some_and(|r| r >= u.revision) {
            return false;
        }
        *seen = Some(u.revision);
        true
    });
    Ok(Plan {
        times,
        updates,
        unknown,
    })
}

pub(crate) fn before(steps: &[(i64, u32)], tick: i64) -> u32 {
    let end = steps.partition_point(|&(at, _)| at <= tick);
    steps[..end].last().map_or(0, |&(_, target)| target)
}

pub(crate) fn position(target: u32) -> Option<usize> {
    target.checked_sub(1).map(|n| n as usize)
}
