//! Enumerate histories and every integer release schedule inside their bounds.
//! cargo run --release --example exhaustive_bounds -- EVENTS REVISIONS [BEGIN [END]]
//! A failing case i can be replayed with the half-open range [i, i+1).
use revision_index::bounds::{Assessment, BoundedRevision, Claim, Interval, Status, audit};

const EVENTS: [(&str, i64); 4] = [("z", 0), ("b", -1), ("a", 0), ("d", 1)];
const BOUNDS: [(i64, i64); 6] = [(-1, -1), (-1, 0), (-1, 1), (0, 0), (0, 1), (1, 1)];
const STATES: u64 = 1 + 2 * BOUNDS.len() as u64;
const TICKS: [i64; 5] = [1, -2, 0, -1, 2];
const PROBES: usize = TICKS.len() * TICKS.len();

fn probes() -> impl Iterator<Item = (i64, i64)> {
    TICKS
        .into_iter()
        .flat_map(|event| TICKS.map(|known| (event, known)))
}

// Each slot is absent or one of six closed intervals, live or deleted.
fn history(mut code: u64, events: usize, revisions: u64) -> Vec<BoundedRevision<'static>> {
    let mut rows = Vec::new();
    for &(event_id, event_time) in &EVENTS[..events] {
        for revision in (0..revisions).rev() {
            let state = (code % STATES) as usize;
            code /= STATES;
            if state == 0 {
                continue;
            }
            let (earliest, latest) = BOUNDS[(state - 1) / 2];
            rows.push(BoundedRevision {
                entity: "X",
                event_id,
                revision,
                event_time,
                available_at: Interval { earliest, latest },
                value: None,
                deleted: state.is_multiple_of(2),
            });
        }
    }
    rows
}

// Bit zero is no match. Bit i + 1 means input row i won. A higher visible
// revision suppresses a candidate even if the higher revision deletes it.
fn winner(rows: &[BoundedRevision<'_>], times: &[i64], event: i64, known: i64) -> u32 {
    rows.iter()
        .enumerate()
        .filter(|&(i, r)| {
            !r.deleted
                && r.event_time <= event
                && times[i] <= known
                && !rows.iter().zip(times).any(|(other, &at)| {
                    other.event_id == r.event_id && other.revision > r.revision && at <= known
                })
        })
        .max_by_key(|(_, r)| (r.event_time, r.event_id))
        .map_or(1, |(i, _)| 2 << i)
}

fn enumerate(
    rows: &[BoundedRevision<'_>],
    chosen: &mut Vec<i64>,
    masks: &mut [u32; PROBES],
) -> u64 {
    if let Some(row) = rows.get(chosen.len()) {
        let mut count = 0;
        for tick in row.available_at.earliest..=row.available_at.latest {
            chosen.push(tick);
            count += enumerate(rows, chosen, masks);
            chosen.pop();
        }
        return count;
    }
    for (mask, (event, known)) in masks.iter_mut().zip(probes()) {
        *mask |= winner(rows, chosen, event, known);
    }
    1
}

fn check(id: u64, rows: &[BoundedRevision<'_>]) -> (u64, u64) {
    let mut masks = [0; PROBES];
    let schedules = enumerate(rows, &mut Vec::with_capacity(rows.len()), &mut masks);
    let width = rows.len() + 2;
    let mut claims = Vec::with_capacity(PROBES * width);
    for (event_cutoff, known_at) in probes() {
        let used = std::iter::once(None)
            .chain(rows.iter().map(|r| Some((r.event_id, r.revision))))
            .chain([Some(("absent", 0))]);
        claims.extend(used.map(|used| Claim {
            entity: "X",
            event_cutoff,
            known_at,
            used,
        }));
    }
    let results = audit(rows, &claims).unwrap_or_else(|e| panic!("case={id}: {e}"));
    assert_eq!(results.len(), claims.len(), "case={id}");
    for (i, actual) in results.iter().enumerate() {
        let mask = masks[i / width];
        let status = if mask & (1 << (i % width)) == 0 {
            Status::Impossible
        } else if mask.count_ones() == 1 {
            Status::Certain
        } else {
            Status::Ambiguous
        };
        assert_eq!(
            *actual,
            Assessment {
                status,
                possible_rows: (mask >> 1).count_ones() as usize,
                no_match_possible: mask & 1 != 0,
            },
            "case={id} claim={:?} rows={rows:?}",
            claims[i]
        );
    }
    (schedules, claims.len() as u64)
}

fn main() {
    let mut args = std::env::args()
        .skip(1)
        .map(|s| s.parse::<u64>().expect("expected integer"));
    let events = args.next().unwrap_or(2);
    let revisions = args.next().unwrap_or(2);
    assert!((1..=4).contains(&events) && (1..=3).contains(&revisions));
    let slots = (events * revisions) as u32;
    let total = STATES.pow(slots);
    let start = args.next().unwrap_or(0);
    let end = args.next().unwrap_or(total);
    assert!(start < end && end <= total && args.next().is_none());
    let (mut schedules, mut claims) = (0, 0);
    for id in start..end {
        let rows = history(id, events as usize, revisions);
        let (s, c) = check(id, &rows);
        schedules += s;
        claims += c;
    }
    if start == 0 && end == total {
        // In one slot the empty state contributes one schedule, and the
        // six intervals contribute 1+2+3+1+2+1 for each of live and deleted.
        assert_eq!(schedules, 21u64.pow(slots));
        // Each slot is present in 12 of its 13 states. Each clock pair
        // also has two fixed claims: no match and a nonexistent identity.
        let present = u64::from(slots) * 12 * STATES.pow(slots - 1);
        assert_eq!(claims, PROBES as u64 * (2 * total + present));
    }
    println!(
        "events={events} revisions={revisions} cases=[{start},{end}) histories={} schedules={schedules} claims={claims}",
        end - start
    );
}
