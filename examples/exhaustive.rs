//! Exhaust a finite model, without constructing the Cartesian product in memory.
//! cargo run --release --example exhaustive -- EVENTS REVISIONS [BEGIN [END]]
//! Ranges are half-open. An assertion reports the exact reproducible case ID.
use revision_index::{History, Revision, Timeline};

const IDS: [&str; 5] = ["b", "a", "c", "z", "d"];
const TIMES: [i64; 5] = [0, -1, 0, 1, -1];
const TICKS: [i64; 5] = [-2, -1, 0, 1, 2];

// A slow specification: a row must be eligible and have no eligible successor.
// In particular a successor need not be live to suppress an older revision.
fn expected(rows: &[Revision<'_>], event: i64, known: i64) -> Option<usize> {
    let eligible =
        |r: &Revision<'_>| r.event_time <= event && r.available_at.is_some_and(|a| a <= known);
    rows.iter()
        .enumerate()
        .filter(|(_, r)| {
            eligible(r)
                && !r.deleted
                && !rows.iter().any(|other| {
                    other.event_id == r.event_id && other.revision > r.revision && eligible(other)
                })
        })
        .max_by_key(|(_, r)| (r.event_time, r.event_id))
        .map(|(i, _)| i)
}

fn case(id: u64, events: usize, revisions: usize, rows: &mut Vec<Revision<'static>>) {
    let mut code = id;
    rows.clear();
    for event in 0..events {
        for rev in 0..revisions {
            let state = code % 8;
            code /= 8;
            // Absent, unknown, or a live/deleted row at each of -1, 0, 1.
            if state == 0 {
                continue;
            }
            rows.push(Revision {
                entity: "X",
                event_id: IDS[event],
                revision: rev as u64,
                event_time: TIMES[event],
                available_at: (state > 1).then_some((state / 2) as i64 - 2),
                value: None,
                deleted: state > 1 && state % 2 == 1,
            });
        }
    }
    let h = History::build(rows).unwrap();
    let t = Timeline::build(rows).unwrap();
    for event in TICKS {
        for known in TICKS {
            let answer = expected(rows, event, known);
            assert_eq!(
                h.lookup("X", event, known),
                answer,
                "case={id} event={event} known={known}"
            );
            if event == known {
                assert_eq!(t.lookup("X", event), answer, "case={id} cutoff={event}");
            }
        }
    }
}

fn main() {
    let mut args = std::env::args()
        .skip(1)
        .map(|x| x.parse::<u64>().expect("expected integer"));
    let events = args.next().unwrap_or(2);
    let revisions = args.next().unwrap_or(2);
    assert!((1..=5).contains(&events) && (1..=4).contains(&revisions));
    let total = 8u64.pow((events * revisions) as u32);
    let start = args.next().unwrap_or(0);
    let end = args.next().unwrap_or(total);
    assert!(start < end && end <= total && args.next().is_none());
    let mut rows = Vec::new();
    for id in start..end {
        case(id, events as usize, revisions as usize, &mut rows);
    }
    println!(
        "events={events} revisions={revisions} cases=[{start},{end}) histories={} lookups={}",
        end - start,
        (end - start) * 30
    );
}
