use revision_index::{BuildError, Revision, Window, WindowError, WindowStats, aggregate_windows};

fn event(id: &str, time: i64, value: Option<i64>) -> Revision<'_> {
    Revision {
        entity: "A",
        event_id: id,
        revision: 0,
        event_time: time,
        available_at: Some(0),
        value,
        deleted: false,
    }
}

fn window(start: i64, end: i64, known: i64) -> Window<'static> {
    Window {
        entity: "A",
        event_start: start,
        event_cutoff: end,
        known_at: known,
    }
}

fn stats(count: u32, valid: u32, sum: Option<i128>) -> WindowStats {
    WindowStats { count, valid, sum }
}

#[test]
fn corrections_replace_values_and_deletions_remain_in_force() {
    let a = event("a", 1, Some(4));
    let b = event("b", 1, None);
    let c = event("c", 2, Some(-4));
    let rows = [
        Revision {
            revision: 1,
            available_at: Some(3),
            value: Some(7),
            ..a
        },
        b,
        a,
        c,
        a,
        Revision {
            revision: 2,
            available_at: Some(1),
            deleted: true,
            ..a
        },
        Revision {
            revision: 3,
            available_at: Some(4),
            value: Some(5),
            ..a
        },
        Revision {
            revision: 4,
            available_at: Some(4),
            value: None,
            ..a
        },
        Revision {
            revision: 5,
            available_at: None,
            ..a
        },
        Revision {
            revision: 1,
            available_at: Some(2),
            value: Some(10),
            ..c
        },
    ];
    let probes = [
        window(1, 2, 4),
        window(1, 1, 3),
        window(0, 2, -1),
        window(1, 2, 0),
        window(2, 2, 2),
        window(1, 2, 1),
        window(1, 1, 4),
        Window {
            entity: "missing",
            ..window(0, 2, 2)
        },
        window(1, 2, 0),
    ];
    assert_eq!(
        aggregate_windows(&rows, &probes).unwrap(),
        [
            stats(3, 1, Some(10)),
            stats(1, 0, None),
            stats(0, 0, None),
            stats(3, 2, Some(0)),
            stats(1, 1, Some(10)),
            stats(2, 1, Some(-4)),
            stats(2, 0, None),
            stats(0, 0, None),
            stats(3, 2, Some(0)),
        ]
    );
}

#[test]
fn bounds_and_sums_are_exact_across_the_entire_domain() {
    let a = event("a", i64::MIN, Some(i64::MAX));
    let b = event("b", i64::MAX, Some(i64::MAX));
    let rows = [
        a,
        b,
        Revision {
            revision: u64::MAX,
            available_at: Some(1),
            value: Some(i64::MIN),
            ..a
        },
        Revision {
            revision: 1,
            available_at: Some(1),
            value: Some(i64::MIN),
            ..b
        },
    ];
    let all = window(i64::MIN, i64::MAX, 0);
    assert_eq!(
        aggregate_windows(&rows, &[all, Window { known_at: 1, ..all }]).unwrap(),
        [
            stats(2, 2, Some(2 * i128::from(i64::MAX))),
            stats(2, 2, Some(2 * i128::from(i64::MIN))),
        ]
    );
    assert_eq!(
        aggregate_windows(&[], &[all]).unwrap(),
        [WindowStats::default()]
    );
}

#[test]
fn never_silently_drops_invalid_input() {
    let a = event("a", 1, None);
    let invalid = [
        a,
        Revision {
            value: Some(2),
            ..a
        },
    ];
    assert!(matches!(
        aggregate_windows(&invalid, &[]),
        Err(WindowError::Source(BuildError::Conflict { .. }))
    ));
    assert!(matches!(
        aggregate_windows(&[], &[window(2, 1, 2)]),
        Err(WindowError::Reversed { query: 0 })
    ));
}
