use revision_index::{History, Revision};

fn event(id: &str, time: i64) -> Revision<'_> {
    Revision {
        entity: "X",
        event_id: id,
        revision: 0,
        event_time: time,
        available_at: Some(0),
        value: None,
        deleted: false,
    }
}

#[test]
fn searches_both_sides_of_target_within_independent_limits() {
    let old = event("old", -4);
    let late = event("z", 4);
    let rows = [
        old,
        event("a", 4),
        late,
        Revision {
            revision: 2,
            available_at: Some(1),
            deleted: true,
            ..late
        },
        Revision {
            revision: 1,
            available_at: Some(2),
            ..late
        },
        Revision {
            revision: 3,
            available_at: Some(3),
            ..late
        },
        Revision {
            available_at: Some(4),
            ..event("exact", 0)
        },
        event("new", 8),
    ];
    let h = History::build(&rows).unwrap();
    assert_eq!(h.nearest("X", 0, 4, -1), None);
    assert_eq!(h.nearest("X", 0, 4, 0), Some(2));
    assert_eq!(h.nearest("X", 0, 3, 0), Some(0));
    assert_eq!(h.nearest("X", 0, -5, 0), None);
    assert_eq!(h.nearest("X", 0, 8, 2), Some(1));
    assert_eq!(h.nearest("X", 0, 8, 3), Some(5));
    assert_eq!(h.nearest("X", 0, 8, 4), Some(6));
    assert_eq!(h.nearest("X", -1, 8, 3), Some(0));
    assert_eq!(h.nearest("X", 4, 8, 3), Some(5));
    assert_eq!(h.nearest("X", 20, 6, 3), Some(5));
    assert_eq!(h.nearest("Y", 0, 8, 4), None);
}

#[test]
fn full_width_distances_never_wrap() {
    let rows = [event("a", i64::MIN), event("b", i64::MAX)];
    let h = History::build(&rows).unwrap();
    assert_eq!(h.nearest("X", 0, i64::MAX, 1), Some(1));
    assert_eq!(h.nearest("X", -1, i64::MAX, 1), Some(0));
    assert_eq!(h.nearest("X", i64::MAX, i64::MIN, 1), Some(0));
    assert_eq!(h.nearest("X", i64::MIN, i64::MAX, 1), Some(0));
}
