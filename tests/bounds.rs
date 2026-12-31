use revision_index::bounds::{BoundedRevision, Claim, Interval, Status, audit};

fn release(id: &str, event: i64, first: i64, last: i64) -> BoundedRevision<'_> {
    BoundedRevision {
        entity: "X",
        event_id: id,
        revision: 1,
        event_time: event,
        available_at: Interval {
            earliest: first,
            latest: last,
        },
        value: None,
        deleted: false,
    }
}

fn claim(known_at: i64, used: Option<(&str, u64)>) -> Claim<'_> {
    Claim {
        entity: "X",
        event_cutoff: i64::MAX,
        known_at,
        used,
    }
}

#[test]
fn neither_midnight_nor_end_of_day_can_find_the_middle_report() {
    let rows = [
        release("Sep", 9, 0, 23),
        release("Dec", 12, 0, 23),
        release("Mar", 3, -1, -1),
    ];
    let claims = [
        claim(16, Some(("Sep", 1))),
        claim(16, Some(("Dec", 1))),
        claim(16, Some(("Mar", 1))),
        claim(16, None),
        claim(16, Some(("Sep", 2))),
        claim(23, Some(("Dec", 1))),
        claim(-1, Some(("Mar", 1))),
    ];
    let result = audit(&rows, &claims).unwrap();
    for answer in &result[..5] {
        assert_eq!(answer.possible_rows, 3);
        assert!(!answer.no_match_possible);
    }
    assert_eq!(
        result.iter().map(|a| a.status).collect::<Vec<_>>(),
        [
            Status::Ambiguous,
            Status::Ambiguous,
            Status::Ambiguous,
            Status::Impossible,
            Status::Impossible,
            Status::Certain,
            Status::Certain
        ]
    );
}

#[test]
fn uncertain_deletion_can_expose_either_an_older_event_or_no_match() {
    let a = release("a", 1, 1, 2);
    let b = release("b", 1, 1, 1);
    let deleted = BoundedRevision {
        revision: 3,
        deleted: true,
        ..release("b", 1, 1, 3)
    };
    let late = BoundedRevision {
        revision: 2,
        ..release("b", 1, 3, 3)
    };
    let restored = BoundedRevision {
        revision: 4,
        ..release("b", 1, 4, 5)
    };
    let results = audit(
        &[deleted, a, b, a, late, restored],
        &[
            claim(1, None),
            claim(1, Some(("b", 3))),
            claim(2, None),
            claim(3, Some(("a", 1))),
            claim(4, Some(("b", 4))),
            claim(5, Some(("b", 4))),
        ],
    )
    .unwrap();
    let expected = [
        (Status::Ambiguous, 2, true),
        (Status::Impossible, 2, true),
        (Status::Impossible, 2, false),
        (Status::Certain, 1, false),
        (Status::Ambiguous, 2, false),
        (Status::Certain, 1, false),
    ];
    for (result, expected) in results.iter().zip(expected) {
        assert_eq!(
            (
                result.status,
                result.possible_rows,
                result.no_match_possible
            ),
            expected
        );
    }
}

#[test]
fn required_revision_blocks_earlier_events_even_with_an_uncertain_correction() {
    let a = release("a", 1, i64::MIN, i64::MIN);
    let b = release("b", 2, i64::MIN, i64::MIN);
    let c = BoundedRevision {
        revision: u64::MAX,
        ..release("b", 2, i64::MIN, i64::MAX)
    };
    let d = BoundedRevision { entity: "Y", ..a };
    let results = audit(
        &[a, c, b, d],
        &[
            claim(i64::MAX, Some(("b", u64::MAX))),
            claim(i64::MIN, Some(("a", 1))),
            claim(i64::MIN, Some(("b", 1))),
            Claim {
                event_cutoff: 1,
                ..claim(i64::MIN, Some(("a", 1)))
            },
            Claim {
                entity: "missing",
                ..claim(i64::MAX, None)
            },
            Claim {
                event_cutoff: 0,
                ..claim(i64::MAX, None)
            },
        ],
    )
    .unwrap();
    assert_eq!(results[0].possible_rows, 1);
    assert_eq!(results[1].possible_rows, 2);
    assert_eq!(results[2].possible_rows, 2);
    assert_eq!(
        results.iter().map(|a| a.status).collect::<Vec<_>>(),
        [
            Status::Certain,
            Status::Impossible,
            Status::Ambiguous,
            Status::Certain,
            Status::Certain,
            Status::Certain
        ]
    );
}

#[test]
fn validate_even_unqueried_or_never_winning_revisions() {
    let row = release("a", 0, -1, 2);
    for other in [
        release("a", 1, -1, 2),
        release("a", 0, -1, 1),
        release("b", 0, 2, 1),
        release("", 0, 0, 1),
    ] {
        assert!(audit(&[row, other], &[]).is_err());
    }
    assert!(audit(&[], &[claim(0, Some(("", 1)))]).is_err());
}
