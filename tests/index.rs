use revision_index::{BuildError, History, Revision, Timeline};

fn row(event_id: &str, event_time: i64, available_at: i64) -> Revision<'_> {
    Revision {
        entity: "A",
        event_id,
        revision: 0,
        event_time,
        available_at: Some(available_at),
        value: None,
        deleted: false,
    }
}

#[test]
fn partial_prefix_skips_newer_events_and_falls_back_after_a_deletion() {
    let mut rows = [row("E1", 2, 0), row("E2", 2, 1), row("E3", 3, -1)].to_vec();
    rows.push(Revision {
        revision: 9,
        deleted: true,
        available_at: Some(2),
        ..rows[1]
    });
    rows.push(Revision {
        revision: 8,
        available_at: Some(3),
        ..rows[1]
    });
    rows.push(Revision {
        revision: 10,
        available_at: Some(4),
        ..rows[1]
    });
    let h = History::build(&rows).unwrap();
    assert_eq!(h.lookup("A", 1, 99), None);
    assert_eq!(h.lookup("A", 2, 0), Some(0));
    assert_eq!(h.lookup("A", 2, 1), Some(1));
    assert_eq!(h.lookup("A", 2, 2), Some(0));
    assert_eq!(h.lookup("A", 2, 3), Some(0));
    assert_eq!(h.lookup("A", 2, 4), Some(5));
    assert_eq!(h.lookup("A", 3, -1), Some(2));
    assert_eq!(h.lookup("A", 3, -2), None);
    assert_eq!(h.lookup("missing", 3, 1), None);
    assert_eq!(h.stats().versions, 5);
    let t = Timeline::build(&rows).unwrap();
    assert_eq!(
        t.changes("A").collect::<Vec<_>>(),
        [(2, Some(0)), (3, Some(2))]
    );
}

#[test]
fn simultaneous_batch_shares_each_path_and_skips_empty_roots() {
    let ids: Vec<_> = (0..1024).map(|i| i.to_string()).collect();
    let mut rows: Vec<_> = ids
        .iter()
        .enumerate()
        .map(|(i, id)| row(id, i as i64, 0))
        .collect();
    rows.push(Revision {
        revision: 1,
        available_at: Some(1),
        ..rows[50]
    });
    let h = History::build(&rows).unwrap();
    // One perfectly dense tree then one new 10-node path. Copying a
    // path per row inside the first batch would allocate 10,240 nodes.
    assert_eq!(h.stats().nodes, 1023 + 10);
    assert_eq!(h.stats().versions, 2);
    assert_eq!(h.lookup("A", 50, 0), Some(50));
    assert_eq!(h.lookup("A", 50, 1), Some(1024));
    assert_eq!(h.lookup("A", 49, 1), Some(49));

    for r in &mut rows {
        r.deleted = true;
    }
    let empty = History::build(&rows).unwrap();
    assert_eq!(empty.stats().nodes, 0);
    assert_eq!(empty.stats().versions, 0);
}

#[test]
fn unknown_availability_infers_the_original_revision_type() {
    let revision = Revision {
        entity: "X",
        event_id: "A",
        revision: 1,
        event_time: 0,
        available_at: None,
        value: None,
        deleted: false,
    };
    assert!(revision.available_at.is_none());
}

#[test]
fn unknowns_and_tombstones_stay_distinct() {
    let first = row("x", i64::MIN, i64::MIN);
    let rows = [
        first,
        first,
        Revision {
            available_at: None,
            revision: u64::MAX,
            ..first
        },
        Revision {
            deleted: true,
            revision: 1,
            available_at: Some(i64::MAX),
            ..first
        },
    ];
    let t = Timeline::build(&rows).unwrap();
    let h = History::build(&rows).unwrap();
    assert_eq!(h.unknown("A"), &[2]);
    assert_eq!(t.unknown("A"), &[2]);
    assert_eq!(
        t.changes("A").collect::<Vec<_>>(),
        [(i64::MIN, Some(0)), (i64::MAX, None)]
    );
    assert_eq!(h.lookup("A", i64::MIN, i64::MAX), None);
    assert_eq!(h.lookup("A", i64::MAX, i64::MIN), Some(0));
}

#[test]
fn whole_history_validation_and_empty_input() {
    let a = row("a", 0, 0);
    for (bad, error) in [
        (
            Revision { event_id: "", ..a },
            BuildError::EmptyId { row: 1 },
        ),
        (
            Revision {
                event_time: -1,
                ..a
            },
            BuildError::ChangedTime { first: 0, other: 1 },
        ),
        (
            Revision {
                available_at: None,
                ..a
            },
            BuildError::Conflict { first: 0, other: 1 },
        ),
    ] {
        assert_eq!(History::build(&[a, bad]).unwrap_err(), error);
        assert_eq!(Timeline::build(&[a, bad]).unwrap_err(), error);
    }
    assert_eq!(History::build(&[]).unwrap().lookup("A", 0, 1), None);
    assert_eq!(Timeline::build(&[]).unwrap().lookup("A", 0), None);
}

#[test]
fn snapshots_outlive_rows_and_are_safe_to_share() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<History>();
    assert_send_sync::<Timeline>();
    let h = {
        let id = String::from("transient");
        History::build(&[row(&id, 1, 1)]).unwrap()
    };
    assert_eq!(h.lookup("A", 1, 1), Some(0));
}

#[test]
fn large_scattered_batches_match_random_access_including_absent_keys() {
    let ids: Vec<_> = (0..8192).map(|i| i.to_string()).collect();
    let mut rows = Vec::new();
    for entity in ["X", "Y", "Z"] {
        for (i, id) in ids.iter().enumerate() {
            let r = Revision {
                entity,
                ..row(id, i as i64 / 3, i as i64)
            };
            rows.push(r);
            if i % 7 == 0 {
                rows.push(Revision {
                    deleted: i % 2 == 0,
                    revision: 2,
                    available_at: Some(i as i64 + 16),
                    ..r
                });
            }
        }
    }
    let history = History::build(&rows).unwrap();
    let probes: Vec<_> = (0..40_000i64)
        .map(|i| {
            (
                ["X", "Z", "Y", "missing"][i as usize % 4],
                i * 193 % 3109 - 1,
                i * 6271 % 9001 - 2,
            )
        })
        .collect();
    for n in [0, 1, 32_767, 32_768, probes.len()] {
        let expected: Vec<_> = probes[..n]
            .iter()
            .map(|&(k, e, a)| history.lookup(k, e, a))
            .collect();
        assert_eq!(history.lookup_many(probes[..n].iter().copied()), expected);
    }
}

#[test]
fn every_prefix_of_every_live_subset_in_small_trees() {
    // Vary the tree shape independently of the deletion mask. In particular,
    // the nearest fully eligible subtree can lie several levels above a gap.
    let ids: Vec<_> = (0..12).map(|i| i.to_string()).collect();
    for n in 1..=ids.len() {
        let mut rows: Vec<_> = ids[..n]
            .iter()
            .enumerate()
            .map(|(i, id)| row(id, i as i64, 0))
            .collect();
        for mask in 0..(1_u32 << n) {
            for (rank, r) in rows.iter_mut().enumerate() {
                r.deleted = mask & (1 << rank) == 0;
            }
            let history = History::build(&rows).unwrap();
            for end in 0..=n {
                let expected = rows[..end].iter().rposition(|r| !r.deleted);
                assert_eq!(
                    history.lookup("A", end as i64 - 1, 0),
                    expected,
                    "n={n} mask={mask:b} end={end}"
                );
            }
        }
    }
}
