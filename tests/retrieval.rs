use revision_index::{Document, Hit, RetrievalError, RetrievalStats, VectorIndex};
use std::collections::BTreeMap;

fn doc<'a>(
    id: &'a str,
    revision: u64,
    available_at: Option<i64>,
    vector: Option<&'a [f32]>,
) -> Document<'a> {
    Document {
        id,
        revision,
        available_at,
        vector,
    }
}

// Resolve the snapshot directly, including all tombstones. Iterating the map in
// key order followed by a stable sort provides a second way to break score ties.
fn reference(rows: &[Document<'_>], query: &[f32], cutoff: i64) -> Vec<Hit> {
    let mut snapshot = BTreeMap::new();
    for (row, d) in rows.iter().enumerate() {
        if d.available_at.is_some_and(|at| at <= cutoff) {
            let best = snapshot.entry(d.id).or_insert(row);
            if rows[*best].revision < d.revision {
                *best = row;
            }
        }
    }
    let mut hits = Vec::new();
    for &row in snapshot.values() {
        if let Some(vector) = rows[row].vector {
            let mut score = 0.0;
            for j in 0..query.len() {
                score += f64::from(vector[j]) * f64::from(query[j]);
            }
            hits.push(Hit { row, score });
        }
    }
    hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    hits
}

fn check(index: &VectorIndex, rows: &[Document<'_>], query: &[f32], cutoff: i64) {
    let expected = reference(rows, query, cutoff);
    assert_eq!(index.count(cutoff), expected.len());
    for k in [0, 1, 3, usize::MAX] {
        assert_eq!(
            index.search(query, cutoff, k).unwrap(),
            expected[..expected.len().min(k)],
            "cutoff={cutoff} k={k} query={query:?}"
        );
    }
}

#[test]
fn visibility_before_top_k_including_min_and_max_ticks() {
    let rows = [
        doc("a", 6, Some(i64::MAX), Some(&[-4.])),
        doc("a", 5, Some(4), None),
        doc("a", 4, Some(5), Some(&[100.])), // delayed stale vector
        doc("a", 3, Some(0), Some(&[2.])),
        doc("a", 2, Some(0), Some(&[200.])), // same tick, lower revision
        doc("a", 0, Some(i64::MIN), Some(&[3.])),
        doc("b", 0, Some(-1), Some(&[-2.])),
        doc("b", u64::MAX, Some(i64::MAX), None),
        doc("c", 0, None, Some(&[300.])),
        doc("a", 7, None, None),
    ];
    let index = VectorIndex::build(&rows, 1).unwrap();
    assert_eq!(
        index.stats(),
        RetrievalStats {
            rows: 10,
            dimension: 1,
            unknown: 2,
            versions: 4,
            postings: 8,
        }
    );
    for t in [i64::MIN, -1, 0, 3, 4, 5, i64::MAX - 1, i64::MAX] {
        check(&index, &rows, &[1.], t);
    }
    assert_eq!(
        index.search(&[1.], 5, 1).unwrap(),
        [Hit { row: 6, score: -2. }]
    );
    assert_eq!(
        index.search(&[1.], i64::MAX, 1).unwrap(),
        [Hit { row: 0, score: -4. }]
    );
}

#[test]
fn no_live_intervals() {
    let rows = [
        doc("a", 4, Some(i64::MIN), None),
        doc("a", 0, Some(i64::MIN), Some(&[3.])),
        doc("b", 2, None, Some(&[9.])),
    ];
    for input in [&rows[..], &[]] {
        let index = VectorIndex::build(input, 1).unwrap();
        assert_eq!(index.stats().postings, 0);
        check(&index, input, &[1.], i64::MAX);
    }
}

#[test]
fn equal_scores_resolve_by_id_even_across_tree_nodes() {
    let mut rows = [
        doc("大", 0, Some(-8), Some(&[0.])),
        doc("Z", 0, Some(-6), Some(&[0.])),
        doc("2", 1, Some(10), None),
        doc("2", 0, Some(4), Some(&[-0.])),
        doc("10", 0, Some(-5), Some(&[0.])),
        doc("a", 1, Some(1), None),
        doc("a", 2, Some(2), Some(&[0.])),
    ];
    for _ in 0..rows.len() {
        let index = VectorIndex::build(&rows, 1).unwrap();
        for cutoff in -9..12 {
            check(&index, &rows, &[1.], cutoff);
        }
        rows.rotate_left(1);
    }
}

#[test]
fn widen_before_multiplying_and_sum_in_coordinate_order() {
    let tiny = f32::from_bits(1);
    let subnormal = [0., 0., 0., tiny];
    let rows = [
        doc("a", 0, Some(1), Some(&[f32::MAX, 1., -f32::MAX, 0.])),
        doc("b", 0, Some(1), Some(&[f32::MAX, 0., f32::MAX, 0.])),
        doc("c", 0, Some(1), Some(&subnormal)),
    ];
    let index = VectorIndex::build(&rows, 4).unwrap();
    let query = [f32::MAX, 1., f32::MAX, tiny];
    let hits = index.search(&query, 1, 3).unwrap();
    let max = f64::from(f32::MAX);
    let min = f64::from(tiny);
    assert_eq!(
        hits,
        [
            Hit {
                row: 1,
                score: 2. * max * max
            },
            Hit {
                row: 2,
                score: min * min
            },
            Hit { row: 0, score: 0. },
        ]
    );
}

#[test]
fn validate_all_inputs_even_when_results_would_be_empty() {
    use RetrievalError::*;
    assert_eq!(VectorIndex::build(&[], 0).unwrap_err(), ZeroDimension);
    let row = doc("a", 0, None, Some(&[1., 2.]));
    assert_eq!(
        VectorIndex::build(&[row, row], 2).unwrap_err(),
        Duplicate { first: 0, other: 1 }
    );
    assert_eq!(
        VectorIndex::build(&[Document { id: "", ..row }], 2).unwrap_err(),
        EmptyId { row: 0 }
    );
    assert_eq!(
        VectorIndex::build(&[row], 3).unwrap_err(),
        Dimension {
            row: Some(0),
            expected: 3,
            actual: 2
        }
    );
    let index = VectorIndex::build(&[], 2).unwrap();
    assert_eq!(
        index.search(&[], 0, 0).unwrap_err(),
        Dimension {
            row: None,
            expected: 2,
            actual: 0
        }
    );
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let vector = [0., bad];
        let invisible = doc("a", 0, None, Some(&vector));
        assert_eq!(
            VectorIndex::build(&[invisible], 2).unwrap_err(),
            NonFinite {
                row: Some(0),
                coordinate: 1
            }
        );
        assert_eq!(
            index.search(&vector, 0, 0).unwrap_err(),
            NonFinite {
                row: None,
                coordinate: 1
            }
        );
    }
}

#[test]
fn exhaustive_release_orders_and_tombstones() {
    // Five revisions. Each may be unknown, live or deleted at one of three ticks.
    let ids = ["b", "a", "b", "a", "a"];
    let vectors = [[1., 1.], [-1., 0.], [-2., 2.], [0., 2.], [2., 0.]];
    for mut code in 0..7_usize.pow(5) {
        let rows: [Document<'_>; 5] = std::array::from_fn(|i| {
            let state = (code % 7) as i64;
            code /= 7;
            let available = (state < 6).then_some(state / 2 - 1);
            let vector = (state % 2 == 0).then_some(vectors[i].as_slice());
            doc(ids[i], i as u64, available, vector)
        });
        let index = VectorIndex::build(&rows, 2).unwrap();
        for t in -2..=2 {
            check(&index, &rows, &[1., 1.], t);
        }
    }
}

#[test]
fn exhaustive_readiness_after_resolving_edits_and_deletions() {
    let (min, max) = (i64::MIN, i64::MAX);

    // An unknown row, a deletion at either tick, or a vector at either tick
    // that is immediate, delayed or never ready. Non-vector slots are ignored.
    let states = [
        (None, true, Some(min)),
        (Some(min), false, Some(max)),
        (Some(0), false, None),
        (Some(min), true, Some(min)),
        (Some(min), true, Some(0)),
        (Some(min), true, None),
        (Some(0), true, Some(0)),
        (Some(0), true, Some(max)),
        (Some(0), true, None),
    ];
    let ids = ["b", "a", "c", "a", "a"];
    let revisions = [1, u64::MAX, 0, 0, 2];
    let vectors = [[1.], [1.], [-1.], [4.], [3.]];
    for history in 0..states.len().pow(5) {
        let mut code = history;
        let mut ready = [None; 5];
        let rows: [_; 5] = std::array::from_fn(|i| {
            let (at, live, tick) = states[code % states.len()];
            code /= states.len();
            ready[i] = tick;
            doc(ids[i], revisions[i], at, live.then_some(&vectors[i]))
        });
        let index = VectorIndex::build(&rows, 1).unwrap();
        for t in [min, -1, 0, max - 1, max] {
            // Filter the full sorted snapshot, never just its first k rows.
            let all = reference(&rows, &[1.], t);
            let available: Vec<_> = all
                .iter()
                .copied()
                .filter(|h| ready[h.row].is_some_and(|at| at <= t))
                .collect();
            for k in [0, 1, 2, usize::MAX] {
                let (published, searchable) =
                    index.search_with_readiness(&[1.], t, k, &ready).unwrap();
                assert_eq!(
                    published,
                    all[..k.min(all.len())],
                    "history={history} t={t} k={k}"
                );
                assert_eq!(
                    searchable,
                    available[..k.min(available.len())],
                    "history={history} t={t} k={k}"
                );
            }
        }
    }
}

#[test]
fn readiness_is_aligned_to_input_rows_even_for_empty_results() {
    let rows = [doc("a", 0, None, None), doc("b", 1, Some(1), Some(&[1.]))];
    let index = VectorIndex::build(&rows, 1).unwrap();
    for n in [0, 1, 3] {
        assert_eq!(
            index
                .search_with_readiness(&[1.], 0, 0, &vec![None; n])
                .unwrap_err(),
            RetrievalError::ReadinessLength {
                expected: 2,
                actual: n
            }
        );
    }
    assert!(
        index
            .search_with_readiness(&[f32::NAN], 0, 0, &[None; 2])
            .is_err()
    );
}

#[test]
fn shuffled_revisions_agree_with_a_fresh_snapshot() {
    let ids: Vec<_> = (0..128).map(|i| format!("doc-{i}")).collect();
    let mut state = 0x4853_1274_59ef_201d_u64;
    let mut draw = |n| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % n
    };
    for _ in 0..32 {
        let data: Vec<[f32; 7]> = (0..1024)
            .map(|_| std::array::from_fn(|_| draw(11) as f32 - 5.))
            .collect();
        let mut rows: Vec<_> = data
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let at = (draw(10) != 0).then(|| draw(257) as i64 - 128);
                let vector = (draw(5) != 0).then_some(v.as_slice());
                doc(&ids[i / 8], (i % 8) as u64, at, vector)
            })
            .collect();
        for i in (1..rows.len()).rev() {
            rows.swap(i, draw(i as u64 + 1) as usize);
        }
        let index = VectorIndex::build(&rows, 7).unwrap();
        for _ in 0..16 {
            let query = &data[draw(1024) as usize];
            check(&index, &rows, query, draw(300) as i64 - 150);
        }
    }
}

#[test]
fn deep_disjoint_archive_outlives_buffers_and_supports_concurrent_readers() {
    let index = {
        let id = String::from("transient");
        let vector = vec![0.5, -2.];
        let rows: Vec<_> = (0..32_768)
            .map(|i| doc(&id, i, Some(i as i64), Some(&vector)))
            .collect();
        VectorIndex::build(&rows, 2).unwrap()
    };
    std::thread::scope(|s| {
        for offset in 0..4 {
            let index = &index;
            s.spawn(move || {
                for row in (offset..32_768).step_by(4) {
                    let hits = index.search(&[2., 1.], row as i64, 10).unwrap();
                    assert_eq!(hits, [Hit { row, score: -1. }]);
                }
            });
        }
    });
}
