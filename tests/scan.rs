use revision_index::scan::{ScanError, Scanner, Window};
use revision_index::{Document, Hit, RetrievalError, VectorIndex};

// Independent baseline: rebuild the entire candidate set, then sort by
// score and ID rank. Use a left fold rather than a compensated or tree sum.
fn reference(windows: &[Window<'_>], query: &[f32], cutoff: i64, k: usize) -> (usize, Vec<Hit>) {
    let mut found = Vec::new();
    for w in windows {
        if (w.first..=w.last).contains(&cutoff) {
            let score = w
                .vector
                .iter()
                .zip(query)
                .fold(0.0, |sum, (&a, &b)| sum + f64::from(a) * f64::from(b));
            found.push((w.rank, Hit { row: w.row, score }));
        }
    }
    found.sort_by(|(ra, a), (rb, b)| b.score.partial_cmp(&a.score).unwrap().then(ra.cmp(rb)));
    (
        found.len(),
        found.into_iter().map(|(_, h)| h).take(k).collect(),
    )
}

#[test]
fn every_partition_has_the_same_answer() {
    let windows: Vec<_> = [
        (3, 0, i64::MAX),
        (0, i64::MIN, -1),
        (5, -1, 0),
        (0, 0, i64::MAX),
        (1, i64::MAX, i64::MAX),
        (2, i64::MIN, i64::MIN),
        (4, -2, 2),
    ]
    .into_iter()
    .enumerate()
    .map(|(row, (rank, first, last))| Window {
        row,
        rank,
        first,
        last,
        vector: &[1.0],
    })
    .collect();
    // Delay one vector past its last visible tick. Another never becomes
    // searchable even at the largest cutoff. Keep the row numbers unchanged.
    let ready = [
        Some(0),
        Some(-1),
        Some(1),
        None,
        Some(i64::MAX),
        Some(i64::MIN),
        Some(-2),
    ];
    let searchable: Vec<_> = windows
        .iter()
        .zip(ready)
        .filter_map(|(&w, tick)| {
            let first = tick?;
            (first <= w.last).then_some(Window { first, ..w })
        })
        .collect();
    let cutoffs = [i64::MAX, 0, -1, i64::MIN, -1, 1, 0, 2, 3];
    let queries = [
        [1.0],
        [0.0],
        [-1.0],
        [0.0],
        [2.0],
        [1.0],
        [1.0],
        [-1.0],
        [1.0],
    ];
    for k in [0, 1, 3, usize::MAX] {
        let answers: Vec<_> = queries
            .iter()
            .zip(cutoffs)
            .map(|(q, t)| reference(&windows, q, t, k))
            .collect();
        let ready_answers: Vec<_> = queries
            .iter()
            .zip(cutoffs)
            .map(|(q, t)| reference(&searchable, q, t, k))
            .collect();
        for mask in 0..(1 << (windows.len() - 1)) {
            let mut scan = Scanner::new(&queries, &cutoffs, 1, k).unwrap();
            let mut paired = Scanner::new(&queries, &cutoffs, 1, k).unwrap();
            let mut start = 0;
            for i in 1..=windows.len() {
                if i == windows.len() || mask & (1 << (i - 1)) != 0 {
                    let block = &windows[start..i];
                    scan.push(block).unwrap();
                    if block.iter().all(|w| ready[w.row] == Some(w.first)) {
                        paired.push(block).unwrap();
                    } else {
                        paired.push_with_readiness(block, &ready[start..i]).unwrap();
                    }
                    start = i;
                }
            }
            assert_eq!(scan.results(), answers, "k={k}, mask={mask}");
            scan.push(&[]).unwrap();
            assert_eq!(scan.results(), answers);
            assert_eq!(scan.searchable_results(), answers);
            assert_eq!(paired.results(), answers);
            assert_eq!(
                paired.searchable_results(),
                ready_answers,
                "k={k}, mask={mask}"
            );
        }
    }
}

#[test]
fn rejected_blocks_do_not_mutate_saved_hits_or_counts() {
    let mut scan = Scanner::new(&[[1.0], [-1.0]], &[2, 3], 1, 1).unwrap();
    let base = Window {
        row: 5,
        rank: 10,
        first: 2,
        last: 3,
        vector: &[0.0],
    };
    scan.push(&[base]).unwrap();
    let original = scan.results();
    let replacement = Window {
        row: 0,
        rank: 0,
        vector: &[1.0],
        ..base
    };
    for wrong in [&[][..], &[Some(2), None]] {
        assert!(scan.push_with_readiness(&[replacement], wrong).is_err());
        assert_eq!(scan.results(), original);
        assert_eq!(scan.searchable_results(), original);
    }
    // The invalid row is invisible to both queries. It must still be rejected.
    let bad = Window {
        row: usize::MAX,
        rank: 3,
        first: 4,
        last: 4,
        ..base
    };
    for invalid in [
        Window {
            vector: &[f32::INFINITY],
            ..bad
        },
        Window {
            vector: &[f32::NAN],
            ..bad
        },
        Window { vector: &[], ..bad },
        Window {
            vector: &[1.0, 2.0],
            ..bad
        },
        Window { first: 5, ..bad },
    ] {
        let error = scan.push(&[replacement, invalid]).unwrap_err();
        assert!(error.to_string().contains(&usize::MAX.to_string()));
        assert!(
            scan.push_with_readiness(&[replacement, invalid], &[Some(2), None])
                .is_err()
        );
        assert_eq!(scan.results(), original);
        assert_eq!(scan.searchable_results(), original);
    }
    scan.push(&[replacement]).unwrap();
    assert_eq!(
        scan.results(),
        [
            (2, vec![Hit { row: 0, score: 1.0 }]),
            (2, vec![Hit { row: 5, score: 0.0 }]),
        ]
    );
}

#[test]
fn validate_empty_and_count_only_workloads() {
    assert!(matches!(
        Scanner::new(&[[0.0]], &[], 1, 1),
        Err(ScanError::Misaligned { .. })
    ));
    assert!(matches!(
        Scanner::new(&[[]], &[0], 0, usize::MAX),
        Err(ScanError::Vector(RetrievalError::ZeroDimension))
    ));
    assert!(Scanner::new(&[[f32::NAN]], &[0], 1, 0).is_err());
    assert!(Scanner::new(&[[1.0, 2.0]], &[0], 1, 0).is_err());
    let mut scan = Scanner::new(&[] as &[[f32; 1]], &[], 1, usize::MAX).unwrap();
    let row = Window {
        row: 1,
        rank: 0,
        first: 0,
        last: 1,
        vector: &[0.0],
    };
    scan.push(&[row]).unwrap();
    assert!(
        scan.push(&[Window {
            vector: &[f32::NEG_INFINITY],
            ..row
        }])
        .is_err()
    );
    assert!(scan.results().is_empty());

    let mut counts = Scanner::new(&[[0.0]; 2], &[0, 1], 1, 0).unwrap();
    assert_eq!(counts.results(), [(0, vec![]), (0, vec![])]);
    counts.push(&[row]).unwrap();
    assert_eq!(counts.results(), [(1, vec![]), (1, vec![])]);
}

#[test]
fn varying_batch_widths_match_full_sort_and_interval_tree() {
    let mut state = 0x7a53_00e9_0304_051fu64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let names: Vec<_> = (0..43).map(|i| format!("doc-{i:03}")).collect();
    for d in [1, 2, 7, 8, 9, 17, 65, 384] {
        let mut coords = || {
            (0..d)
                .map(|_| match next() % 19 {
                    0 => f32::MAX,
                    1 => -f32::MAX,
                    2 => f32::from_bits(1),
                    3 => -0.0,
                    4 => 1.0,
                    _ => (next() as i32) as f32 / 1.0e8,
                })
                .collect::<Vec<f32>>()
        };
        let queries: Vec<_> = (0..65).map(|_| coords()).collect();
        let docs: Vec<_> = (0..names.len() * 3).map(|_| coords()).collect();
        let starts: Vec<_> = (0..docs.len())
            .map(|i| 20 * (i % 3) as i64 + (next() % 18) as i64)
            .collect();
        let input: Vec<_> = docs
            .iter()
            .enumerate()
            .map(|(i, v)| Document {
                id: &names[i / 3],
                revision: (i % 3) as u64,
                available_at: Some(starts[i]),
                vector: Some(v),
            })
            .collect();
        let index = VectorIndex::build(&input, d).unwrap();
        let mut windows: Vec<_> = docs
            .iter()
            .enumerate()
            .map(|(i, v)| Window {
                row: i,
                rank: i / 3,
                vector: v,
                first: starts[i],
                last: if i % 3 == 2 {
                    i64::MAX
                } else {
                    starts[i + 1] - 1
                },
            })
            .collect();
        for i in 1..windows.len() {
            windows.swap(i, (next() as usize) % (i + 1));
        }
        let ready: Vec<_> = starts
            .iter()
            .enumerate()
            .map(|(i, &t)| (i % 5 != 0).then_some(t + (i % 13) as i64))
            .collect();
        let cutoffs: Vec<_> = (0..queries.len())
            .map(|i| match i % 7 {
                0 | 4 => i64::MAX,
                5 => i64::MIN,
                _ => (next() % 60) as i64,
            })
            .collect();
        for width in [1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65] {
            let k = 1 + (next() as usize) % 48;
            let mut scan = Scanner::new(&queries[..width], &cutoffs[..width], d, k).unwrap();
            let mut paired = Scanner::new(&queries[..width], &cutoffs[..width], d, k).unwrap();
            for block in windows.chunks(1 + (next() as usize) % 19) {
                scan.push(block).unwrap();
                let ticks: Vec<_> = block.iter().map(|w| ready[w.row]).collect();
                paired.push_with_readiness(block, &ticks).unwrap();
            }
            let results = scan.results();
            assert_eq!(paired.results(), results);
            let searchable = paired.searchable_results();
            assert_eq!(results.len(), width);
            for (i, (visible, hits)) in results.into_iter().enumerate() {
                let t = cutoffs[i];
                let q = &queries[i];
                let (expected_count, mut all) = reference(&windows, q, t, usize::MAX);
                assert_eq!(visible, expected_count);
                assert_eq!(hits, all[..k.min(all.len())]);
                assert_eq!(hits, index.search(q, t, k).unwrap());
                for (actual, expected) in hits.iter().zip(&all) {
                    assert_eq!(actual.score.to_bits(), expected.score.to_bits());
                }
                all.retain(|h| ready[h.row].is_some_and(|tick| tick <= t));
                let count = all.len();
                all.truncate(k);
                assert_eq!(searchable[i], (count, all));
                assert_eq!(
                    searchable[i].1,
                    index.search_with_readiness(q, t, k, &ready).unwrap().1
                );
            }
        }
    }
}

#[test]
fn every_cutoff_slice_across_two_tiles_and_a_tail_preserves_addition_order() {
    // Each interval selects one contiguous slice after sorting the queries.
    // Multiplication by seven permutes the 17 inputs so output order also matters.
    let times: Vec<_> = (0..17).map(|i| (i * 7) % 17).collect();
    let queries: Vec<_> = times.iter().map(|&t| [1.0, 1.0, 1.0, t as f32]).collect();
    let mut scan = Scanner::new(&queries, &times, 4, usize::MAX).unwrap();
    drop(queries);
    let mut row = 0;
    for first in 0..17 {
        for last in first..17 {
            // (large + 1) - large rounds to zero, whereas (large - large)
            // + 1 is one. Reassociation would change the exact result.
            let vector = [1.0e25, 1.0, -1.0e25, 1.0];
            scan.push(&[Window {
                row,
                rank: row,
                first,
                last,
                vector: &vector,
            }])
            .unwrap();
            row += 1;
        }
    }
    for (tick, (visible, hits)) in times.into_iter().zip(scan.results()) {
        let combinations = (tick + 1) * (17 - tick);
        assert_eq!(visible, combinations as usize);
        assert_eq!(hits.len(), visible);
        assert!(
            hits.iter()
                .all(|h| h.score.to_bits() == (tick as f64).to_bits())
        );
        assert!(hits.windows(2).all(|pair| pair[0].row < pair[1].row));
    }
}
