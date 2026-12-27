//! Compare scalar and batched historical lookups on the same persistent tree.
//! Run with cargo run --release --example locality
use revision_index::{History, Revision};
use std::hint::black_box;
use std::time::Instant;

type Probe = (&'static str, i64, i64);

fn measure(run: impl FnOnce() -> Vec<Option<usize>>) -> (Vec<Option<usize>>, f64) {
    let start = Instant::now();
    let results = black_box(run());
    (results, start.elapsed().as_secs_f64() * 1000.)
}

fn compare(h: &History, order: &str, probes: &[Probe]) {
    let scalar = || {
        probes
            .iter()
            .map(|&(key, end, at)| h.lookup(key, end, at))
            .collect()
    };
    let grouped = || h.lookup_many(probes.iter().copied());
    let mut direct = Vec::new();
    let mut batched = Vec::new();
    // Alternate execution order. Discard the first pair as warm-up.
    for i in 0..8 {
        let ((x, a), (y, b)) = if i % 2 == 0 {
            (measure(scalar), measure(grouped))
        } else {
            let second = measure(grouped);
            (measure(scalar), second)
        };
        assert_eq!(x, y);
        if i > 0 {
            direct.push(a);
            batched.push(b);
        }
    }
    direct.sort_by(f64::total_cmp);
    batched.sort_by(f64::total_cmp);
    println!(
        "{order}, {}, {:.3}, {:.3}",
        probes.len(),
        direct[3],
        batched[3]
    );
}

fn main() {
    let ids: Vec<_> = (0..262_144).map(|i| i.to_string()).collect();
    let rows: Vec<_> = ids
        .iter()
        .enumerate()
        .flat_map(|(i, id)| {
            (0..4).map(move |revision| Revision {
                entity: "hot",
                event_id: id,
                revision,
                event_time: i as i64 * 8,
                available_at: Some(i as i64 * 8 + 1 + revision as i64 * 3),
                deleted: revision == 3 && i % 7 == 0,
                value: None,
            })
        })
        .collect();
    let h = History::build(&rows).unwrap();
    // Fixed pseudo-random probe order, then exactly the same probes in
    // chronological order to expose sorting overhead on a favorable input.
    let mut state = 20261227_u64;
    let mut probes: Vec<Probe> = (0..1_000_000)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let known = (state >> 43) as i64;
            let cutoff = known - ((state >> 32) & 255) as i64;
            ("hot", cutoff, known)
        })
        .collect();
    println!("order, queries, scalar_median_ms, batch_median_ms");
    compare(&h, "shuffled", &probes);
    probes.sort_unstable_by_key(|p| p.2);
    compare(&h, "sorted", &probes);
}
