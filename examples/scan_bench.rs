//! CPU-only streaming kernel benchmark. One warm-up, then one recorded
//! sample per case. Repeat the executable to interleave different builds.
//! Generation, reference scoring, I/O and Python overhead are outside timing.
use revision_index::scan::{Scanner, Window};
use revision_index::{Document, VectorIndex};
use std::hint::black_box;
use std::time::Instant;

const ROWS: usize = 8_192;
const D: usize = 384;
const K: usize = 10;
const BLOCK: usize = (1 << 20) / (D * 4);

struct Generator(u64);

impl Generator {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn floats(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| (self.next() >> 40) as f32 / 8_388_608.0 - 1.0)
            .collect()
    }
}

fn run(depth: usize, width: usize, paired: bool) {
    let mut rng = Generator(20261227);
    let vectors = rng.floats(ROWS * D);
    let ids: Vec<_> = (0..ROWS / depth).map(|i| format!("d{i:04}")).collect();
    let mut docs = Vec::new();
    let mut windows = Vec::new();
    for (row, vector) in vectors.as_chunks::<D>().0.iter().enumerate() {
        // A permutation breaks up adjacent revisions of the same ID.
        let slot = (104_729 * row + 12_345) % ROWS;
        let rank = slot / depth;
        let revision = slot % depth;
        let first = (revision * 1000 + (rank * 317) % 1000) as i64;
        docs.push(Document {
            id: &ids[rank],
            revision: revision as u64,
            available_at: Some(first),
            vector: Some(vector),
        });
        windows.push(Window {
            row,
            rank,
            first,
            last: if revision + 1 == depth {
                i64::MAX
            } else {
                first + 999
            },
            vector,
        });
    }
    // Paired queries ask for the same vector at a random tick and at the
    // final snapshot. Historical-only batches have no common latest cutoff.
    let mut queries = Vec::new();
    let mut times = Vec::new();
    while queries.len() < width {
        queries.push(rng.floats(D));
        times.push((rng.next() % (depth * 1000) as u64) as i64);
        if paired && queries.len() < width {
            queries.push(queries.last().unwrap().clone());
            times.push(i64::MAX);
        }
    }

    let index = VectorIndex::build(&docs, D).unwrap();
    let expected: Vec<_> = queries
        .iter()
        .zip(&times)
        .map(|(q, &t)| (index.count(t), index.search(q, t, K).unwrap()))
        .collect();
    for pass in 0..2 {
        let start = Instant::now();
        let mut scan = Scanner::new(black_box(&queries), &times, D, K).unwrap();
        for block in windows.chunks(BLOCK) {
            scan.push(black_box(block)).unwrap();
        }
        let results = black_box(scan.results());
        let elapsed = start.elapsed();
        assert_eq!(results, expected);
        for ((_, got), (_, reference)) in results.iter().zip(&expected) {
            for (a, b) in got.iter().zip(reference) {
                assert_eq!(a.score.to_bits(), b.score.to_bits());
            }
        }
        if pass == 1 {
            let matches: usize = results.iter().map(|r| r.0).sum();
            let kind = if paired { "paired" } else { "history" };
            println!("{kind},{depth},{width},{matches},{}", elapsed.as_nanos());
        }
    }
}

fn main() {
    println!("workload,versions_per_id,queries,visible_pairs,elapsed_ns");
    for depth in [1, 4, 64] {
        for width in [1, 7, 64, 127] {
            run(depth, width, false);
        }
        run(depth, 128, true);
        run(depth, 256, true);
    }
}
