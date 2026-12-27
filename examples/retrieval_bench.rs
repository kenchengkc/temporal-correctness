//! Exact CPU retrieval on changing snapshots. This executable is deliberately
//! separate from tests. Run cargo run --locked --release --example retrieval_bench
//! and redirect standard output to a fresh CSV.
use revision_index::{Document, Hit, VectorIndex};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::hint::black_box;
use std::time::Instant;

const IDS: usize = 2048;
const QUERIES: usize = 96;
const K: usize = 10;
const SEED: u64 = 20261227;
const TICKS: usize = 1024;

struct Generator(u64);

impl Generator {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn shuffle<T>(&mut self, values: &mut [T]) {
        for i in (1..values.len()).rev() {
            values.swap(i, self.next() as usize % (i + 1));
        }
    }

    fn matrix(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| (self.next() >> 40) as f32 / 8_388_608. - 1.)
            .collect()
    }
}

// Every document has the same number of consecutive, live revisions. Source
// rows are grouped by lexical ID and sorted by increasing revision and time.
// That makes one predecessor search per ID sufficient for this baseline.
struct Archive {
    revisions: usize,
    releases: Vec<i64>,
    data: Vec<f32>,
}

impl Archive {
    fn new(revisions: usize, width: usize) -> Self {
        let mut order: Vec<_> = (0..IDS).collect();
        Generator(SEED).shuffle(&mut order);
        let mut releases = Vec::with_capacity(IDS * revisions);
        for i in order {
            let first = i * TICKS;
            let remaining = IDS * TICKS - first;
            for r in 0..revisions {
                releases.push((first + r * remaining / revisions) as i64);
            }
        }
        let data = Generator(SEED + 1).matrix(releases.len() * width);
        Self {
            revisions,
            releases,
            data,
        }
    }

    fn index(&self, width: usize) -> (VectorIndex, f64) {
        let ids: Vec<_> = (0..IDS).map(|i| format!("doc-{i:04}")).collect();
        let rows: Vec<_> = self
            .releases
            .iter()
            .zip(self.data.chunks_exact(width))
            .enumerate()
            .map(|(i, (&at, vector))| Document {
                id: &ids[i / self.revisions],
                revision: (i % self.revisions) as u64,
                available_at: Some(at),
                vector: Some(vector),
            })
            .collect();
        let start = Instant::now();
        let index = VectorIndex::build(&rows, width).unwrap();
        let ms = start.elapsed().as_secs_f64() * 1000.;
        assert_eq!(index.stats().versions, rows.len());
        (index, ms)
    }

    fn predecessor(&self, q: &[f32], cutoff: i64) -> Vec<Hit> {
        let mut best = BinaryHeap::new();
        for (id, times) in self.releases.chunks_exact(self.revisions).enumerate() {
            let end = times.partition_point(|&t| t <= cutoff);
            if end == 0 {
                continue;
            }
            let row = id * self.revisions + end - 1;
            let offset = row * q.len();
            let vector = &self.data[offset..offset + q.len()];
            let mut score = 0.;
            for (&a, &b) in vector.iter().zip(q) {
                score += f64::from(a) * f64::from(b);
            }
            let item = Ranked(Hit { row, score });
            if best.len() < K {
                best.push(item);
            } else if let Some(mut worst) = best.peek_mut()
                && item < *worst
            {
                *worst = item;
            }
        }
        best.into_sorted_vec().into_iter().map(|x| x.0).collect()
    }
}

// Row order breaks ties by document ID because each ID contributes at most
// one row. All products and partial sums of synthetic data are finite.
#[derive(Debug, PartialEq)]
struct Ranked(Hit);

impl Eq for Ranked {}
impl Ord for Ranked {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .0
            .score
            .partial_cmp(&self.0.score)
            .unwrap()
            .then_with(|| self.0.row.cmp(&other.0.row))
    }
}
impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct Queries {
    vectors: Vec<f32>,
    cutoffs: Vec<i64>,
    width: usize,
}

impl Queries {
    fn new(width: usize) -> Self {
        // Distinct first releases in the latter half of the archive. Visible
        // counts vary across queries and are identical across churn levels.
        let mut cutoffs: Vec<_> = (0..QUERIES)
            .map(|i| {
                let slot = IDS / 2 + (2 * i + 1) * IDS / (4 * QUERIES);
                (TICKS * slot) as i64
            })
            .collect();
        Generator(SEED + 2).shuffle(&mut cutoffs);
        let vectors = Generator(SEED + 3).matrix(QUERIES * width);
        Self {
            vectors,
            cutoffs,
            width,
        }
    }

    fn time(&self, search: impl Fn(&[f32], i64) -> Vec<Hit>) -> (Vec<Vec<Hit>>, f64) {
        let start = Instant::now();
        let answers = black_box(
            self.vectors
                .chunks_exact(self.width)
                .zip(&self.cutoffs)
                .map(|(q, &at)| search(q, at))
                .collect(),
        );
        (answers, start.elapsed().as_secs_f64() * 1000.)
    }
}

fn run(width: usize, revisions: usize) {
    let archive = Archive::new(revisions, width);
    let (index, build) = archive.index(width);
    let queries = Queries::new(width);
    let mut live = 0;
    for &at in &queries.cutoffs {
        let count = index.count(at);
        assert_eq!(count, at as usize / TICKS + 1);
        live += count;
    }
    let scan = || queries.time(|q, t| archive.predecessor(q, t));
    let tree = || queries.time(|q, t| index.search(q, t, K).unwrap());
    for sample in 0..=7 {
        let (first, (a, scan_ms), (b, tree_ms)) = if sample % 2 == 0 {
            ("predecessor", scan(), tree())
        } else {
            let b = tree();
            ("tree", scan(), b)
        };
        assert_eq!(a, b);
        if sample > 0 {
            println!(
                "{width},{IDS},{revisions},{QUERIES},{K},{live},{build:.3},{sample},{first},{scan_ms:.3},{tree_ms:.3}"
            );
        }
    }
}

fn main() {
    // 64 revisions place the same ID-relative position at a page-aligned
    // stride for all three widths. Use an adjacent count to test sensitivity.
    let levels: &[usize] = match std::env::args().nth(1).as_deref() {
        None => &[1, 8, 64],
        Some("--adjacent") => &[63],
        _ => panic!("usage: retrieval_bench [--adjacent]"),
    };
    println!(
        "dimension,ids,revisions_per_id,queries,k,visible_total,build_ms,sample,first,predecessor_ms,tree_ms"
    );
    for width in [128, 384, 768] {
        for &revisions in levels {
            run(width, revisions);
        }
    }
}
