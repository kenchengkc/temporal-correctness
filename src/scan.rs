//! Exact retrieval in one pass over blocks of precomputed visibility windows.
//!
//! The caller resolves versions and deletions into disjoint windows for
//! each document. A scan retains the queries and their best hits so far.
//! Blocks may be discarded immediately after [`Scanner::push`] returns.
//!
//! ```
//! use revision_index::Hit;
//! use revision_index::scan::{Scanner, Window};
//!
//! let mut scan = Scanner::new(&[[1., 0.], [1., 0.]], &[4, 5], 2, 1)?;
//! scan.push(&[Window { row: 2, rank: 0, first: 1, last: 4, vector: &[0.5, 0.] }])?;
//! scan.push(&[Window { row: 3, rank: 0, first: 5, last: i64::MAX, vector: &[1., 0.] }])?;
//! assert_eq!(scan.results(), vec![
//!     (1, vec![Hit { row: 2, score: 0.5 }]),
//!     (1, vec![Hit { row: 3, score: 1.0 }]),
//! ]);
//! # Ok::<(), revision_index::scan::ScanError>(())
//! ```

use crate::retrieval::{Candidate, Rankings, validate};
use crate::{Hit, RetrievalError};
use std::fmt;

/// One live document revision, including both endpoints. The ID rank must
/// be global across blocks, increasing in lexicographic order of UTF-8 IDs.
#[derive(Debug, Clone, Copy)]
pub struct Window<'a> {
    pub row: usize,
    pub rank: usize,
    pub first: i64,
    pub last: i64,
    pub vector: &'a [f32],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScanError {
    Vector(RetrievalError),
    Misaligned { queries: usize, cutoffs: usize },
    ReversedWindow { row: usize },
    TooManyWindows,
}

impl fmt::Display for ScanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Vector(e) => e.fmt(f),
            Self::Misaligned { queries, cutoffs } => {
                write!(
                    f,
                    "query and cutoff lengths differ ({queries} and {cutoffs})"
                )
            }
            Self::ReversedWindow { row } => write!(f, "reversed visibility window at row {row}"),
            Self::TooManyWindows => write!(f, "window count exceeds usize"),
        }
    }
}

impl std::error::Error for ScanError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Vector(e) => Some(e),
            _ => None,
        }
    }
}

impl From<RetrievalError> for ScanError {
    fn from(e: RetrievalError) -> Self {
        Self::Vector(e)
    }
}

#[derive(Debug)]
struct Query {
    original: usize,
    cutoff: i64,
    visible: usize,
    searchable: usize,
    best: Rankings,
}

impl Query {
    fn include(&mut self, window: &Window<'_>, k: usize, score: f64, ready_at: Option<i64>) {
        self.visible += 1;
        let ready = ready_at.is_some_and(|t| t <= self.cutoff);
        self.searchable += usize::from(ready);
        let candidate = Candidate {
            hit: Hit {
                row: window.row,
                score,
            },
            rank: window.rank,
        };
        self.best.include(candidate, ready, k);
    }
}

// Vectorize across queries, never across coordinates. That keeps every
// dot product in the same binary64 addition order as the scalar index.
const LANES: usize = 8;

fn score(
    tile: &[[f32; LANES]],
    lane: usize,
    group: &mut [Query],
    window: &Window<'_>,
    k: usize,
    ready_at: Option<i64>,
) {
    // Cutoffs may split a tile at either end. Dispatch once per tile so
    // the innermost loop always has a statically known length.
    fn group_dot<const N: usize>(
        tile: &[[f32; LANES]],
        lane: usize,
        window: &Window<'_>,
    ) -> [f64; LANES] {
        assert!(lane <= LANES - N);
        let mut totals = [0.0; LANES];
        for (&x, row) in window.vector.iter().zip(tile) {
            for j in 0..N {
                totals[j] += f64::from(x) * f64::from(row[lane + j]);
            }
        }
        totals
    }
    let scores = match group.len() {
        8 => group_dot::<8>(tile, lane, window),
        7 => group_dot::<7>(tile, lane, window),
        6 => group_dot::<6>(tile, lane, window),
        5 => group_dot::<5>(tile, lane, window),
        4 => group_dot::<4>(tile, lane, window),
        3 => group_dot::<3>(tile, lane, window),
        2 => group_dot::<2>(tile, lane, window),
        1 => group_dot::<1>(tile, lane, window),
        _ => unreachable!("nonempty query group within one tile"),
    };
    for (q, score) in group.iter_mut().zip(scores) {
        q.include(window, k, score, ready_at);
    }
}

/// A single batch of queries. Memory grows with query data and returned
/// hits, independently of the number of input blocks and archive size.
#[derive(Debug)]
pub struct Scanner {
    dimension: usize,
    k: usize,
    queries: Vec<Query>,
    matrix: Vec<[f32; LANES]>,
    processed: usize,
}

impl Scanner {
    /// Copy the queries. Coordinates must be finite, including when k is zero.
    pub fn new(
        queries: &[impl AsRef<[f32]>],
        cutoffs: &[i64],
        dimension: usize,
        k: usize,
    ) -> Result<Self, ScanError> {
        if dimension == 0 {
            return Err(RetrievalError::ZeroDimension.into());
        }
        if queries.len() != cutoffs.len() {
            return Err(ScanError::Misaligned {
                queries: queries.len(),
                cutoffs: cutoffs.len(),
            });
        }
        let vectors: Vec<&[f32]> = queries.iter().map(AsRef::as_ref).collect();
        let mut work = Vec::with_capacity(queries.len());
        for (original, (&vector, &cutoff)) in vectors.iter().zip(cutoffs).enumerate() {
            validate(vector, dimension, None)?;
            work.push(Query {
                original,
                cutoff,
                visible: 0,
                searchable: 0,
                best: Rankings::default(),
            });
        }
        work.sort_unstable_by_key(|q| (q.cutoff, q.original));
        let mut matrix = Vec::new();
        if k != 0 {
            let rows = work
                .len()
                .div_ceil(LANES)
                .checked_mul(dimension)
                .ok_or(RetrievalError::TooManyValues)?;
            matrix
                .try_reserve_exact(rows)
                .map_err(|_| RetrievalError::TooManyValues)?;
            // Each tile holds adjacent queries in cutoff order. A row holds
            // one coordinate from each query. Unused lanes are never scored.
            matrix.resize(rows, [0.0; LANES]);
            for (group, tile) in work.chunks(LANES).zip(matrix.chunks_exact_mut(dimension)) {
                for (lane, q) in group.iter().enumerate() {
                    for (row, &value) in tile.iter_mut().zip(vectors[q.original]) {
                        row[lane] = value;
                    }
                }
            }
        }
        Ok(Self {
            matrix,
            dimension,
            k,
            queries: work,
            processed: 0,
        })
    }

    /// Add a block in any order. A rejected block leaves all results unchanged.
    /// Each window must occur exactly once, and windows for the same rank
    /// must never overlap. Validating those cross-block invariants is the
    /// responsibility of the archive writer.
    pub fn push(&mut self, block: &[Window<'_>]) -> Result<(), ScanError> {
        self.push_block(block, None)
    }

    /// Push one readiness tick per window, in block order. None means
    /// pending throughout the window. Windows added by [`Self::push`] are
    /// searchable from their first tick. Both kinds contribute to [`Self::results`].
    pub fn push_with_readiness(
        &mut self,
        block: &[Window<'_>],
        ready_at: &[Option<i64>],
    ) -> Result<(), ScanError> {
        if ready_at.len() != block.len() {
            return Err(RetrievalError::ReadinessLength {
                expected: block.len(),
                actual: ready_at.len(),
            }
            .into());
        }
        self.push_block(block, Some(ready_at))
    }

    fn push_block(
        &mut self,
        block: &[Window<'_>],
        ready_at: Option<&[Option<i64>]>,
    ) -> Result<(), ScanError> {
        let processed = self
            .processed
            .checked_add(block.len())
            .ok_or(ScanError::TooManyWindows)?;
        for window in block {
            if window.first > window.last {
                return Err(ScanError::ReversedWindow { row: window.row });
            }
            validate(window.vector, self.dimension, Some(window.row))?;
        }
        self.processed = processed;
        // One contiguous slice of time-sorted queries sees each window.
        // Both bounds use direct comparisons, including the largest tick.
        for (i, window) in block.iter().enumerate() {
            let tick = ready_at.map_or(Some(window.first), |times| times[i]);
            let start = self.queries.partition_point(|q| q.cutoff < window.first);
            let rest = &mut self.queries[start..];
            let len = rest.partition_point(|q| q.cutoff <= window.last);
            if self.k == 0 {
                for q in &mut rest[..len] {
                    q.visible += 1;
                    q.searchable += usize::from(tick.is_some_and(|t| t <= q.cutoff));
                }
                continue;
            }
            let mut active = &mut rest[..len];
            let mut cursor = start;
            while !active.is_empty() {
                let lane = cursor % LANES;
                let n = active.len().min(LANES - lane);
                let offset = (cursor / LANES) * self.dimension;
                let tile = &self.matrix[offset..offset + self.dimension];
                let (group, remaining) = active.split_at_mut(n);
                score(tile, lane, group, window, self.k, tick);
                active = remaining;
                cursor += n;
            }
        }
        Ok(())
    }

    /// Snapshot (visible count, best hits) pairs in the original query order.
    /// Returned hits have the same exact score and ordering as [`crate::VectorIndex`].
    /// More windows may be pushed after taking a snapshot.
    pub fn results(&self) -> Vec<(usize, Vec<Hit>)> {
        let mut out = vec![(0, Vec::new()); self.queries.len()];
        for q in &self.queries {
            out[q.original] = (q.visible, q.best.clone().published(self.k));
        }
        out
    }

    /// Count and rank only visible windows whose vectors were ready at the cutoff.
    pub fn searchable_results(&self) -> Vec<(usize, Vec<Hit>)> {
        let mut out = vec![(0, Vec::new()); self.queries.len()];
        for q in &self.queries {
            out[q.original] = (q.searchable, q.best.searchable());
        }
        out
    }
}
