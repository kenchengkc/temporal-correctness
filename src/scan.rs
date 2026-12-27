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

use crate::retrieval::{Candidate, validate};
use crate::{Hit, RetrievalError};
use std::collections::BinaryHeap;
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
    vector: Box<[f32]>,
    visible: usize,
    best: BinaryHeap<Candidate>,
}

impl Query {
    fn include(&mut self, window: &Window<'_>, k: usize) {
        self.visible += 1;
        if k == 0 {
            return;
        }
        let mut score = 0.0;
        for (&x, &y) in window.vector.iter().zip(&self.vector) {
            score += f64::from(x) * f64::from(y);
        }
        let candidate = Candidate {
            hit: Hit {
                row: window.row,
                score,
            },
            rank: window.rank,
        };
        if self.best.len() < k {
            self.best.push(candidate);
        } else if let Some(mut worst) = self.best.peek_mut()
            && candidate < *worst
        {
            *worst = candidate;
        }
    }
}

/// A single batch of queries. Memory grows with query data and returned
/// hits, independently of the number of input blocks and archive size.
#[derive(Debug)]
pub struct Scanner {
    dimension: usize,
    k: usize,
    queries: Vec<Query>,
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
        let mut work = Vec::with_capacity(queries.len());
        for (original, (query, &cutoff)) in queries.iter().zip(cutoffs).enumerate() {
            let vector = query.as_ref();
            validate(vector, dimension, None)?;
            work.push(Query {
                original,
                cutoff,
                vector: vector.into(),
                visible: 0,
                best: BinaryHeap::new(),
            });
        }
        work.sort_unstable_by_key(|q| (q.cutoff, q.original));
        Ok(Self {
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
        for window in block {
            let start = self.queries.partition_point(|q| q.cutoff < window.first);
            let rest = &mut self.queries[start..];
            let len = rest.partition_point(|q| q.cutoff <= window.last);
            for q in &mut rest[..len] {
                q.include(window, self.k);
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
            let hits = q
                .best
                .clone()
                .into_sorted_vec()
                .into_iter()
                .map(|c| c.hit)
                .collect();
            out[q.original] = (q.visible, hits);
        }
        out
    }
}
