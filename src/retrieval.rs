use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::fmt;
use std::ops::Range;

/// One revision of a document or chunk. A missing vector deletes the ID.
/// A missing release time excludes this revision at every cutoff.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Document<'a> {
    pub id: &'a str,
    pub revision: u64,
    pub available_at: Option<i64>,
    pub vector: Option<&'a [f32]>,
}

/// An original zero-based row position and its unnormalized inner product.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    pub row: usize,
    pub score: f64,
}

/// A row of None in a vector error means the query itself was invalid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetrievalError {
    ZeroDimension,
    ReadinessLength {
        expected: usize,
        actual: usize,
    },
    EmptyId {
        row: usize,
    },
    Duplicate {
        first: usize,
        other: usize,
    },
    Dimension {
        row: Option<usize>,
        expected: usize,
        actual: usize,
    },
    NonFinite {
        row: Option<usize>,
        coordinate: usize,
    },
    TooManyValues,
}

impl fmt::Display for RetrievalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension => write!(f, "dimension must be positive"),
            Self::ReadinessLength { expected, actual } => {
                write!(f, "expected {expected} readiness entries, got {actual}")
            }
            Self::EmptyId { row } => write!(f, "empty document ID at row {row}"),
            Self::Duplicate { first, other } => {
                write!(f, "duplicate document revision at rows {first} and {other}")
            }
            Self::Dimension {
                row,
                expected,
                actual,
            } => {
                write!(f, "expected dimension {expected}, got {actual}")?;
                location(f, *row)
            }
            Self::NonFinite { row, coordinate } => {
                write!(f, "non-finite vector coordinate {coordinate}")?;
                location(f, *row)
            }
            Self::TooManyValues => write!(f, "cannot allocate the vector matrix"),
        }
    }
}

fn location(f: &mut fmt::Formatter<'_>, row: Option<usize>) -> fmt::Result {
    match row {
        Some(i) => write!(f, " at row {i}"),
        None => write!(f, " in query"),
    }
}

impl std::error::Error for RetrievalError {}

pub(crate) fn validate(
    v: &[f32],
    expected: usize,
    row: Option<usize>,
) -> Result<(), RetrievalError> {
    if v.len() != expected {
        return Err(RetrievalError::Dimension {
            row,
            expected,
            actual: v.len(),
        });
    }
    // Reducing over all coordinates lets the compiler vectorize the valid
    // case. Locate the first bad coordinate only to report a precise error.
    if !v.iter().fold(true, |ok, x| ok & x.is_finite()) {
        let coordinate = v.iter().position(|x| !x.is_finite()).unwrap();
        return Err(RetrievalError::NonFinite { row, coordinate });
    }
    Ok(())
}

/// Retained logical counts. Only revisions with a nonempty live window take
/// up space in the vector matrix. Each such window has two endpoint postings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetrievalStats {
    pub rows: usize,
    pub dimension: usize,
    pub unknown: usize,
    pub versions: usize,
    pub postings: usize,
}

#[derive(Debug, Clone, Copy)]
struct Start {
    first: i64,
    row: usize,
    rank: usize,
}

#[derive(Debug, Clone, Copy)]
struct End {
    last: i64,
    slot: usize,
}

struct Window {
    start: Start,
    last: i64,
}

// Descending revision order makes the earliest known release of *any* higher
// revision the exclusive end. Tombstones participate even though never scored.
fn windows(rows: &[Document<'_>]) -> Result<Vec<Window>, RetrievalError> {
    let mut order: Vec<_> = (0..rows.len()).collect();
    order.sort_unstable_by_key(|&i| (rows[i].id, Reverse(rows[i].revision), i));
    let mut live = Vec::new();
    for (rank, group) in order
        .chunk_by(|&a, &b| rows[a].id == rows[b].id)
        .enumerate()
    {
        let mut end = None;
        for (i, &row) in group.iter().enumerate() {
            let d = rows[row];
            if i > 0 && d.revision == rows[group[i - 1]].revision {
                return Err(RetrievalError::Duplicate {
                    first: group[i - 1],
                    other: row,
                });
            }
            let Some(first) = d.available_at else {
                continue;
            };
            if end.is_some_and(|t| t <= first) {
                continue;
            }
            if d.vector.is_some() {
                live.push(Window {
                    start: Start { first, row, rank },
                    // end > first, so subtracting one cannot underflow. No
                    // synthetic MAX+1 sentinel is needed for open intervals.
                    last: end.map_or(i64::MAX, |t| t - 1),
                });
            }
            end = Some(first);
        }
    }
    live.sort_unstable_by_key(|w| w.start.first);
    Ok(live)
}

// Each window belongs to exactly one node, the first center it contains.
// In either endpoint order the visible windows at this node form a prefix.
#[derive(Debug)]
struct Node {
    center: i64,
    slots: Range<usize>,
    left: Option<usize>,
    right: Option<usize>,
}

/// Exact top-k retrieval over immutable document histories.
///
/// Each ID contributes only its highest released revision at the cutoff,
/// provided that revision is live. Use the same embedding space and tick
/// unit throughout. The index owns its data and retains no ID strings.
///
/// ```
/// use revision_index::{Document, Hit, VectorIndex};
/// let original = Document {
///     id: "a", revision: 0, available_at: Some(1), vector: Some(&[1., 2.]),
/// };
/// let removed = Document {
///     revision: 1, available_at: Some(2), vector: None, ..original
/// };
/// let index = VectorIndex::build(&[original, removed], 2)?;
/// assert_eq!(index.search(&[1., 1.], 1, 5)?, [Hit { row: 0, score: 3. }]);
/// assert_eq!(index.count(2), 0);
/// # Ok::<(), revision_index::RetrievalError>(())
/// ```
#[derive(Debug)]
pub struct VectorIndex {
    stats: RetrievalStats,
    nodes: Vec<Node>,
    starts: Vec<Start>,
    ends: Vec<End>,
    data: Vec<f32>,
}

impl VectorIndex {
    /// Require unique (ID, revision) pairs, a positive dimension and finite
    /// vectors of that width, including unknown and shadowed revisions.
    pub fn build(rows: &[Document<'_>], dimension: usize) -> Result<Self, RetrievalError> {
        if dimension == 0 {
            return Err(RetrievalError::ZeroDimension);
        }
        let mut unknown = 0;
        for (row, d) in rows.iter().enumerate() {
            if d.id.is_empty() {
                return Err(RetrievalError::EmptyId { row });
            }
            if let Some(v) = d.vector {
                validate(v, dimension, Some(row))?;
            }
            unknown += usize::from(d.available_at.is_none());
        }

        let mut live = windows(rows)?;
        let versions = live.len();
        let stats = RetrievalStats {
            rows: rows.len(),
            dimension,
            unknown,
            versions,
            postings: 2 * versions,
        };
        let mut index = Self {
            stats,
            nodes: Vec::new(),
            starts: Vec::with_capacity(versions),
            ends: Vec::with_capacity(versions),
            data: Vec::new(),
        };
        let values = versions
            .checked_mul(dimension)
            .ok_or(RetrievalError::TooManyValues)?;
        index
            .data
            .try_reserve_exact(values)
            .map_err(|_| RetrievalError::TooManyValues)?;
        index.insert(&mut live, rows);
        Ok(index)
    }

    // Input sorted by start. Median start bounds both child sizes by n/2.
    // The partition preserves the order of items moved into the left child.
    fn insert(&mut self, live: &mut [Window], rows: &[Document<'_>]) -> Option<usize> {
        let center = live.get(live.len() / 2)?.start.first;
        let boundary = live.partition_point(|w| w.start.first <= center);
        let (prefix, right) = live.split_at_mut(boundary);
        let mut n = 0;
        for i in 0..prefix.len() {
            if prefix[i].last < center {
                prefix.swap(n, i);
                n += 1;
            }
        }
        let (left, crossing) = prefix.split_at_mut(n);
        crossing.sort_unstable_by_key(|w| (w.start.first, w.start.rank));

        let begin = self.starts.len();
        for window in crossing {
            self.ends.push(End {
                last: window.last,
                slot: self.starts.len(),
            });
            self.starts.push(window.start);
            self.data
                .extend_from_slice(rows[window.start.row].vector.expect("live window"));
        }
        self.ends[begin..].sort_unstable_by_key(|e| (Reverse(e.last), e.slot));
        let slots = begin..self.starts.len();
        let left = self.insert(left, rows);
        let right = self.insert(right, rows);
        self.nodes.push(Node {
            center,
            slots,
            left,
            right,
        });
        Some(self.nodes.len() - 1)
    }

    // Output-sensitive traversal. Follow one path and inspect at most one
    // nonmatching posting per node. Equal cutoffs need neither child.
    fn visit(&self, cutoff: i64, mut emit: impl FnMut(usize)) {
        let mut next = self.nodes.last();
        while let Some(node) = next {
            if cutoff <= node.center {
                for slot in node.slots.clone() {
                    if self.starts[slot].first > cutoff {
                        break;
                    }
                    emit(slot);
                }
                if cutoff == node.center {
                    break;
                }
                next = node.left.map(|i| &self.nodes[i]);
            } else {
                for end in &self.ends[node.slots.clone()] {
                    if end.last < cutoff {
                        break;
                    }
                    emit(end.slot);
                }
                next = node.right.map(|i| &self.nodes[i]);
            }
        }
    }

    /// Count visible documents without touching the embedding matrix.
    pub fn count(&self, cutoff: i64) -> usize {
        let mut count = 0;
        self.visit(cutoff, |_| count += 1);
        count
    }

    pub fn stats(&self) -> RetrievalStats {
        self.stats
    }

    /// Return up to k live rows, greatest dot product first, then ascending
    /// UTF-8 ID. Both operands widen to f64 before multiplication. Addition
    /// proceeds in coordinate order. Queries are validated even for k = 0.
    pub fn search(&self, query: &[f32], cutoff: i64, k: usize) -> Result<Vec<Hit>, RetrievalError> {
        Ok(self.rank(query, cutoff, k, None)?.published(k))
    }

    /// Return the published and searchable top k, in that order.
    ///
    /// Supply one readiness tick per original input row. Only the highest
    /// published revision of each ID participates, even when its vector is
    /// still pending. A ready tick is inclusive. None means never ready.
    /// Entries for deleted, unknown or shadowed rows have no effect.
    pub fn search_with_readiness(
        &self,
        query: &[f32],
        cutoff: i64,
        k: usize,
        ready_at: &[Option<i64>],
    ) -> Result<(Vec<Hit>, Vec<Hit>), RetrievalError> {
        if ready_at.len() != self.stats.rows {
            return Err(RetrievalError::ReadinessLength {
                expected: self.stats.rows,
                actual: ready_at.len(),
            });
        }
        let best = self.rank(query, cutoff, k, Some(ready_at))?;
        let searchable = best.searchable();
        Ok((best.published(k), searchable))
    }

    fn rank(
        &self,
        query: &[f32],
        cutoff: i64,
        k: usize,
        ready_at: Option<&[Option<i64>]>,
    ) -> Result<Rankings, RetrievalError> {
        validate(query, self.stats.dimension, None)?;
        let mut best = Rankings::default();
        if k == 0 {
            return Ok(best);
        }
        self.visit(cutoff, |slot| {
            let offset = slot * query.len();
            let vector = &self.data[offset..offset + query.len()];
            let mut score = 0.0;
            for (&a, &b) in vector.iter().zip(query) {
                score += f64::from(a) * f64::from(b);
            }
            let Start { row, rank, .. } = self.starts[slot];
            let candidate = Candidate {
                hit: Hit { row, score },
                rank,
            };
            let ready = ready_at.is_none_or(|ticks| ticks[row].is_some_and(|t| t <= cutoff));
            best.include(candidate, ready, k);
        });
        Ok(best)
    }
}

// A row outside its partition's top k already has k better rows in the
// union. Keep only those two prefixes. Each score enters exactly one heap.
#[derive(Debug, Default, Clone)]
pub(crate) struct Rankings {
    ready: BinaryHeap<Candidate>,
    pending: BinaryHeap<Candidate>,
}

impl Rankings {
    pub(crate) fn include(&mut self, candidate: Candidate, ready: bool, k: usize) {
        let heap = if ready {
            &mut self.ready
        } else {
            &mut self.pending
        };
        if heap.len() < k {
            heap.push(candidate);
        } else if let Some(mut worst) = heap.peek_mut()
            && candidate < *worst
        {
            *worst = candidate;
        }
    }

    pub(crate) fn searchable(&self) -> Vec<Hit> {
        self.ready
            .clone()
            .into_sorted_vec()
            .into_iter()
            .map(|c| c.hit)
            .collect()
    }

    pub(crate) fn published(mut self, k: usize) -> Vec<Hit> {
        self.ready.append(&mut self.pending);
        self.ready
            .into_sorted_vec()
            .into_iter()
            .take(k)
            .map(|c| c.hit)
            .collect()
    }
}

// BinaryHeap exposes the greatest (worst) member. Even usize::MAX products of
// finite f32 values cannot overflow f64. Numeric equality ties both zero signs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Candidate {
    pub(crate) hit: Hit,
    pub(crate) rank: usize,
}

impl Eq for Candidate {}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .hit
            .score
            .partial_cmp(&self.hit.score)
            .expect("finite dot products")
            .then_with(|| self.rank.cmp(&other.rank))
            .then_with(|| self.hit.row.cmp(&other.hit.row))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
