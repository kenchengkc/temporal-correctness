//! Exact search and point-in-time joins over immutable revision histories.
//!
//! Use [`VectorIndex`] for top-k search at a cutoff. For feature joins,
//! [`History`] accepts separate event and availability cutoffs, while
//! [`Timeline`] uses a single cutoff. All cutoffs are inclusive. Use one
//! tick unit per index.
//!
//! ```
//! use revision_index::{History, Revision, Timeline};
//! let original = Revision {
//!     entity: "X", event_id: "Q1", revision: 0, event_time: 3,
//!     available_at: Some(5), value: Some(7), deleted: false,
//! };
//! let corrected = Revision { revision: 1, available_at: Some(9), value: Some(8), ..original };
//! let rows = [original, corrected];
//! let history = History::build(&rows)?;
//! assert_eq!(history.lookup("X", 3, 5), Some(0));
//! assert_eq!(history.lookup("X", 3, 9), Some(1));
//! assert_eq!(Timeline::build(&rows)?.lookup("X", 4), None);
//! # Ok::<(), revision_index::BuildError>(())
//! ```
pub mod bounds;
mod build;
mod history;
mod retrieval;
pub mod scan;
mod timeline;
mod windows;

use std::fmt;

pub use history::History;
pub use retrieval::{Document, Hit, RetrievalError, RetrievalStats, VectorIndex};
pub use timeline::Timeline;
pub use windows::{Window, WindowError, WindowStats, aggregate_windows};

/// An input row. Joins return source positions for gathering other columns.
/// Window aggregates operate directly on the nullable integer value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimedRevision<'a, Availability> {
    pub entity: &'a str,
    pub event_id: &'a str,
    pub revision: u64,
    pub event_time: i64,
    pub available_at: Availability,
    pub value: Option<i64>,
    pub deleted: bool,
}

/// One exact release tick per revision, or `None` for unknown availability.
/// See [`bounds::BoundedRevision`] for a release known only within an interval.
pub type Revision<'a> = TimedRevision<'a, Option<i64>>;

/// Errors refer to zero-based positions in the original, unsorted input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuildError {
    EmptyId { row: usize },
    ChangedTime { first: usize, other: usize },
    Conflict { first: usize, other: usize },
    TooManyRows,
    TooManyNodes,
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyId { row } => write!(f, "empty entity or event ID at row {row}"),
            Self::ChangedTime { first, other } => {
                write!(f, "event time changed between rows {first} and {other}")
            }
            Self::Conflict { first, other } => {
                write!(
                    f,
                    "conflicting copies of a revision at rows {first} and {other}"
                )
            }
            Self::TooManyRows => write!(f, "input exceeds the 32-bit row limit"),
            Self::TooManyNodes => write!(f, "entity exceeds the 32-bit node limit"),
        }
    }
}
impl std::error::Error for BuildError {}

/// Counts of retained logical entries, excluding transient build buffers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats {
    pub entities: usize,
    pub events: usize,
    /// Stored roots (History) or output changes (Timeline).
    pub versions: usize,
    /// Shared internal tree nodes, excluding leaves and the empty sentinel.
    pub nodes: usize,
    pub unknown: usize,
}
