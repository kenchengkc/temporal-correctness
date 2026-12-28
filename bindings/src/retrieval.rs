//! All input sequences are copied while attached to Python. Searches and
//! index construction run with owned Rust data after releasing the GIL.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use revision_index::{Document, RetrievalError, VectorIndex};
use std::collections::BTreeMap;

type Input = (String, u64, Option<i64>, Option<PyBackedBytes>);
type Matches = Vec<(usize, f64)>;

fn matches(hits: Vec<revision_index::Hit>) -> Matches {
    hits.into_iter().map(|h| (h.row, h.score)).collect()
}

// An in-memory replay reuses its schedule across batches. Extracting the
// full column through PyO3 on every call would cost O(rows) per batch.
#[pyclass(frozen, module = "revision_index._native")]
pub(crate) struct ReadyTimes(Vec<Option<i64>>);

#[pymethods]
impl ReadyTimes {
    #[new]
    fn new(ticks: Vec<Option<i64>>) -> Self {
        Self(ticks)
    }
}

fn invalid(e: RetrievalError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

// Copy without assuming that a Python bytes buffer is aligned for f32.
fn unpack(data: &[u8]) -> PyResult<Vec<f32>> {
    let (floats, tail) = data.as_chunks::<4>();
    if !tail.is_empty() {
        return Err(PyValueError::new_err("invalid binary32 buffer length"));
    }
    Ok(floats.iter().copied().map(f32::from_ne_bytes).collect())
}

#[pyclass(frozen, module = "revision_index._native")]
pub(crate) struct Vectors(VectorIndex);

#[pymethods]
impl Vectors {
    #[new]
    fn new(py: Python<'_>, rows: Vec<Input>, dimension: usize) -> PyResult<Self> {
        py.detach(move || {
            let vectors = rows
                .iter()
                .map(|row| row.3.as_deref().map(unpack).transpose())
                .collect::<PyResult<Vec<_>>>()?;
            let docs: Vec<_> = rows
                .iter()
                .zip(&vectors)
                .map(|((id, revision, available_at, _), v)| Document {
                    id,
                    revision: *revision,
                    available_at: *available_at,
                    vector: v.as_deref(),
                })
                .collect();
            VectorIndex::build(&docs, dimension)
                .map(Self)
                .map_err(invalid)
        })
    }

    fn search_many(
        &self,
        py: Python<'_>,
        queries: Vec<PyBackedBytes>,
        cutoffs: Vec<i64>,
        k: usize,
    ) -> PyResult<Vec<Matches>> {
        if queries.len() != cutoffs.len() {
            return Err(PyValueError::new_err("query and cutoff lengths differ"));
        }
        py.detach(move || {
            queries
                .iter()
                .zip(cutoffs)
                .map(|(q, t)| {
                    self.0
                        .search(&unpack(q)?, t, k)
                        .map_err(invalid)
                        .map(matches)
                })
                .collect::<Result<_, _>>()
        })
    }

    fn search_with_readiness(
        &self,
        py: Python<'_>,
        queries: Vec<PyBackedBytes>,
        cutoffs: Vec<i64>,
        k: usize,
        times: &ReadyTimes,
    ) -> PyResult<Vec<(Matches, Matches)>> {
        if queries.len() != cutoffs.len() {
            return Err(PyValueError::new_err("query and cutoff lengths differ"));
        }
        py.detach(move || {
            queries
                .iter()
                .zip(cutoffs)
                .map(|(q, t)| {
                    self.0
                        .search_with_readiness(&unpack(q)?, t, k, &times.0)
                        .map(|(published, searchable)| (matches(published), matches(searchable)))
                        .map_err(invalid)
                })
                .collect()
        })
    }

    fn count(&self, py: Python<'_>, cutoff: i64) -> usize {
        py.detach(|| self.0.count(cutoff))
    }

    fn stats(&self) -> BTreeMap<&'static str, usize> {
        let s = self.0.stats();
        BTreeMap::from([
            ("dimension", s.dimension),
            ("rows", s.rows),
            ("unknown", s.unknown),
            ("postings", s.postings),
            ("versions", s.versions),
        ])
    }
}

/// Validate the native-endian packed data produced by the Python input
/// adapter, including revisions which never become visible. No scalar boxing.
#[pyfunction]
pub(crate) fn finite_vector(data: &[u8]) -> bool {
    let (values, tail) = data.as_chunks::<4>();
    tail.is_empty()
        && values
            .iter()
            .all(|&bytes| f32::from_ne_bytes(bytes).is_finite())
}
