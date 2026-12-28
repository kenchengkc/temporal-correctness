//! Queries come from the current process. Stored vectors are always little endian.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use revision_index::scan::{self, ScanError, Window};

type Input = (usize, usize, i64, i64, PyBackedBytes);
type ResultRow = (usize, Vec<(usize, f64)>);

fn invalid(e: ScanError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn unpack(data: &[u8], decode: impl Fn([u8; 4]) -> f32) -> PyResult<Vec<f32>> {
    let (floats, tail) = data.as_chunks::<4>();
    if !tail.is_empty() {
        return Err(PyValueError::new_err("invalid binary32 buffer length"));
    }
    Ok(floats.iter().copied().map(decode).collect())
}

#[pyclass(module = "revision_index._native")]
pub(crate) struct Scanner(scan::Scanner);

#[pymethods]
impl Scanner {
    #[new]
    fn new(
        py: Python<'_>,
        queries: Vec<PyBackedBytes>,
        cutoffs: Vec<i64>,
        dimension: usize,
        k: usize,
    ) -> PyResult<Self> {
        py.detach(move || {
            let vectors = queries
                .iter()
                .map(|q| unpack(q, f32::from_ne_bytes))
                .collect::<PyResult<Vec<_>>>()?;
            scan::Scanner::new(&vectors, &cutoffs, dimension, k)
                .map(Self)
                .map_err(invalid)
        })
    }

    #[pyo3(signature = (block, ready_at=None))]
    fn push(
        &mut self,
        py: Python<'_>,
        block: Vec<Input>,
        ready_at: Option<Vec<Option<i64>>>,
    ) -> PyResult<()> {
        py.detach(move || {
            let vectors = block
                .iter()
                .map(|row| unpack(&row.4, f32::from_le_bytes))
                .collect::<PyResult<Vec<_>>>()?;
            let windows: Vec<_> = block
                .iter()
                .zip(&vectors)
                .map(|(entry, vector)| Window {
                    row: entry.0,
                    rank: entry.1,
                    first: entry.2,
                    last: entry.3,
                    vector,
                })
                .collect();
            match ready_at {
                Some(times) => self.0.push_with_readiness(&windows, &times),
                None => self.0.push(&windows),
            }
            .map_err(invalid)
        })
    }

    #[pyo3(signature = (*, searchable=false))]
    fn results(&self, py: Python<'_>, searchable: bool) -> Vec<ResultRow> {
        py.detach(|| {
            if searchable {
                self.0.searchable_results()
            } else {
                self.0.results()
            }
            .into_iter()
            .map(|(n, hits)| (n, hits.into_iter().map(|h| (h.row, h.score)).collect()))
            .collect()
        })
    }
}
